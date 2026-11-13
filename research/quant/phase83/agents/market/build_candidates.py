"""Derive Phase 83 market candidates from the frozen read-only cohort.

The program checks the root-owned inventory snapshot and relation fingerprint
before computing. It writes derived features/aggregate diagnostics only; raw
warehouse rows remain in memory and neither targets nor model scores are made.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import text

from quant.data.warehouse import get_engine
from quant.eda.features.contracts import _frame_digest
from quant.eda.features.registry import build_candidate_features
from research.quant.phase83.agents.market.feature_engineering import (
    FEATURES,
    build_market_candidates,
    feature_definitions,
)

ROOT = Path(__file__).resolve().parents[5]
OUT = Path(__file__).resolve().parent
INVENTORY_PATH = ROOT / "research/quant/phase83/warehouse_inventory.json"


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    inventory = json.loads(INVENTORY_PATH.read_text())
    expected_snapshot = inventory["transaction"]["snapshot_id"]
    market_entry = next(r for r in inventory["relations"] if r["dataset_id"] == "public.market_prices")
    expected_hash = market_entry["content_sha256"]
    with get_engine().connect() as conn:
        conn.exec_driver_sql("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
        meta = conn.execute(text("SELECT current_database() db, current_setting('transaction_isolation') isolation, current_setting('transaction_read_only') read_only, txid_current_snapshot()::text snapshot_id, transaction_timestamp() started_at")).mappings().one()
        if (meta["db"] != inventory["database"] or meta["isolation"] != "repeatable read"
                or meta["read_only"] != "on" or meta["snapshot_id"] != expected_snapshot):
            raise RuntimeError("market transaction does not match the frozen Phase83 cohort")
        rows = pd.read_sql(text('SELECT * FROM public."market_prices" ORDER BY symbol, trade_date'), conn)
        source_hash = _frame_digest(rows)
        if len(rows) != market_entry["row_count"] or source_hash != expected_hash:
            raise RuntimeError("market rows do not match the frozen Phase83 fingerprint")
        conn.rollback()

    bars = rows[["symbol", "trade_date", "close", "price_status", "ohlc_valid"]].copy()
    features = build_market_candidates(bars)
    matrix = pd.concat([bars[["symbol", "trade_date"]].reset_index(drop=True), features.reset_index(drop=True)], axis=1)
    output = OUT / "market_candidate_matrix.csv"
    matrix.to_csv(output, index=False, float_format="%.12g")

    candidate_quality = {}
    for feature in FEATURES:
        values = features[feature]
        candidate_quality[feature] = {
            "finite_count": int(values.notna().sum()),
            "missing_count": int(values.isna().sum()),
            "finite_min": float(values.min()) if values.notna().any() else None,
            "finite_max": float(values.max()) if values.notna().any() else None,
            "by_symbol": {},
        }
        for symbol, positions in bars.groupby("symbol", sort=True).indices.items():
            series = values.iloc[np.asarray(positions, dtype=int)]
            candidate_quality[feature]["by_symbol"][str(symbol)] = {
                "finite_count": int(series.notna().sum()),
                "missing_count": int(series.isna().sum()),
            }

    # Correlation screen against existing close-based feature implementations
    # within each symbol, on identical rows. It is a redundancy check only.
    comparisons = {}
    for symbol, part in bars.groupby("symbol", sort=True):
        part = part.copy()
        unusable = ~part["price_status"].eq("observed") | ~part["ohlc_valid"].eq(True)
        part.loc[unusable, "close"] = np.nan
        part = part.set_index(pd.to_datetime(part["trade_date"], errors="raise"), drop=False)
        existing = build_candidate_features(part)
        # Join by original positional identity; dates may repeat across symbols.
        positions = bars.index[bars["symbol"].eq(symbol)]
        candidate_part = features.loc[positions].reset_index(drop=True)
        existing_part = existing.reset_index(drop=True)
        pair_frame = pd.concat([candidate_part, existing_part], axis=1)
        comparisons[str(symbol)] = {}
        for candidate in FEATURES:
            comparisons[str(symbol)][candidate] = {}
            for prior in existing_part.columns:
                pair = pair_frame[[candidate, prior]].dropna()
                comparisons[str(symbol)][candidate][prior] = {
                    "n": len(pair),
                    "pearson_r": float(pair.corr().iloc[0, 1]) if len(pair) > 2 else None,
                }

    diagnostics = {
        "phase": 83,
        "agent": "A_MARKET_FEATURE_SCIENTIST",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": {
            "dataset_id": "public.market_prices",
            "snapshot_id": expected_snapshot,
            "row_count": len(rows),
            "content_sha256": source_hash,
            "transaction_read_only": True,
            "transaction_isolation": meta["isolation"],
        },
        "classification": "DESCRIPTIVE_FEATURE_ENGINEERING_ONLY; not verified PIT; no target or model run",
        "candidate_quality": candidate_quality,
        "same_symbol_redundancy_screen": comparisons,
        "matrix": {"path": output.name, "rows": len(matrix), "sha256": file_sha(output)},
        "limitations": [
            "trade_date does not authenticate bar completion or first availability",
            "candidate transforms use native row lookbacks and do not fill missing source rows",
            "correlation screens are descriptive, per instrument, and do not establish predictive value",
        ],
    }
    diag_path = OUT / "candidate_diagnostics.json"
    diag_path.write_text(json.dumps(diagnostics, indent=2, allow_nan=False) + "\n")
    manifest = {
        "phase": 83,
        "agent": "A_MARKET_FEATURE_SCIENTIST",
        "generated_at_utc": diagnostics["generated_at_utc"],
        "status": "DESCRIPTIVE_CANDIDATES_BUILT; predictive use not asserted",
        "source_snapshot_id": expected_snapshot,
        "source_dataset": "public.market_prices",
        "source_content_sha256": source_hash,
        "source_inventory": "research/quant/phase83/warehouse_inventory.json",
        "source_inventory_sha256": file_sha(INVENTORY_PATH),
        "source_rows": len(rows),
        "feature_definitions": feature_definitions(),
        "retained_candidates": [
            {"feature_id": item["feature_id"], "hypothesis_id": item["hypothesis_id"],
             "formula": item["formula"], "required_history": item["required_closes"]}
            for item in feature_definitions()
        ],
        "implementation_sha256": file_sha(Path(__file__)),
        "feature_module_sha256": file_sha(Path(__file__).with_name("feature_engineering.py")),
        "software_test_sha256": file_sha(Path(__file__).with_name("test_feature_engineering.py")),
        "outputs": {
            output.name: {"sha256": file_sha(output), "bytes": output.stat().st_size, "rows": len(matrix)},
            diag_path.name: {"sha256": file_sha(diag_path), "bytes": diag_path.stat().st_size},
        },
        "target_constructed": False,
        "model_fit": False,
        "synthetic_scores_used": False,
    }
    hypotheses_path = OUT / "hypotheses.json"
    if hypotheses_path.is_file():
        manifest["hypotheses_file"] = {"path": hypotheses_path.name, "sha256": file_sha(hypotheses_path),
                                       "bytes": hypotheses_path.stat().st_size}
    (OUT / "candidate_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"snapshot_id": expected_snapshot, "source_sha256": source_hash,
                      "rows": len(rows), "matrix_sha256": file_sha(output),
                      "diagnostics_sha256": file_sha(diag_path)}, indent=2))


if __name__ == "__main__":
    main()
