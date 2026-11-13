"""Build Phase 82 market-only descriptive feature candidates from a guarded snapshot.

Reads the internal warehouse in one repeatable-read, read-only transaction.
No source rows are exported; only derived candidate features and aggregate
quality/redundancy diagnostics are written. These are not model inputs: the
source's historical bar-availability clock remains unverified.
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
ROOT = Path(__file__).resolve().parents[5]
OUT = Path(__file__).resolve().parent
EXPECTED_SNAPSHOT = "787:787:"
EXPECTED_MARKET_SHA256 = "4d2408083d56783c6bb5accf54673a76598c577a0681cbb470646b0a468a9936"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    inventory = json.loads((ROOT / "research/quant/phase80/warehouse_inventory.json").read_text())
    if inventory["snapshot"]["snapshot_id"] != EXPECTED_SNAPSHOT:
        raise RuntimeError("Phase 80 source snapshot mismatch")
    with get_engine().connect() as conn:
        conn.exec_driver_sql("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
        meta = conn.execute(text("SELECT current_database() db, current_setting('transaction_isolation') isolation, current_setting('transaction_read_only') read_only, txid_current_snapshot()::text snapshot_id, transaction_timestamp() started_at")).mappings().one()
        if meta["db"] != "quant_warehouse" or meta["isolation"] != "repeatable read" or meta["read_only"] != "on":
            raise RuntimeError("warehouse transaction is not the required read-only repeatable-read scope")
        if meta["snapshot_id"] != EXPECTED_SNAPSHOT:
            raise RuntimeError(f"warehouse snapshot mismatch: {meta['snapshot_id']}")
        rows = pd.read_sql(text('SELECT * FROM public."market_prices" ORDER BY symbol, trade_date'), conn)
        source_digest = _frame_digest(rows)
        if source_digest != EXPECTED_MARKET_SHA256:
            raise RuntimeError("market source content fingerprint differs from Phase 80")
        conn.rollback()

    # Use closes from observed native rows only. Every transform is per symbol.
    d = rows.loc[:, ["symbol", "trade_date", "open", "high", "low", "close", "price_status", "ohlc_valid"]].copy()
    d = d.sort_values(["symbol", "trade_date"], kind="stable").reset_index(drop=True)
    d["close"] = pd.to_numeric(d["close"], errors="coerce")
    status_ok = d["price_status"].eq("observed") & d["ohlc_valid"].eq(True)
    d.loc[~status_ok, ["open", "high", "low", "close"]] = np.nan

    pieces = []
    for symbol, g in d.groupby("symbol", sort=False):
        g = g.copy().reset_index(drop=True)
        c = pd.to_numeric(g["close"], errors="coerce")
        r = np.log(c).diff()
        log_range = np.log(pd.to_numeric(g["high"], errors="coerce") / pd.to_numeric(g["low"], errors="coerce"))
        rv20 = r.pow(2).rolling(20, min_periods=20).sum().pow(0.5)
        rv5 = r.pow(2).rolling(5, min_periods=5).sum().pow(0.5)
        rv60 = r.pow(2).rolling(60, min_periods=60).sum().pow(0.5)
        range_recent = log_range.rolling(5, min_periods=5).mean()
        range_prior = log_range.shift(5).rolling(20, min_periods=20).mean()
        mom5 = r.rolling(5, min_periods=5).sum()
        mom20 = r.rolling(20, min_periods=20).sum()
        path20 = r.abs().rolling(20, min_periods=20).sum()
        direction20 = np.sign(r).rolling(20, min_periods=20).mean()
        candidate = pd.DataFrame({
            "symbol": symbol,
            "trade_date": g["trade_date"],
            "volatility_scaled_momentum_5_20": mom5.div(rv20.where(rv20 > 0)),
            "range_expansion_log_5v20": np.log(range_recent.div(range_prior.where(range_prior > 0))),
            "trend_volatility_interaction_20": direction20.mul(np.log(rv5.div(rv60.where(rv60 > 0)))),
            # Recomputed comparison features use exactly the same source snapshot.
            "price_path_efficiency_20": mom20.abs().div(path20.where(path20 > 0)),
            "price_directional_balance_20": direction20,
            "realized_volatility_20": rv20,
            "range_volatility_level_20": log_range.pow(2).rolling(20, min_periods=20).mean().pow(0.5),
        })
        pieces.append(candidate)
    matrix = pd.concat(pieces, ignore_index=True)
    candidate_cols = ["volatility_scaled_momentum_5_20", "range_expansion_log_5v20", "trend_volatility_interaction_20"]
    candidate_frame = matrix[["symbol", "trade_date", *candidate_cols]].copy()
    csv_path = OUT / "market_candidate_matrix.csv"
    candidate_frame.to_csv(csv_path, index=False, float_format="%.12g")

    quality = {}
    for col in candidate_cols:
        s = matrix[col]
        quality[col] = {"finite_count": int(s.notna().sum()), "missing_count": int(s.isna().sum()),
                        "missing_fraction": float(s.isna().mean()),
                        "finite_min": float(s.min()) if s.notna().any() else None,
                        "finite_max": float(s.max()) if s.notna().any() else None}
    redundancy = {}
    comparison_cols = ["price_path_efficiency_20", "price_directional_balance_20", "realized_volatility_20", "range_volatility_level_20"]
    for feature in candidate_cols:
        redundancy[feature] = {}
        for existing in comparison_cols:
            pair = matrix[[feature, existing]].dropna()
            redundancy[feature][existing] = {"n": len(pair), "pearson_r": float(pair.corr().iloc[0, 1]) if len(pair) > 1 else None}
    summary = {
        "phase": 82, "agent": "A_market_feature_engineer", "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": {"database": "quant_warehouse", "relation": "public.market_prices", "snapshot_id": meta["snapshot_id"],
                   "transaction_started_at_utc": pd.Timestamp(meta["started_at"]).isoformat(), "transaction_isolation": meta["isolation"],
                   "transaction_read_only": True, "row_count": len(rows), "content_sha256": source_digest,
                   "phase80_expected_sha256": EXPECTED_MARKET_SHA256},
        "classification": "DESCRIPTIVE_ENGINEERING_ONLY; no PIT availability claim; predictive_eligible=false",
        "candidate_quality": quality, "same_snapshot_redundancy_screen": redundancy,
        "candidate_matrix": {"path": csv_path.name, "rows": len(candidate_frame), "sha256": sha(csv_path)},
        "limitations": ["trade_date does not authenticate completed-bar or first-availability time", "correlations are descriptive and not predictive or causal evidence", "no model fit, target construction, or target join was performed"]}
    out_path = OUT / "candidate_diagnostics.json"
    out_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"snapshot_id": meta["snapshot_id"], "source_sha256": source_digest,
                      "candidate_matrix_sha256": sha(csv_path), "diagnostics_sha256": sha(out_path)}, indent=2))


if __name__ == "__main__":
    main()
