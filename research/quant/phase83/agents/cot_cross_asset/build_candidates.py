"""Build Phase83 COT/gold-silver candidates from root's frozen read-only cohort."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
from sqlalchemy import text

from quant.data.warehouse import get_engine
from quant.eda.features.contracts import _frame_digest
from research.quant.phase83.agents.cot_cross_asset.candidates import (
    build_cot_candidates,
    build_gold_silver_correlation,
)

ROOT = Path(__file__).resolve().parents[5]
OUT = Path(__file__).resolve().parent
INVENTORY = ROOT / "research/quant/phase83/warehouse_inventory.json"
SNAPSHOT_MANIFEST = ROOT / "research/quant/phase83/snapshot_manifest.json"
RELATION_KEYS = {
    "cot_positioning": ("commodity", "market_name", "report_date"),
    "market_prices": ("symbol", "trade_date"),
}


def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_frozen_relations() -> tuple[dict[str, pd.DataFrame], dict]:
    inventory = json.loads(INVENTORY.read_text())
    expected_snapshot = inventory["transaction"]["snapshot_id"]
    expected_hashes = json.loads(SNAPSHOT_MANIFEST.read_text())["relation_hashes_sha256"]
    frames: dict[str, pd.DataFrame] = {}
    engine = get_engine()
    with engine.connect() as conn:
        conn.exec_driver_sql("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
        state = conn.execute(text(
            "SELECT current_database() AS database, "
            "current_setting('transaction_read_only') AS transaction_read_only, "
            "txid_current_snapshot()::text AS snapshot_id, transaction_timestamp() AS started_at"
        )).mappings().one()
        if state["transaction_read_only"] != "on" or state["snapshot_id"] != expected_snapshot:
            conn.rollback()
            raise RuntimeError(f"warehouse snapshot/read-only mismatch: {dict(state)}")
        for table, key in RELATION_KEYS.items():
            columns = [row[0] for row in conn.execute(text(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema='public' AND table_name=:table ORDER BY ordinal_position"),
                {"table": table}).all()]
            quoted_cols = ", ".join('"' + column + '"' for column in columns)
            quoted_key = ", ".join('"' + column + '"' for column in key)
            frame = pd.read_sql(text(
                f'SELECT {quoted_cols} FROM public."{table}" ORDER BY {quoted_key}'
            ), conn)
            digest = _frame_digest(frame.loc[:, columns])
            relation = f"public.{table}"
            if digest != expected_hashes[relation]:
                conn.rollback()
                raise RuntimeError(f"frozen content hash mismatch for {relation}: {digest}")
            expected_rows = next(x["row_count"] for x in inventory["relations"] if x["dataset_id"] == relation)
            if len(frame) != expected_rows:
                conn.rollback()
                raise RuntimeError(f"row count mismatch for {relation}: {len(frame)} != {expected_rows}")
            frames[table] = frame
        conn.rollback()
    return frames, dict(state)


def main() -> None:
    frames, state = load_frozen_relations()
    cot_output = build_cot_candidates(frames["cot_positioning"])
    corr_output = build_gold_silver_correlation(frames["market_prices"], window=60)
    cot_path = OUT / "cot_candidates.csv"
    corr_path = OUT / "gold_silver_correlation_regime.csv"
    cot_output.to_csv(cot_path, index=False, float_format="%.12g")
    corr_output.to_csv(corr_path, index=False, float_format="%.12g")
    inventory_sha = sha_file(INVENTORY)
    snapshot_manifest_sha = sha_file(SNAPSHOT_MANIFEST)
    quality = {}
    for col in [c for c in cot_output.columns if c.startswith("cot_")]:
        values = pd.to_numeric(cot_output[col], errors="coerce")
        quality[col] = {"rows": len(values), "nonmissing": int(values.notna().sum()), "missing": int(values.isna().sum()),
                        "finite_min": float(values.min()) if values.notna().any() else None,
                        "finite_max": float(values.max()) if values.notna().any() else None}
    values = pd.to_numeric(corr_output["xau_xag_return_correlation_60"], errors="coerce")
    quality["xau_xag_return_correlation_60"] = {"rows": len(values), "nonmissing": int(values.notna().sum()),
        "missing": int(values.isna().sum()), "finite_min": float(values.min()) if values.notna().any() else None,
        "finite_max": float(values.max()) if values.notna().any() else None}
    manifest = {
        "phase": 83,
        "agent": "C_COT_CROSS_ASSET_SCIENTIST",
        "classification": "DESCRIPTIVE_FEATURE_ENGINEERING_ONLY; AVAILABILITY_UNVERIFIED",
        "generated_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "warehouse": {
            "database": state["database"],
            "snapshot_id": state["snapshot_id"],
            "transaction_started_at_utc": state["started_at"].isoformat(),
            "read_only": state["transaction_read_only"] == "on",
            "inventory_path": "research/quant/phase83/warehouse_inventory.json",
            "inventory_sha256": inventory_sha,
            "snapshot_manifest_sha256": snapshot_manifest_sha,
            "source_relation_hashes": {
                "public.cot_positioning": _frame_digest(frames["cot_positioning"]),
                "public.market_prices": _frame_digest(frames["market_prices"]),
            },
            "raw_rows_exported": False,
        },
        "hypotheses": [
            {
                "id": "P83-COT-COMMERCIAL-PRESSURE-CHANGE",
                "feature": "cot_commercial_net_share_change_4reports",
                "claim": "Four-report change in commercial net positioning scaled by open interest represents a distinct commercial positioning pressure dynamic.",
                "formula": "((comm_long_t - comm_short_t)/OI_t) - ((comm_long_(t-4) - comm_short_(t-4))/OI_(t-4))",
                "lookback_native_reports": 4,
                "required_history": 5,
                "availability_assumption": "Current stored report row only; publication time is not verified. Descriptive-only, not a predictive input.",
            },
            {
                "id": "P83-COT-SPECULATIVE-EXTREME",
                "feature": "cot_speculative_share_robust_z_prior52",
                "claim": "Current speculative net/OI share relative to the preceding 52-report median and MAD measures positioning extremes without including the current report in its reference scale.",
                "formula": "(share_t - median(share_(t-52:t-1))) / (1.4826 * MAD(share_(t-52:t-1)))",
                "lookback_native_reports": 52,
                "required_history": 53,
                "availability_assumption": "Current stored report row only; publication time is not verified. Descriptive-only, not a predictive input.",
            },
            {
                "id": "P83-GOLD-SILVER-CORRELATION-REGIME",
                "feature": "xau_xag_return_correlation_60",
                "claim": "Trailing correlation between gold and silver returns on exact common trading dates represents a cross-asset dependence regime.",
                "formula": "corr(r_XAUUSD, r_XAGUSD) over trailing 60 exact common-date return observations, including current completed labeled return",
                "lookback_common_return_rows": 60,
                "required_history": 61,
                "availability_assumption": "Exact observation-date labels only; source clocks are not verified synchronized at decision time. Descriptive-only.",
            },
        ],
        "candidate_quality": quality,
        "code_sha256": {
            "build_candidates.py": sha_file(Path(__file__)),
            "candidates.py": sha_file(OUT / "candidates.py"),
            "test_candidates.py": sha_file(OUT / "test_candidates.py"),
        },
        "outputs": {
            cot_path.name: {"rows": len(cot_output), "sha256": sha_file(cot_path)},
            corr_path.name: {"rows": len(corr_output), "sha256": sha_file(corr_path)},
        },
        "alignment": {
            "cot": "Native ordered reports grouped by commodity and market name; no COT-market join.",
            "gold_silver": "Exact shared trade_date rows from XAUUSD/XAGUSD after observed-status and positive-close validation.",
            "availability": "Historical publication, receipt, and bar-completion clocks remain unverified.",
        },
        "rejected_or_deferred": [
            "COT net-position change, net/OI share, and noncommercial spread share repeat existing Phase82 and registry features.",
            "Silver-minus-gold daily and 5/20-row relative momentum repeat existing Phase82 cross-asset candidates.",
        ],
        "limitations": [
            "Owner attestation covers feature engineering/descriptive statistics only and is not vendor-term verification.",
            "COT report_date and ingested_at do not establish release, publication, revision, or first availability.",
            "Market trade_date does not authenticate bar completion or first availability.",
            "No target, cross-source joined matrix, model, score, or predictive claim was created.",
        ],
    }
    (OUT / "candidate_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"snapshot_id": state["snapshot_id"], "outputs": manifest["outputs"]}, indent=2))


if __name__ == "__main__":
    main()
