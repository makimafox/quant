"""Build descriptive COT and cross-asset feature candidates from one read-only snapshot.

No cross-dataset join or predictive target/model is constructed. Outputs are for
feature verification and descriptive research only, not PIT-valid model inputs.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import text

from quant.data.warehouse import commit_snapshot_transaction, get_engine
from quant.eda.features.contracts import _frame_digest

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
EXPECTED_SNAPSHOT = "787:787:"
SOURCE_HASHES = {
    "public.cot_positioning": "315751a3db54bb5f4e0dca31d661cdf6ed9e87bc34a15f4436d0b588edd6fad5",
    "public.market_prices": "4d2408083d56783c6bb5accf54673a76598c577a0681cbb470646b0a468a9936",
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    engine = get_engine()
    with engine.connect() as conn:
        conn.exec_driver_sql("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
        snap = conn.execute(text(
            "SELECT current_database() AS database, current_setting('transaction_read_only') AS read_only, "
            "txid_current_snapshot()::text AS snapshot_id, transaction_timestamp() AS started_at"
        )).mappings().one()
        if snap["read_only"] != "on" or snap["snapshot_id"] != EXPECTED_SNAPSHOT:
            conn.rollback()
            raise RuntimeError(f"unexpected source state: {dict(snap)}")
        source_frames = {}
        for relation, ordering in (("cot_positioning", ("commodity", "market_name", "report_date")),
                                  ("market_prices", ("symbol", "trade_date"))):
            cols = [r[0] for r in conn.execute(text(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema='public' AND table_name=:name ORDER BY ordinal_position"),
                {"name": relation})]
            qcols = ", ".join('"' + col + '"' for col in cols)
            order = ", ".join('"' + col + '"' for col in ordering)
            query = f'SELECT {qcols} FROM public."{relation}" ORDER BY {order}'
            frame = pd.read_sql(text(query), conn)
            digest = _frame_digest(frame.loc[:, cols])
            if digest != SOURCE_HASHES[f"public.{relation}"]:
                conn.rollback()
                raise RuntimeError(f"source fingerprint mismatch for {relation}: {digest}")
            source_frames[relation] = frame
        cot = source_frames["cot_positioning"]
        market = source_frames["market_prices"].loc[
            source_frames["market_prices"]["symbol"].isin(["XAUUSD", "XAGUSD"]),
            ["symbol", "trade_date", "close", "price_status", "source", "source_interval"]
        ].copy()
        commit_snapshot_transaction(conn)

    # COT rows are kept on their native weekly report index. The source date is
    # not a release clock, so all fields are explicitly descriptive-only.
    cot = cot.loc[cot["commodity"].eq("GOLD")].copy().reset_index(drop=True)
    net = pd.to_numeric(cot["net_speculative_position"], errors="coerce")
    oi = pd.to_numeric(cot["open_interest"], errors="coerce")
    share = net.div(oi.where(oi.gt(0)))
    spread_total = sum(pd.to_numeric(cot[c], errors="coerce") for c in
                       ("noncomm_long", "noncomm_short", "noncomm_spread"))
    spread_share = pd.to_numeric(cot["noncomm_spread"], errors="coerce").div(spread_total.where(spread_total.gt(0)))
    cot_out = cot[["commodity", "market_name", "report_date", "source"]].copy()
    cot_out["cot_net_position_change"] = net.diff()
    cot_out["cot_net_position_share"] = share
    cot_out["cot_noncommercial_spread_share"] = spread_share
    cot_out["cot_net_position_share_change"] = share.diff()
    cot_out["availability_status"] = "HISTORICAL_DESCRIPTIVE_ONLY"
    cot_path = OUT / "cot_candidates.csv"
    cot_out.to_csv(cot_path, index=False, float_format="%.12g")

    # Cross-asset transformations use exact shared market trade_date labels
    # only. They remain same-source descriptive summaries; no PIT assertion.
    market = market.loc[market["price_status"].astype(str).eq("observed")].copy()
    wide = market.pivot(index="trade_date", columns="symbol", values="close").sort_index()
    valid = wide[["XAUUSD", "XAGUSD"]].apply(pd.to_numeric, errors="coerce")
    valid = valid.where(valid.gt(0)).dropna()
    daily = pd.DataFrame(index=valid.index)
    daily["gold_log_return"] = np.log(valid["XAUUSD"]).diff()
    daily["silver_log_return"] = np.log(valid["XAGUSD"]).diff()
    daily["silver_minus_gold_return"] = daily["silver_log_return"] - daily["gold_log_return"]
    daily["silver_minus_gold_momentum_5"] = daily["silver_log_return"].rolling(5, min_periods=5).sum() - daily["gold_log_return"].rolling(5, min_periods=5).sum()
    daily["silver_minus_gold_momentum_20"] = daily["silver_log_return"].rolling(20, min_periods=20).sum() - daily["gold_log_return"].rolling(20, min_periods=20).sum()
    daily["availability_status"] = "HISTORICAL_DESCRIPTIVE_ONLY"
    cross_path = OUT / "cross_asset_candidates.csv"
    daily.reset_index(names="trade_date").to_csv(cross_path, index=False, float_format="%.12g")

    manifest = {
        "phase": 82,
        "agent": "C_COT_CROSS_ASSET",
        "generated_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "classification": "DESCRIPTIVE_FEATURE_ENGINEERING_ONLY",
        "warehouse": {
            "database": snap["database"], "snapshot_id": snap["snapshot_id"],
            "transaction_started_at_utc": snap["started_at"].isoformat(),
            "read_only": snap["read_only"] == "on",
            "source_relation_sha256": SOURCE_HASHES,
            "raw_source_rows_exported": False,
        },
        "hypotheses": [
            {"id": "P82-COT-NET-ACCELERATION", "formula": "diff(net_speculative_position / open_interest, 1) over adjacent stored GOLD reports", "scope": "descriptive weekly positioning change", "status": "FEATURE_OUTPUT_BUILT_NON_PIT"},
            {"id": "P82-CROSS-ASSET-RELATIVE-MOMENTUM", "formula": "sum(log returns silver, k rows) - sum(log returns gold, k rows), k in {5,20}; exact common trade_date labels", "scope": "same-source market descriptive feature", "status": "FEATURE_OUTPUT_BUILT_NON_PIT"},
        ],
        "features": {
            "cot_net_position_change": {"formula": "net_t - net_(t-1)", "lookback_native_rows": 1, "required_history": 2},
            "cot_net_position_share": {"formula": "net_t / open_interest_t", "lookback_native_rows": 0, "required_history": 1},
            "cot_noncommercial_spread_share": {"formula": "spread_t / (noncomm_long_t + noncomm_short_t + spread_t)", "lookback_native_rows": 0, "required_history": 1},
            "cot_net_position_share_change": {"formula": "(net_t/OI_t) - (net_(t-1)/OI_(t-1))", "lookback_native_rows": 1, "required_history": 2},
            "silver_minus_gold_return": {"formula": "log(Silver_t/Silver_prev) - log(Gold_t/Gold_prev) on exact shared trade_date", "lookback_native_rows": 1, "required_history": 2},
            "silver_minus_gold_momentum_5": {"formula": "sum silver log returns over 5 common observations - sum gold log returns over 5 common observations", "lookback_native_rows": 5, "required_history": 6},
            "silver_minus_gold_momentum_20": {"formula": "sum silver log returns over 20 common observations - sum gold log returns over 20 common observations", "lookback_native_rows": 20, "required_history": 21},
        },
        "outputs": {
            cot_path.name: {"rows": len(cot_out), "sha256": sha(cot_path)},
            cross_path.name: {"rows": len(daily), "sha256": sha(cross_path)},
        },
        "disposition": {
            "COT_predictive_use": "BLOCKED: report_date and ingested_at do not establish publication, revision, or first availability; owner authorization does not grant target/model use.",
            "cross_dataset_COT_market_alignment": "NOT_PERFORMED: no verified common information cutoff.",
            "market_cross_asset_descriptive_use": "ALLOWED_FOR_DESCRIPTIVE_ENGINEERING_ONLY: exact date-label alignment does not establish synchronized historical availability or prediction-time eligibility.",
            "model_training": "NOT_PERFORMED: operation-specific authorization and historical timing eligibility are unmet.",
        },
        "limitations": [
            "Provider/vendor source terms remain unverified.",
            "trade_date and report_date are observation labels, not authenticated decision-time availability clocks.",
            "No target, joined COT-market matrix, model score, or predictive claim was created.",
            "Cross-asset returns require valid positive closes and exact common dates; dropped date counts require no inference beyond this source cohort.",
        ],
    }
    manifest_path = OUT / "candidate_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"snapshot": snap["snapshot_id"], "cot_rows": len(cot_out), "cross_asset_rows": len(daily), "outputs": manifest["outputs"]}, indent=2))

if __name__ == "__main__":
    main()
