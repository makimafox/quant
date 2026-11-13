"""Read current macro cohort once, verify snapshot/hash, build descriptive features."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

import pandas as pd
from sqlalchemy import text

ROOT = Path(__file__).resolve().parents[5]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from quant.data.warehouse import get_engine
from quant.eda.features.contracts import _frame_digest
from quant.eda.features.macro_cot_features import build_macro_features
from quant.eda.features.macro_dynamics import build_macro_dynamics_features
from research.quant.phase83.agents.macro.feature_candidates import HYPOTHESES, build_macro_candidates

INVENTORY_PATH = ROOT / "research/quant/phase83/warehouse_inventory.json"
OUTPUT_PATH = OUT / "macro_candidate_matrix_787.csv"
WINDOW = 20


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    inventory = json.loads(INVENTORY_PATH.read_text())
    relation = next(r for r in inventory["relations"] if r["dataset_id"] == "public.macro_indicators")
    expected_snapshot = inventory["transaction"]["snapshot_id"]
    expected_hash = relation["content_sha256"]
    with get_engine().connect() as conn:
        conn.exec_driver_sql("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
        snapshot = conn.execute(text("SELECT txid_current_snapshot()::text")).scalar_one()
        started = conn.execute(text("SELECT transaction_timestamp() AT TIME ZONE 'UTC'")).scalar_one()
        read_only = conn.execute(text("SELECT current_setting('transaction_read_only')")).scalar_one()
        if snapshot != expected_snapshot or read_only != "on":
            conn.rollback()
            raise RuntimeError(f"macro cohort snapshot mismatch or writable transaction: {snapshot} {read_only}")
        columns = conn.execute(text(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema='public' AND table_name='macro_indicators' ORDER BY ordinal_position"
        )).scalars().all()
        query = 'SELECT ' + ', '.join(f'"{c}"' for c in columns) + \
                ' FROM "public"."macro_indicators" ORDER BY "series_id", "obs_date"'
        frame = pd.read_sql(text(query), conn)
        actual_hash = _frame_digest(frame.loc[:, columns])
        if len(frame) != relation["row_count"] or actual_hash != expected_hash:
            conn.rollback()
            raise RuntimeError(f"macro relation drift: rows={len(frame)} hash={actual_hash}")
        conn.rollback()

    native = build_macro_features(frame)
    dynamics = build_macro_dynamics_features(frame, window=WINDOW)
    candidates = build_macro_candidates(frame)
    keys = ("series_id", "obs_date")
    def key_values(part: pd.DataFrame):
        return list(zip(part["series_id"].astype(str), pd.to_datetime(part["obs_date"]).dt.strftime("%Y-%m-%d")))
    if not (key_values(native) == key_values(dynamics) == key_values(candidates)):
        raise ValueError("macro helper outputs do not preserve exact series/date identity")
    output = candidates[["series_id", "obs_date", "value_status", "source", "ingested_at",
                         "macro_cpi_yoy_12", "macro_level_zscore_prior_60",
                         "macro_real_yield_minus_fed_funds", "availability_class"]].copy()
    output["macro_native_change"] = native["macro_native_change"].to_numpy()
    output["macro_change_acceleration"] = dynamics["macro_change_acceleration"].to_numpy()
    output["macro_change_directional_balance_20"] = dynamics["macro_change_directional_balance_20"].to_numpy()
    output["macro_change_volatility_20"] = dynamics["macro_change_volatility_20"].to_numpy()
    output.insert(0, "source_snapshot_id", expected_snapshot)
    output.to_csv(OUTPUT_PATH, index=False, float_format="%.12g")

    series_records = []
    for series, group in frame.groupby("series_id", sort=True):
        dates = pd.to_datetime(group["obs_date"], errors="raise").sort_values()
        gaps = dates.diff().dt.days.dropna()
        series_records.append({
            "series_id": str(series), "rows": int(len(group)),
            "coverage_start": dates.min().date().isoformat(), "coverage_end": dates.max().date().isoformat(),
            "median_gap_days": float(gaps.median()) if len(gaps) else None,
            "modal_gap_days": int(gaps.mode().iloc[0]) if len(gaps) and len(gaps.mode()) else None,
            "source_null_rows": int(group.value.isna().sum()),
            "nonmissing_candidate_rows": {c: int(output.loc[group.index, c].notna().sum()) for c in (
                "macro_cpi_yoy_12", "macro_level_zscore_prior_60", "macro_real_yield_minus_fed_funds",
                "macro_native_change", "macro_change_acceleration", "macro_change_directional_balance_20",
                "macro_change_volatility_20")},
        })
    manifest = {
        "phase":83, "agent":"B_MACRO_FEATURE_SCIENTIST", "generated_at_utc":datetime.now(timezone.utc).isoformat(),
        "status":"DESCRIPTIVE_MACRO_CANDIDATES_BUILT; no target or model use",
        "source": {"dataset_id":"public.macro_indicators","snapshot_id":snapshot,"transaction_read_only":True,
                   "transaction_started_at_utc":started.isoformat()+"Z","row_count":len(frame),
                   "content_sha256":actual_hash,"expected_phase83_sha256":expected_hash,
                   "inventory_path":"research/quant/phase83/warehouse_inventory.json"},
        "source_lineage": {"columns":columns,"source_labels":sorted(frame.source.dropna().astype(str).unique().tolist()),
                           "available_series":series_records,"availability_limit":"obs_date/source_obs_date are not release or first-availability clocks"},
        "hypotheses":HYPOTHESES,
        "reused_existing_features":{"builder_native":"src/quant/eda/features/macro_cot_features.py::build_macro_features",
                                     "builder_dynamics":"src/quant/eda/features/macro_dynamics.py::build_macro_dynamics_features",
                                     "window":WINDOW,"status":"reused descriptive transforms; no predictive eligibility claim"},
        "output":{"path":"research/quant/phase83/agents/macro/macro_candidate_matrix_787.csv","row_count":len(output),
                  "sha256":sha(OUTPUT_PATH),"columns":output.columns.tolist()},
        "builder_sha256":sha(Path(__file__)),
        "feature_transform_sha256":sha(OUT / "feature_candidates.py"),
        "unit_test_sha256":sha(OUT / "test_feature_candidates.py"),
        "reused_helper_sha256":{
            "macro_native":"src/quant/eda/features/macro_cot_features.py::build_macro_features",
            "macro_dynamics":"src/quant/eda/features/macro_dynamics.py::build_macro_dynamics_features",
            "native_file":sha(ROOT / "src/quant/eda/features/macro_cot_features.py"),
            "dynamics_file":sha(ROOT / "src/quant/eda/features/macro_dynamics.py")},
        "source_authorization_evidence":{"path":"research/features/data_use_authorization.json",
            "sha256":sha(ROOT / "research/features/data_use_authorization.json"),
            "scope":"feature_engineering, descriptive_statistics, reproducibility_analysis; no predictive/model-use authorization"},
        "predictive_status":"NOT_ASSESSED_HERE; no target constructed and no model fit",
    }
    (OUT / "candidate_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False)+"\n")
    print(json.dumps({"snapshot_id":snapshot,"rows":len(output),"content_sha256":actual_hash,
                      "output_sha256":manifest["output"]["sha256"]},indent=2))


if __name__ == "__main__":
    main()
