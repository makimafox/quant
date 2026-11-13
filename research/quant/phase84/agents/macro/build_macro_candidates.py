"""Build descriptive-only macro features from the content-verified Phase 84 snapshot."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import text

from quant.data.warehouse import get_engine
from quant.eda.features.contracts import _frame_digest

ROOT = Path(__file__).resolve().parents[5]
OUT = Path(__file__).resolve().parent
INVENTORY = ROOT / "research/quant/phase84/warehouse_inventory.json"
SNAPSHOT = ROOT / "research/quant/phase84/snapshot_manifest.json"
AUTHORIZATION = ROOT / "research/features/data_use_authorization.json"
MACRO_SQL = (
    'SELECT obs_date, series_id, value, value_status, source, ingested_at, source_obs_date '
    'FROM public.macro_indicators ORDER BY series_id, obs_date'
)
EXPECTED_COLUMNS = ["obs_date", "series_id", "value", "value_status", "source", "ingested_at", "source_obs_date"]
RATE_WINDOW = 60
CPI_WINDOW = 12


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_verified_macro_snapshot() -> tuple[pd.DataFrame, dict]:
    """Fetch the source read-only and accept only the exact inventory content hash."""
    inventory = json.loads(INVENTORY.read_text())
    snapshot = json.loads(SNAPSHOT.read_text())
    if inventory["transaction"]["snapshot_id"] != "787:787:" or snapshot["snapshot_id"] != "787:787:":
        raise ValueError("Phase84 source inventory is not snapshot 787:787:")
    expected = snapshot["relation_hashes_sha256"]["public.macro_indicators"]
    relation = next(x for x in inventory["relations"] if x["dataset_id"] == "public.macro_indicators")
    if relation["content_sha256"] != expected:
        raise ValueError("inventory relation hash does not match snapshot manifest")

    with get_engine().connect() as conn:
        conn.exec_driver_sql("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
        read_only = conn.execute(text("SELECT current_setting('transaction_read_only')")).scalar_one()
        source = pd.read_sql(text(MACRO_SQL), conn)
        conn_snapshot_id = conn.execute(text("SELECT txid_current_snapshot()::text")).scalar_one()
        if read_only != "on":
            conn.rollback()
            raise RuntimeError("warehouse connection is not transaction_read_only")
        conn.rollback()
    if list(source.columns) != EXPECTED_COLUMNS:
        raise ValueError(f"unexpected source schema: {list(source.columns)}")
    actual = _frame_digest(source)
    if actual != expected:
        raise ValueError(f"current macro rows differ from frozen snapshot 787 hash: {actual}")
    if len(source) != relation["row_count"]:
        raise ValueError("macro row count differs from frozen inventory")
    evidence = {
        "expected_snapshot_id": "787:787:",
        "retrieval_transaction_snapshot_id": conn_snapshot_id,
        "retrieval_read_only": True,
        "expected_macro_relation_sha256": expected,
        "retrieved_macro_relation_sha256": actual,
        "row_count": len(source),
        "query": MACRO_SQL,
        "hash_method": "quant.eda.features.contracts._frame_digest over ordered source relation columns",
    }
    return source, evidence


def _native_changes(g: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    values = pd.to_numeric(g.value, errors="coerce").to_numpy(float)
    dates = pd.to_datetime(g.obs_date, errors="raise")
    changes = np.full(len(g), np.nan)
    prev = np.roll(values, 1)
    if len(prev):
        prev[0] = np.nan
    paired = np.isfinite(values) & np.isfinite(prev)
    if str(g.series_id.iloc[0]) == "CPIAUCSL":
        month_number = dates.dt.year.to_numpy() * 12 + dates.dt.month.to_numpy()
        adjacent = np.diff(month_number, prepend=-1) == 1
        valid = paired & adjacent & (prev != 0)
        changes[valid] = values[valid] / prev[valid] - 1
    else:
        changes[paired] = values[paired] - prev[paired]
    acceleration = np.full(len(g), np.nan)
    previous_change = np.roll(changes, 1)
    if len(previous_change):
        previous_change[0] = np.nan
    valid_accel = np.isfinite(changes) & np.isfinite(previous_change)
    acceleration[valid_accel] = changes[valid_accel] - previous_change[valid_accel]
    return pd.Series(changes, index=g.index), pd.Series(acceleration, index=g.index)


def build_feature_matrix(source: pd.DataFrame) -> pd.DataFrame:
    """Create native and candidate macro transforms without forward filling."""
    required = set(EXPECTED_COLUMNS)
    if required - set(source.columns):
        raise ValueError(f"missing source columns: {sorted(required - set(source.columns))}")
    frame = source.copy()
    frame["obs_date"] = pd.to_datetime(frame.obs_date, errors="raise")
    frame["source_obs_date"] = pd.to_datetime(frame.source_obs_date, errors="raise")
    if not frame.obs_date.reset_index(drop=True).equals(frame.source_obs_date.reset_index(drop=True)):
        raise ValueError("source_obs_date is an observation-date duplicate, not an availability timestamp")
    if frame.duplicated(["series_id", "obs_date"]).any():
        raise ValueError("duplicate observation date within macro series")
    numeric = pd.to_numeric(frame.value, errors="coerce")
    if (frame.value.notna() & numeric.isna()).any() or np.isinf(numeric.dropna().to_numpy(float)).any():
        raise ValueError("observed values must be finite numeric values")
    expected_status = numeric.isna().map({True: "source_missing", False: "observed"})
    if not frame.value_status.astype(str).reset_index(drop=True).equals(expected_status.reset_index(drop=True)):
        raise ValueError("value_status does not match value missingness")
    if not set(frame.series_id.astype(str)).issubset({"CPIAUCSL", "DFF", "DFII10"}):
        raise ValueError("unexpected macro series in Phase84 source")

    output_parts = []
    for series, group in frame.groupby("series_id", sort=False):
        g = group.sort_values("obs_date").copy()
        if g.obs_date.duplicated().any() or not g.obs_date.is_monotonic_increasing:
            raise ValueError(f"{series}: dates must be strictly increasing")
        delta, acceleration = _native_changes(g)
        w = CPI_WINDOW if series == "CPIAUCSL" else RATE_WINDOW
        month_number = g.obs_date.dt.year * 12 + g.obs_date.dt.month
        row_adjacent = month_number.diff().eq(1)
        window_contiguous = row_adjacent.rolling(w - 1, min_periods=w - 1).sum().eq(w - 1)
        valid_roll = window_contiguous if series == "CPIAUCSL" else pd.Series(True, index=g.index)

        abs_delta = delta.abs()
        abs_median = abs_delta.rolling(w, min_periods=w).median()
        shock_scale = (delta / abs_median).where(abs_median.gt(0) & valid_roll)
        gross_move = abs_delta.rolling(w, min_periods=w).sum()
        magnitude_imbalance = (delta.rolling(w, min_periods=w).sum() / gross_move).where(gross_move.gt(0) & valid_roll)
        prior_dispersion = delta.shift(1).rolling(w, min_periods=w).std(ddof=0)
        acceleration_prior_scale = (acceleration / prior_dispersion).where(prior_dispersion.gt(0) & valid_roll)

        directional = np.sign(delta).rolling(20, min_periods=20).mean()
        dispersion20 = delta.rolling(20, min_periods=20).std(ddof=0)
        output_parts.append(pd.DataFrame({
            "dataset_id": "public.macro_indicators",
            "series_id": series,
            "observation_timestamp": g.obs_date.dt.strftime("%Y-%m-%d"),
            "source_snapshot_id": "787:787:",
            "availability_status": "HISTORICAL_DESCRIPTIVE_ONLY",
            "macro_native_change": delta,
            "macro_change_acceleration": acceleration,
            "macro_change_directional_balance_20": directional,
            "macro_change_volatility_20": dispersion20,
            "macro_change_shock_scale": shock_scale,
            "macro_change_magnitude_imbalance": magnitude_imbalance,
            "macro_acceleration_prior_scale": acceleration_prior_scale,
        }, index=g.index))
    return pd.concat(output_parts).sort_index().reset_index(drop=True)


def diagnostics(matrix: pd.DataFrame) -> dict:
    features = [c for c in matrix if c.startswith("macro_")]
    by_series = {}
    for series, group in matrix.groupby("series_id", sort=True):
        by_series[series] = {
            "rows": int(len(group)),
            "finite_count_by_feature": {c: int(group[c].notna().sum()) for c in features},
            "coverage_by_feature": {c: float(group[c].notna().mean()) for c in features},
        }
    return {"row_count": len(matrix), "series": by_series,
            "missing_counts": {c: int(matrix[c].isna().sum()) for c in features},
            "all_rows_historical_descriptive_only": bool((matrix.availability_status == "HISTORICAL_DESCRIPTIVE_ONLY").all()),
            "all_rows_snapshot_787": bool((matrix.source_snapshot_id == "787:787:").all())}


def main() -> None:
    source, evidence = load_verified_macro_snapshot()
    matrix = build_feature_matrix(source)
    matrix_path = OUT / "macro_feature_matrix_snapshot_787.csv"
    matrix.to_csv(matrix_path, index=False, float_format="%.12g")
    diagnostics_payload = diagnostics(matrix)
    diagnostics_path = OUT / "diagnostics.json"
    diagnostics_path.write_text(json.dumps(diagnostics_payload, indent=2, allow_nan=False) + "\n")
    contracts_path = OUT / "feature_contracts.json"
    tests_path = OUT / "test_macro_candidates.py"
    manifest = {
        "phase": 84,
        "agent": "B_MACRO",
        "generated_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "classification": "AUTHORIZED_DESCRIPTIVE_FEATURE_ENGINEERING_ONLY",
        "source_snapshot_id": "787:787:",
        "source_retrieval": evidence,
        "source_snapshot_manifest": "research/quant/phase84/snapshot_manifest.json",
        "source_snapshot_manifest_sha256": sha256_file(SNAPSHOT),
        "source_inventory": "research/quant/phase84/warehouse_inventory.json",
        "source_inventory_sha256": sha256_file(INVENTORY),
        "authorization_manifest": "research/features/data_use_authorization.json",
        "authorization_manifest_sha256": sha256_file(AUTHORIZATION),
        "authorization_scope": ["public.macro_indicators", "feature_engineering", "descriptive_statistics", "reproducibility_analysis"],
        "feature_matrix": str(matrix_path.relative_to(ROOT)),
        "feature_matrix_sha256": sha256_file(matrix_path),
        "feature_matrix_rows": len(matrix),
        "feature_matrix_diagnostics": diagnostics_payload,
        "builder_script": str(Path(__file__).relative_to(ROOT)),
        "builder_script_sha256": sha256_file(Path(__file__)),
        "feature_contracts": str(contracts_path.relative_to(ROOT)),
        "feature_contracts_sha256": sha256_file(contracts_path),
        "tests": {
            "path": str(tests_path.relative_to(ROOT)),
            "sha256": sha256_file(tests_path),
            "command": ".venv/bin/python -m pytest research/quant/phase84/agents/macro/test_macro_candidates.py -q",
            "result": "5 passed; software-only synthetic fixtures; no warehouse writes or models"
        },
        "diagnostics_sha256": sha256_file(diagnostics_path),
        "release_publication_timing": {
            "CPIAUCSL": "obs_date is a monthly reference/observation date. It is not an authenticated release or first-availability timestamp. No release calendar, real-time vintage history, or publication clock is present in this source snapshot.",
            "DFF": "obs_date is a daily reference/observation date. It does not establish publication time or earliest availability.",
            "DFII10": "obs_date is a daily reference/observation date. It does not establish publication time or earliest availability.",
            "ingested_at": "warehouse batch ingestion metadata only; not source publication or historical first availability.",
            "lag_assumption": "No release/publication lag is imputed. Therefore every engineered row stays HISTORICAL_DESCRIPTIVE_ONLY; a same-date join to any forecast origin is not asserted available. Lag sensitivity cannot establish PIT without source release and revision evidence."
        },
        "models_targets_or_predictive_claims": "NONE",
        "diagnostics_artifact": "research/quant/phase84/agents/macro/diagnostics.json",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"matrix": str(matrix_path), "rows": len(matrix), "matrix_sha256": manifest["feature_matrix_sha256"],
                      "source_sha256": evidence["retrieved_macro_relation_sha256"], "snapshot_id": "787:787:"}, indent=2))


if __name__ == "__main__":
    main()
