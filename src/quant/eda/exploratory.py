"""Build an explicitly non-PIT exploratory dataset from unverified labeled bars."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from quant.eda.datasets import export_dataset
from quant.eda.features import (
    FEATURE_REGISTRY,
    FEATURE_REGISTRY_VERSION,
    build_candidate_features,
)


def build_exploratory_xauusd_dataset(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    asset: str = "XAUUSD",
    horizon: int = 1,
    train_fraction: float = 0.8,
    run_id: str | None = None,
) -> dict[str, object]:
    """Export trailing close features with observation labels, never inferred clocks."""
    source = Path(input_path)
    if not source.is_file():
        raise FileNotFoundError(source)
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be a positive number of observations")
    if run_id is not None and (not isinstance(run_id, str) or not run_id.strip()):
        raise ValueError("run_id must be a non-empty string when supplied")
    row_run_id = run_id or Path(output_dir).name
    frame = pd.read_csv(source)
    required = {"trade_date", "symbol", "close", "source"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"market input is missing required columns: {missing}")
    frame = frame.loc[frame["symbol"].astype(str).eq(asset)].copy()
    if frame.empty:
        raise ValueError(f"market input has no rows for {asset}")
    frame["_observation_label"] = pd.to_datetime(frame["trade_date"], errors="coerce")
    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
    frame = frame.sort_values("_observation_label", kind="stable").reset_index(
        drop=True
    )
    if (
        frame["_observation_label"].isna().any()
        or frame["_observation_label"].duplicated().any()
    ):
        raise ValueError(
            "trade_date observation labels must be valid and unique for the selected asset"
        )
    if frame["close"].isna().any() or (frame["close"] <= 0).any():
        raise ValueError(
            "close must be finite and positive for exploratory target construction"
        )
    if frame["source"].isna().any() or frame["source"].nunique() != 1:
        raise ValueError(
            "exploratory dataset requires one explicit source label across selected rows"
        )

    bars = pd.DataFrame(
        {"close": frame["close"].to_numpy()}, index=pd.RangeIndex(len(frame))
    )
    all_features = build_candidate_features(bars)
    feature_columns = [
        feature_id
        for feature_id, definition in FEATURE_REGISTRY.items()
        if definition.eligible_for_predictive_screening and feature_id in all_features
    ]
    features = all_features.loc[:, feature_columns]
    target = np.log(frame["close"].shift(-horizon) / frame["close"])
    usable = features.notna().all(axis=1) & target.notna() & np.isfinite(target)
    retained_features = features.loc[usable].reset_index(drop=True)
    retained_target = pd.Series(
        target.loc[usable].to_numpy(dtype=float), name="forward_log_return"
    )
    retained_dates = frame.loc[usable, "trade_date"].astype(str).reset_index(drop=True)
    target_end_labels = (
        frame["trade_date"]
        .shift(-horizon)
        .loc[usable]
        .astype(str)
        .reset_index(drop=True)
    )
    metadata = pd.DataFrame(
        {
            "instrument_id": asset,
            "source_id": frame.loc[usable, "source"].astype(str).to_numpy(),
            "observation_date": retained_dates,
            "timing_status": "UNVERIFIED_OBSERVATION_LABEL",
            "feature_known_at_status": "ASSUMED_AFTER_CLOSE_AT_OBSERVATION_LABEL_UNVERIFIED",
            "target_start_observation_label": retained_dates,
            "target_end_observation_label": target_end_labels,
            "target_entry_price_convention": "input close at origin observation label; bar semantics unverified",
            "target_exit_price_convention": "input close at future horizon observation label; bar semantics unverified",
            "target_horizon_observations": horizon,
            "run_id": row_run_id,
            "config_version": "xauusd_exploratory_v1",
        }
    )
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    provenance = {
        "evidence": {
            "classification": "EXPLORATORY_UNVERIFIED_SOURCE_CLOCKS",
            "source_file_sha256": source_hash,
            "source_label": str(frame["source"].iloc[0]),
            "instrument_label": asset,
        },
        "processing_config": {
            "input_rows_for_asset": int(len(frame)),
            "exported_rows": int(len(retained_features)),
            "warmup_rows_excluded": int((~features.notna().all(axis=1)).sum()),
            "target_unavailable_rows_excluded": int((target.isna()).sum()),
            "candidate_features": feature_columns,
            "feature_registry_version": FEATURE_REGISTRY_VERSION,
            "target_formula": f"log(close[t+{horizon}] / close[t])",
            "target_observation_interval": {
                "start": "origin input close observation label (not asserted to be event or decision time)",
                "end": "future input close observation label at t+h (not asserted to be bar close availability)",
                "entry_price_convention": "close[t]; source price basis and executability unverified",
                "exit_price_convention": f"close[t+{horizon}]; source price basis and executability unverified",
                "cost_assumptions": "none; no trading or execution metrics computed",
            },
            "feature_known_at_assumption": "features use current/prior observation closes, assumed available only after the origin close label; not authenticated",
            "target_horizon_observations": horizon,
            "run_id": row_run_id,
            "config_version": "xauusd_exploratory_v1",
            "observation_label_column": "trade_date; not asserted to be event close or decision time",
            "excluded_clock_fields": [
                "decision_time",
                "feature_available_at",
                "bar_completed_at",
                "available_at",
            ],
            "source_pit_status": "BLOCKED",
        },
    }
    return export_dataset(
        retained_features,
        retained_target,
        metadata,
        output_dir,
        mode="exploratory_unverified",
        provenance=provenance,
        development_train_fraction=train_fraction,
        target_horizon_observations=horizon,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--asset", default="XAUUSD")
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    args = parser.parse_args()
    contract = build_exploratory_xauusd_dataset(
        args.input,
        args.output,
        asset=args.asset,
        horizon=args.horizon,
        train_fraction=args.train_fraction,
    )
    print(
        json.dumps(
            {
                "dataset": str(args.output),
                "status": contract["status"],
                "rows": contract["rows"],
                "features": contract["feature_columns"],
                "warning": contract["warning"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
