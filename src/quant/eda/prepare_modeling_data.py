"""Prepare fold-safe modeling manifests without full-sample feature selection."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from quant.eda.validation.chronological import create_purged_walk_forward_splits


ROOT = Path(__file__).resolve().parents[3]
CLEANED = ROOT / "src" / "quant" / "data" / "cleaned"
HORIZONS = (1, 5, 20)
MIN_COVERAGE = 0.80
MIN_ABS_SPEARMAN = 0.02
N_SPLITS = 3


def _feature_columns(frame: pd.DataFrame) -> list[str]:
    excluded = {
        "trade_date",
        "horizon_observations",
        "gold_close",
        "source_report_date",
        "cot_age_days",
        "gold_ohlc_valid_source",
        "macro_availability_status",
        "macro_row_status",
        "macro_warmup_features",
        "macro_warmup_feature_count",
        "macro_source_missing_feature_count",
    }
    return [
        column
        for column in frame.columns
        if column not in excluded
        and not column.endswith(
            (
                "_obs_date",
                "_age_days",
                "_age_months",
                "_availability_status",
                "_is_carried",
            )
        )
        and pd.api.types.is_numeric_dtype(frame[column])
    ]


def _screen_training_fold(
    frame: pd.DataFrame,
    features: list[str],
    target: pd.Series,
    positions: tuple[int, ...],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    train = frame.iloc[list(positions)]
    train_target = target.iloc[list(positions)]
    for feature in features:
        values = pd.to_numeric(train[feature], errors="coerce")
        pair = (
            pd.DataFrame({"feature": values, "target": train_target})
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )
        coverage = float(values.notna().mean())
        rho = (
            pair["feature"].corr(pair["target"], method="spearman")
            if len(pair) >= 3
            else np.nan
        )
        selected = bool(
            coverage >= MIN_COVERAGE
            and pd.notna(rho)
            and abs(float(rho)) >= MIN_ABS_SPEARMAN
            and values.nunique(dropna=True) > 1
        )
        rows.append(
            {
                "feature": feature,
                "coverage": coverage,
                "spearman_rho": float(rho) if pd.notna(rho) else None,
                "selected": selected,
            }
        )
    return rows


def prepare_horizon(horizon: int) -> dict[str, object]:
    frame = pd.read_csv(CLEANED / f"h{horizon}_feature.csv", parse_dates=["trade_date"])
    frame = frame.sort_values("trade_date").reset_index(drop=True)
    target = np.log(frame["gold_close"].shift(-horizon) / frame["gold_close"])
    dates = frame["trade_date"].dt.tz_localize("UTC")
    label_end_positions = np.minimum(np.arange(len(frame)) + horizon, len(frame) - 1)
    label_ends = dates.iloc[label_end_positions]
    folds = create_purged_walk_forward_splits(
        dates,
        label_ends,
        n_splits=N_SPLITS,
        min_train_size=max(horizon * 20, len(frame) // 2),
        embargo_observations=horizon,
    )
    features = _feature_columns(frame)
    fold_records: list[dict[str, object]] = []
    selected_by_fold: list[set[str]] = []
    for fold in folds:
        selected = _screen_training_fold(frame, features, target, fold.train_indices)
        selected_by_fold.append({row["feature"] for row in selected if row["selected"]})
        fold_records.append(
            {
                "fold": fold.fold,
                "train_rows": len(fold.train_indices),
                "validation_rows": len(fold.validation_indices),
                "purged_rows": len(fold.purged_indices),
                "embargoed_rows": len(fold.embargoed_indices),
                "validation_start": fold.validation_start,
                "validation_end": fold.validation_end,
                "selected_features": sorted(selected_by_fold[-1]),
                "screening": selected,
            }
        )
    stable = sorted(set.intersection(*selected_by_fold)) if selected_by_fold else []
    stable_frame = frame[["trade_date", *stable]].dropna().reset_index(drop=True)
    if stable_frame.empty:
        raise ValueError(
            f"h={horizon} has no complete rows for stable fold-safe features"
        )
    stable_path = CLEANED / f"h{horizon}_feature_fold_safe_train.csv"
    stable_frame.to_csv(stable_path, index=False)
    result = {
        "schema_version": "1.0.0",
        "horizon": horizon,
        "source_file": f"h{horizon}_feature.csv",
        "target": f"log_return_forward_{horizon}",
        "target_definition": f"log(gold_close[t+{horizon}] / gold_close[t])",
        "screening": {
            "scope": "training_fold_only",
            "min_coverage": MIN_COVERAGE,
            "min_abs_spearman": MIN_ABS_SPEARMAN,
            "stable_features": stable,
        },
        "split_policy": {
            "n_splits": N_SPLITS,
            "chronological": True,
            "embargo_observations": horizon,
            "purged_label_overlap": True,
        },
        "folds": fold_records,
        "stable_train_file": stable_path.name,
        "stable_train_rows": int(len(stable_frame)),
        "pit_status": "PIT_CONSERVATIVE",
        "modeling_status": "READY_FOR_FOLD_SAFE_MODELING",
    }
    path = CLEANED / f"h{horizon}_modeling_manifest.json"
    path.write_text(
        json.dumps(result, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    return result


def main() -> None:
    manifests = [prepare_horizon(horizon) for horizon in HORIZONS]
    print("Fold-safe modeling manifests created:")
    for manifest in manifests:
        print(
            f"h={manifest['horizon']}: "
            f"stable_features={len(manifest['screening']['stable_features'])}, "
            f"folds={len(manifest['folds'])}"
        )


if __name__ == "__main__":
    main()
