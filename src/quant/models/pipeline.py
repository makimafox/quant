"""Train AutoGluon on a frozen Gold dataset.

Warehouse dates are
observation labels; this pipeline does not claim verified point-in-time timing.
"""

from __future__ import annotations

from quant.models.benchmark_metadata import native_benchmark_metadata

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quant.eda.datasets import load_dataset
from quant.models.gold_dataset import (
    _is_compatible_dataset,
    chronological_fit_tuning_indices,
)


def run_gold_model_pipeline(
    dataset_dir: str | Path,
    model_dir: str | Path,
    *,
    horizon: int = 1,
    train_fraction: float = 0.8,
    time_limit: int = 300,
) -> dict[str, Any]:
    """Fit AutoGluon and report holdout prices from an frozen dataset."""
    if (
        isinstance(time_limit, bool)
        or not isinstance(time_limit, int)
        or time_limit < 1
    ):
        raise ValueError("time_limit must be a positive integer number of seconds")
    dataset_path = Path(dataset_dir)
    if not dataset_path.is_dir():
        raise ValueError("frozen dataset directory does not exist")
    if not _is_compatible_dataset(dataset_path, horizon, train_fraction):
        raise ValueError(
            "frozen dataset is incompatible with the requested horizon or split"
        )
    x, y, metadata, dataset_contract = load_dataset(
        dataset_path, mode="exploratory_unverified"
    )
    split_path = dataset_path / dataset_contract["development_split"]["path"]
    split_definition = json.loads(split_path.read_text(encoding="utf-8"))
    if split_definition.get("target_horizon_observations") != horizon or not np.isclose(
        split_definition.get("train_fraction_before_horizon_purge", float("nan")),
        train_fraction,
        rtol=0,
        atol=1e-12,
    ):
        raise ValueError(
            "existing dataset horizon or train fraction differs from CLI options"
        )
    split = split_definition["final_development_split"]
    train_indices = np.asarray(split["train_row_indices"], dtype=int)
    evaluation_indices = np.asarray(split["evaluation_row_indices"], dtype=int)
    if len(train_indices) < 2 or len(evaluation_indices) == 0:
        raise ValueError(
            "dataset split needs at least two training rows and one holdout row"
        )
    if (
        np.any(np.diff(train_indices) <= 0)
        or np.any(np.diff(evaluation_indices) <= 0)
        or train_indices[-1] + horizon >= evaluation_indices[0]
    ):
        raise ValueError(
            "outer training labels overlap or are not ordered before the holdout"
        )
    fit_indices, tuning_indices, inner_purged_indices = (
        chronological_fit_tuning_indices(train_indices, horizon=horizon)
    )

    from autogluon.tabular import TabularPredictor

    model_dir = Path(model_dir)
    if model_dir.exists():
        base_model_dir = model_dir / "autogluon_run"
        model_dir = base_model_dir
        suffix = 2
        while model_dir.exists():
            model_dir = base_model_dir.with_name(f"autogluon_run_{suffix}")
            suffix += 1
    model_dir.mkdir(parents=True, exist_ok=False)
    predictor_path = model_dir / "autogluon_model"
    train_data = x.iloc[fit_indices].copy().apply(pd.to_numeric, errors="coerce")
    tuning_data = x.iloc[tuning_indices].copy().apply(pd.to_numeric, errors="coerce")
    evaluation_data = (
        x.iloc[evaluation_indices].copy().apply(pd.to_numeric, errors="coerce")
    )
    train_data = train_data.replace([np.inf, -np.inf], np.nan)
    tuning_data = tuning_data.replace([np.inf, -np.inf], np.nan)
    evaluation_data = evaluation_data.replace([np.inf, -np.inf], np.nan)
    train_data["target"] = y.iloc[fit_indices].to_numpy(dtype=float)
    tuning_data["target"] = y.iloc[tuning_indices].to_numpy(dtype=float)
    predictor = TabularPredictor(
        label="target",
        problem_type="regression",
        eval_metric="root_mean_squared_error",
        path=str(predictor_path),
        verbosity=2,
    )
    predictor.fit(
        train_data=train_data,
        tuning_data=tuning_data,
        presets="medium_quality",
        time_limit=time_limit,
    )
    predicted_returns = predictor.predict(evaluation_data).to_numpy(dtype=float)
    model_dir = Path(model_dir)

    actual_returns = y.to_numpy(dtype=float)[evaluation_indices]
    target_metadata = metadata.iloc[evaluation_indices].reset_index(drop=True)
    predicted_prices = target_metadata["origin_gold_close"].to_numpy(
        dtype=float
    ) * np.exp(predicted_returns)
    actual_prices = target_metadata["target_gold_close"].to_numpy(dtype=float)
    prediction_rows = pd.DataFrame(
        {
            "observation_date_label": target_metadata["observation_date"],
            "feature_observation_date": target_metadata["feature_observation_date"],
            "target_end_observation_label": target_metadata[
                "target_end_observation_label"
            ],
            "origin_gold_close": target_metadata["origin_gold_close"],
            "actual_future_gold_close": actual_prices,
            "predicted_future_gold_close": predicted_prices,
            "target_horizon_observations": horizon,
            "timing_status": target_metadata["timing_status"],
        }
    )

    residual_returns = actual_returns - predicted_returns
    residual_prices = actual_prices - predicted_prices
    metrics = {
        **native_benchmark_metadata(),
        "status": "EXPLORATORY_ONLY_UNVERIFIED_TIMING",
        "model": "autogluon",
        "best_model": predictor.model_best,
        "rows_train": int(len(fit_indices)),
        "rows_tuning": int(len(tuning_indices)),
        "rows_purged_before_tuning": int(len(inner_purged_indices)),
        "rows_holdout": int(len(evaluation_indices)),
        "inner_validation_method": "chronological_tail_block_with_horizon_purge",
        "outer_holdout_method": "chronological_with_horizon_purge",
        "tuning_first_observation": str(
            metadata["observation_date"].iloc[tuning_indices[0]]
        ),
        "tuning_last_observation": str(
            metadata["observation_date"].iloc[tuning_indices[-1]]
        ),
        "return_mae": float(np.mean(np.abs(residual_returns))),
        "return_rmse": float(np.sqrt(np.mean(residual_returns**2))),
        "price_mae": float(np.mean(np.abs(residual_prices))),
        "price_rmse": float(np.sqrt(np.mean(residual_prices**2))),
        "target_horizon_observations": horizon,
        "time_limit_seconds": time_limit,
        "tuning_observation_range": [
            str(metadata["observation_date"].iloc[tuning_indices[0]]),
            str(metadata["observation_date"].iloc[tuning_indices[-1]]),
        ],
        "holdout_observation_range": [
            str(metadata["observation_date"].iloc[evaluation_indices[0]]),
            str(metadata["observation_date"].iloc[evaluation_indices[-1]]),
        ],
        "performance_claim": "PROHIBITED_EXPLORATORY_DIAGNOSTIC_ONLY",
    }
    prediction_path = model_dir / "gold_price_predictions.csv"
    prediction_rows.to_csv(prediction_path, index=False, float_format="%.17g")
    (model_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    artifact = {
        "model": "autogluon",
        "best_model": predictor.model_best,
        "feature_columns": list(x.columns),
        "predictor_path": "autogluon_model",
        "time_limit_seconds": time_limit,
        "target_transform": "predicted_future_gold_close = origin_gold_close * exp(predicted_log_return)",
        "status": "EXPLORATORY_UNVERIFIED",
    }
    artifact_path = model_dir / "model_artifact.json"
    artifact_path.write_text(
        json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    artifact_files = {}
    for path in sorted(model_dir.rglob("*")):
        if not path.is_file() or path.name == "manifest.json":
            continue
        artifact_files[path.relative_to(model_dir).as_posix()] = {
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    (model_dir / "manifest.json").write_text(
        json.dumps(
            {"status": "EXPLORATORY_UNVERIFIED", "artifacts": artifact_files},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "dataset": dataset_contract,
        "dataset_path": dataset_path,
        "metrics": metrics,
        "model_output": model_dir,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="New directory for the frozen dataset",
    )
    parser.add_argument(
        "--model-output",
        type=Path,
        required=True,
        help="New directory for model artifacts",
    )
    parser.add_argument(
        "--horizon", type=int, default=1, help="Forward horizon in Gold observations"
    )
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument(
        "--time-limit",
        type=int,
        default=300,
        help="AutoGluon training limit in seconds (default: 300)",
    )
    args = parser.parse_args(argv)
    result = run_gold_model_pipeline(
        args.dataset,
        args.model_output,
        horizon=args.horizon,
        train_fraction=args.train_fraction,
        time_limit=args.time_limit,
    )
    print(
        json.dumps(
            {
                "dataset": str(result["dataset_path"]),
                "model_output": str(result["model_output"]),
                "price_predictions": str(
                    result["model_output"] / "gold_price_predictions.csv"
                ),
                "dataset_status": result["dataset"].get("status"),
                "metrics": result["metrics"],
                "research_classification": result["dataset"].get(
                    "research_classification"
                ),
                "performance_claim": "PROHIBITED_EXPLORATORY_DIAGNOSTIC_ONLY",
            },
            indent=2,
            sort_keys=True,
            default=str,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
