"""Exploratory chronological comparison of kernel-delta and classical models.

Run with ``python -m quant.models.delta_pipeline --dataset PATH --output PATH``.
The delta model is fixed-feature online regression, not a trained neural DeltaNet.
"""

from __future__ import annotations

from quant.models.benchmark_metadata import native_benchmark_metadata

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quant.eda.datasets import load_dataset
from quant.evaluation.metrics import forecasting_metrics
from quant.models.linear.ridge import _ridge_fit_predict


def compare_models(
    features: pd.DataFrame,
    target: np.ndarray,
    timeline: np.ndarray,
    train_indices: np.ndarray,
    evaluation_indices: np.ndarray,
    *,
    horizon: int,
    learning_rate: float = 0.1,
    rff_features: int = 128,
    bandwidth: float = 1.0,
    seed: int = 1729,
) -> pd.DataFrame:
    """Fit on earlier rows and predict before updating with matured labels.

    Timeline values are canonical observation positions, not filtered row numbers.
    Preprocessing and the random feature map are fixed using training rows only.
    """
    x = features.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    x[~np.isfinite(x)] = np.nan
    y = np.asarray(target, dtype=float)
    time = np.asarray(timeline)
    train = np.asarray(train_indices)
    evaluation = np.asarray(evaluation_indices)
    if (
        x.ndim != 2
        or not x.shape[1]
        or y.shape != (len(x),)
        or not np.isfinite(y).all()
        or time.shape != (len(x),)
        or not np.issubdtype(time.dtype, np.integer)
        or np.any(np.diff(time) <= 0)
    ):
        raise ValueError(
            "features, finite target, and increasing integer timeline must align"
        )
    if (
        isinstance(horizon, bool)
        or not isinstance(horizon, int)
        or horizon < 1
        or isinstance(rff_features, bool)
        or not isinstance(rff_features, int)
        or rff_features < 1
        or not np.isfinite(learning_rate)
        or learning_rate <= 0
        or not np.isfinite(bandwidth)
        or bandwidth <= 0
    ):
        raise ValueError("invalid horizon or delta model parameters")
    for rows in (train, evaluation):
        if (
            rows.ndim != 1
            or not len(rows)
            or not np.issubdtype(rows.dtype, np.integer)
            or np.any(rows < 0)
            or np.any(rows >= len(x))
            or np.any(np.diff(rows) <= 0)
        ):
            raise ValueError(
                "split indices must be non-empty, ordered, unique, and in range"
            )
    if time[train[-1]] + horizon >= time[evaluation[0]]:
        raise ValueError(
            "training labels must end strictly before the evaluation block"
        )

    training = x[train]
    # An all-missing training column carries no information; use zero for it.
    medians = np.array(
        [
            np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 0.0
            for col in training.T
        ]
    )
    x = np.where(np.isnan(x), medians, x)
    mean = x[train].mean(axis=0)
    scale = x[train].std(axis=0)
    scale[scale == 0] = 1.0
    linear = np.column_stack((np.ones(len(x)), (x - mean) / scale))
    rng = np.random.default_rng(seed)
    weights = rng.normal(0, 1 / bandwidth, size=(x.shape[1], rff_features))
    phase = rng.uniform(0, 2 * np.pi, size=rff_features)
    kernel = np.column_stack(
        (
            np.ones(len(x)),
            np.sqrt(2 / rff_features) * np.cos(linear[:, 1:] @ weights + phase),
        )
    )
    ridge, _ = _ridge_fit_predict(
        pd.DataFrame(x[train]), y[train], pd.DataFrame(x[evaluation])
    )
    delta_weights = np.zeros(kernel.shape[1])
    linear_delta_weights = np.zeros(linear.shape[1])
    rls_weights = np.zeros(linear.shape[1])
    covariance = np.eye(linear.shape[1])
    pending: list[int] = []
    cursor = 0
    records = []
    for row in np.r_[train, evaluation]:
        while cursor < len(pending) and time[pending[cursor]] + horizon <= time[row]:
            previous = pending[cursor]
            phi = kernel[previous]
            delta_weights += learning_rate * phi * (y[previous] - phi @ delta_weights)
            vec = linear[previous]
            # Normalize the linear step by feature energy for stable updates.
            linear_delta_weights += (
                learning_rate
                * vec
                * (y[previous] - vec @ linear_delta_weights)
                / (1.0 + vec @ vec)
            )
            gain = covariance @ vec / (1.0 + vec @ covariance @ vec)
            rls_weights += gain * (y[previous] - vec @ rls_weights)
            covariance -= np.outer(gain, vec @ covariance)
            cursor += 1
        if row >= evaluation[0]:
            records.append(
                {
                    "row_index": int(row),
                    "timeline_index": int(time[row]),
                    "actual": float(y[row]),
                    "zero_return": 0.0,
                    "ridge": float(ridge[len(records)]),
                    "online_rls": float(linear[row] @ rls_weights),
                    "linear_delta": float(linear[row] @ linear_delta_weights),
                    "kernel_delta": float(kernel[row] @ delta_weights),
                }
            )
        pending.append(int(row))
    return pd.DataFrame(records)


def run_delta_comparison(
    dataset: str | Path, output: str | Path, *, horizon: int = 1
) -> dict:
    """Evaluate a frozen Gold dataset and write exploratory comparison artifacts."""
    dataset, output = Path(dataset), Path(output)
    x, y, metadata, contract = load_dataset(dataset, mode="exploratory_unverified")
    split_path = dataset / contract["development_split"]["path"]
    split_definition = json.loads(split_path.read_text(encoding="utf-8"))
    if split_definition.get("target_horizon_observations") != horizon:
        raise ValueError("requested horizon does not match frozen dataset")
    split = split_definition["final_development_split"]
    predictions = compare_models(
        x,
        y.to_numpy(dtype=float),
        metadata["canonical_timeline_index"].to_numpy(),
        np.asarray(split["train_row_indices"], dtype=int),
        np.asarray(split["evaluation_row_indices"], dtype=int),
        horizon=horizon,
    )
    predictions.insert(
        2,
        "observation_date",
        metadata.iloc[predictions.row_index]["observation_date"].to_numpy(),
    )
    metrics = {
        name: forecasting_metrics(
            predictions.actual.to_numpy(), predictions[name].to_numpy()
        )
        for name in ("zero_return", "ridge", "online_rls", "kernel_delta")
    }
    summary = {
        **native_benchmark_metadata(),
        "status": "EXPLORATORY_ONLY_UNVERIFIED_TIMING",
        "performance_claim": "PROHIBITED_EXPLORATORY_DIAGNOSTIC_ONLY",
        "dataset": str(dataset),
        "contract_sha256": hashlib.sha256(
            (dataset / "contract.json").read_bytes()
        ).hexdigest(),
        "split_sha256": hashlib.sha256(split_path.read_bytes()).hexdigest(),
        "horizon": horizon,
        "update_policy": "predict then update when label matures; no evaluation-label tuning",
        "delta_parameters": {
            "learning_rate": 0.1,
            "random_features": 128,
            "bandwidth": 1.0,
            "seed": 1729,
        },
        "metrics": metrics,
    }
    output.mkdir(parents=True, exist_ok=False)
    predictions.to_csv(output / "predictions.csv", index=False, float_format="%.17g")
    (output / "metrics.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--horizon", type=int, default=1)
    args = parser.parse_args(argv)
    print(
        json.dumps(
            run_delta_comparison(args.dataset, args.output, horizon=args.horizon),
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
