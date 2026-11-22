"""Online residual-learning variants of the 40-model Gold benchmark.

Each existing model supplies its usual forecast. A separate, per-model normalized
LMS residual learner adapts from evaluation labels once they mature. This does
not update the underlying neural, tree, or other batch-model parameters.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quant.models.gold_benchmark_data import (
    assert_contract_unchanged,
    load_benchmark,
    sha256_file,
    validate_predictions,
)
from quant.models.gold_permutation_feature_run import ALL_MODELS, run as run_base
from quant.evaluation.metrics import forecasting_metrics


def online_residual_forecast(ids, features, targets, base, horizon, learning_rate=0.1):
    """Predict sequentially; train on residuals from forecasts made at earlier times."""
    ids = np.asarray(ids)
    features = np.asarray(features, dtype=float)
    targets = np.asarray(targets, dtype=float)
    base = np.asarray(base, dtype=float)
    n = len(ids)
    if (
        horizon < 1
        or not 0 < learning_rate <= 1
        or features.ndim != 2
        or len(features) != n
        or targets.shape != (n,)
        or base.shape != (n,)
        or not np.issubdtype(ids.dtype, np.integer)
        or np.any(np.diff(ids) <= 0)
        or not np.isfinite(features).all()
        or not np.isfinite(targets).all()
        or not np.isfinite(base).all()
    ):
        raise ValueError("invalid online inputs, horizon, or learning rate")
    x = np.column_stack((np.ones(n), features))
    weights = np.zeros(x.shape[1])
    forecasts = np.empty(n)
    corrections = np.empty(n)
    updates = np.empty(n, dtype=int)
    cursor = 0
    for i in range(n):
        while cursor < i and ids[cursor] + horizon <= ids[i]:
            # Learn the residual against the original base forecast saved at prediction time.
            error = targets[cursor] - base[cursor] - weights @ x[cursor]
            weights += learning_rate * error * x[cursor] / (1.0 + x[cursor] @ x[cursor])
            cursor += 1
        corrections[i] = weights @ x[i]
        forecasts[i] = base[i] + corrections[i]
        updates[i] = cursor
    if not np.isfinite(forecasts).all():
        raise ValueError("online residual learner produced non-finite predictions")
    return forecasts, corrections, updates


def run(
    output: Path,
    *,
    selected_count=30,
    repeats=5,
    epochs=50,
    patience=5,
    device="cpu",
    learning_rate=0.1,
):
    if output.exists():
        raise ValueError("output exists; use a new directory")
    if not 0 < learning_rate <= 1:
        raise ValueError("learning rate must be in (0, 1]")
    benchmark = load_benchmark()
    assert_contract_unchanged(benchmark.contract)
    output.mkdir(parents=True)
    base_dir = output / "base"
    run_base(
        base_dir,
        selected_count=selected_count,
        repeats=repeats,
        epochs=epochs,
        patience=patience,
        device=device,
    )
    source = pd.read_csv(base_dir / "predictions.csv", float_precision="round_trip")
    selection = json.loads((base_dir / "selected_features.json").read_text())
    if len(set(ALL_MODELS)) != 40:
        raise ValueError("expected 40 distinct benchmark models")
    results, predictions = [], []
    for horizon in (1, 5, 20):
        ids, windows, targets = benchmark.batch(horizon, "evaluation")
        selected = set(selection[str(horizon)]["feature_ids"])
        mask = np.array([name in selected for name in benchmark.feature_names])
        if mask.sum() != len(selected):
            raise ValueError("selected feature registry mismatch")
        features = windows[:, -1, mask]
        for name in ALL_MODELS:
            part = source.loc[
                (source.model == name) & (source.horizon == horizon)
            ].copy()
            validate_predictions(ids, targets, part)
            base = part.prediction.to_numpy(float)
            forecast, correction, updates = online_residual_forecast(
                ids, features, targets, base, horizon, learning_rate
            )
            part["base_prediction"] = base
            part["online_correction"] = correction
            part["prediction"] = forecast
            part["matured_update_count"] = updates
            predictions.append(part)
            metrics = forecasting_metrics(targets, forecast)
            results.append(
                {
                    "model": name,
                    "horizon": horizon,
                    "evaluation_count": len(ids),
                    "rmse": metrics["return_rmse"],
                    "mae": metrics["return_mae"],
                    "update_policy": "normalized_lms_residual_on_matured_evaluation_labels",
                    "learning_rate": learning_rate,
                }
            )
    pd.concat(predictions, ignore_index=True).to_csv(
        output / "predictions.csv", index=False, float_format="%.17g"
    )
    pd.DataFrame(results).to_csv(
        output / "results.csv", index=False, float_format="%.17g"
    )
    assert_contract_unchanged(benchmark.contract)
    manifest = {
        "protocol": "gold-40-online-residual-v1",
        "status": "EXPLORATORY_UNVERIFIED_TIMING",
        "contract_sha256": benchmark.contract_sha256,
        "models": list(ALL_MODELS),
        "horizons": [1, 5, 20],
        "learning_rate": learning_rate,
        "update_policy": "per-model normalized LMS on residuals after label maturity",
        "base_policy": "underlying model parameters retain their existing update policy",
        "source_sha256": sha256_file(Path(__file__)),
        "base_manifest_sha256": sha256_file(base_dir / "manifest.json"),
        "artifacts": {
            name: sha256_file(output / name)
            for name in ("predictions.csv", "results.csv")
        },
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selected-count", type=int, default=30)
    parser.add_argument("--permutation-repeats", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--learning-rate", type=float, default=0.1)
    args = parser.parse_args()
    run(
        args.output,
        selected_count=args.selected_count,
        repeats=args.permutation_repeats,
        epochs=args.epochs,
        patience=args.patience,
        device=args.device,
        learning_rate=args.learning_rate,
    )


if __name__ == "__main__":
    main()
