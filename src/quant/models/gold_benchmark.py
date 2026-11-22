"""Run the frozen controlled Gold 117-feature architecture benchmark."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits
import torch
from torch import nn

from quant.models.neural.gated_deltanet2 import GatedDeltaNet2
from quant.models.gold_benchmark_data import (
    CONTRACT_PATH,
    assert_contract_unchanged,
    load_benchmark,
    sha256_file,
    validate_predictions,
)
from quant.evaluation.metrics import forecasting_metrics

MODELS = (
    "zero_return",
    "ridge",
    "online_rls",
    "linear_delta",
    "kernel_delta",
    "neural_deltanet2",
)
SEED = 1729


def _check_windows(train: np.ndarray, validation: np.ndarray, test: np.ndarray) -> None:
    for x in (train, validation, test):
        if x.ndim != 3 or x.shape[1:] != (8, 117) or not np.isfinite(x).all():
            raise ValueError(
                "controlled model input must contain finite 8 x 117 windows"
            )


def _linear_train(
    x: np.ndarray, y: np.ndarray, alpha: float, *, penalize_intercept: bool = True
):
    design = np.column_stack((np.ones(len(x)), x))
    gram = design.T @ design
    gram.flat[:: len(gram) + 1] += alpha
    if not penalize_intercept:
        gram[0, 0] -= alpha
    factor = cho_factor(gram, lower=True)
    return cho_solve(factor, design.T @ y), factor


def _classical(train_x, train_y, test_x, test_ids, horizon):
    """Use the complete window; update online models only on matured test labels."""
    flat = train_x.reshape(len(train_x), -1)
    eval_flat = test_x.reshape(len(test_x), -1)
    a = np.column_stack((np.ones(len(flat)), flat))
    b = np.column_stack((np.ones(len(eval_flat)), eval_flat))
    ridge, _ = _linear_train(flat, train_y, 10.0, penalize_intercept=False)
    rls, factor = _linear_train(flat, train_y, 1.0)
    covariance = cho_solve(factor, np.eye(a.shape[1]))
    linear = np.zeros(a.shape[1])
    rng = np.random.default_rng(SEED)
    # The scale keeps projections non-degenerate for a 936-dimensional window.
    projection = rng.normal(0, 1 / np.sqrt(flat.shape[1]), size=(flat.shape[1], 128))
    phase = rng.uniform(0, 2 * np.pi, 128)

    def kernel(z):
        return np.column_stack(
            (np.ones(len(z)), np.sqrt(2 / 128) * np.cos(z @ projection + phase))
        )

    train_phi, eval_phi = kernel(flat), kernel(eval_flat)
    kernel_weights = np.zeros(129)
    for v, phi, y in zip(a, train_phi, train_y):
        linear += 0.1 * v * (y - v @ linear) / (1 + v @ v)
        kernel_weights += 0.1 * phi * (y - phi @ kernel_weights)
    return {
        "ridge": b @ ridge,
        "rls_state": (rls, covariance),
        "linear_state": linear,
        "kernel_state": kernel_weights,
        "evaluation_design": b,
        "evaluation_phi": eval_phi,
    }


def _online_predictions(states, y, ids, horizon):
    rls, covariance = states["rls_state"]
    linear, kernel = states["linear_state"], states["kernel_state"]
    x, phi = states["evaluation_design"], states["evaluation_phi"]
    predictions = {
        k: np.empty(len(ids)) for k in ("online_rls", "linear_delta", "kernel_delta")
    }
    cursor = 0
    for i, time_id in enumerate(ids):
        while cursor < i and ids[cursor] + horizon <= time_id:
            v = x[cursor]
            p_v = covariance @ v
            gain = p_v / (1 + v @ p_v)
            rls += gain * (y[cursor] - v @ rls)
            covariance -= np.outer(gain, p_v)
            linear += 0.1 * v * (y[cursor] - v @ linear) / (1 + v @ v)
            ph = phi[cursor]
            kernel += 0.1 * ph * (y[cursor] - ph @ kernel)
            cursor += 1
        predictions["online_rls"][i] = x[i] @ rls
        predictions["linear_delta"][i] = x[i] @ linear
        predictions["kernel_delta"][i] = phi[i] @ kernel
    return predictions


def _neural(train_x, train_y, validation_x, validation_y, test_x, epochs, device):
    torch.manual_seed(SEED)
    model = GatedDeltaNet2(117, 16, 8, 8).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    target_scale = float(np.std(train_y)) or 1.0
    tr = torch.tensor(train_x, dtype=torch.float32, device=device)
    val = torch.tensor(validation_x, dtype=torch.float32, device=device)
    test = torch.tensor(test_x, dtype=torch.float32, device=device)
    ty = torch.tensor(train_y / target_scale, dtype=torch.float32, device=device)
    vy = torch.tensor(validation_y / target_scale, dtype=torch.float32, device=device)
    rng = torch.Generator().manual_seed(SEED)
    best, best_epoch, best_state = float("inf"), 0, None
    history = []
    for epoch in range(epochs):
        model.train()
        for indices in torch.randperm(len(tr), generator=rng).split(64):
            indices = indices.to(device)
            optimizer.zero_grad()
            prediction, _ = model(tr[indices])
            loss = nn.functional.mse_loss(prediction[:, -1], ty[indices])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            prediction, _ = model(val)
            value = float(nn.functional.mse_loss(prediction[:, -1], vy))
        if not np.isfinite(value):
            raise ValueError("non-finite neural validation loss")
        history.append(value)
        if value < best:
            best, best_epoch = value, epoch + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    with torch.no_grad():
        output, _ = model(test)
    return (
        output[:, -1].cpu().numpy() * target_scale,
        sum(p.numel() for p in model.parameters()),
        best_epoch,
        history,
    )


def run(
    output: Path,
    *,
    epochs: int = 5,
    device: str = "cpu",
    contract_path: Path = CONTRACT_PATH,
):
    if epochs < 1:
        raise ValueError("epochs must be positive")
    if output.exists():
        raise ValueError(
            "output directory already exists; historical artifacts are immutable"
        )
    benchmark = load_benchmark(contract_path)
    # Full compatibility checks happen before constructing or fitting any model.
    for h in (1, 5, 20):
        _check_windows(
            *(benchmark.batch(h, p)[1] for p in ("train", "validation", "evaluation"))
        )
    records, predictions, training = [], [], {}
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for h in (1, 5, 20):
            train_ids, train_x, train_y = benchmark.batch(h, "train")
            val_ids, val_x, val_y = benchmark.batch(h, "validation")
            test_ids, test_x, test_y = benchmark.batch(h, "evaluation")
            started = time.perf_counter()
            states = _classical(train_x, train_y, test_x, test_ids, h)
            classical_time = time.perf_counter() - started
            results = {
                "zero_return": np.zeros(len(test_ids)),
                "ridge": states["ridge"],
                **_online_predictions(states, test_y, test_ids, h),
            }
            started = time.perf_counter()
            results["neural_deltanet2"], parameters, best_epoch, val_history = _neural(
                train_x, train_y, val_x, val_y, test_x, epochs, device
            )
            neural_time = time.perf_counter() - started
            training[str(h)] = {
                "epochs": epochs,
                "best_epoch": best_epoch,
                "validation_mse_scaled": val_history,
                "classical_fit_seconds_total": classical_time,
                "neural_fit_and_prediction_seconds": neural_time,
            }
            for name in MODELS:
                frame = pd.DataFrame(
                    {
                        "sample_id": test_ids,
                        "actual": test_y,
                        "prediction": results[name],
                    }
                )
                validate_predictions(test_ids, test_y, frame)
                frame.insert(0, "horizon", h)
                frame.insert(0, "model", name)
                frame["observation_date"] = benchmark.dates[test_ids]
                predictions.append(frame)
                metrics = forecasting_metrics(test_y, frame["prediction"].to_numpy())
                records.append(
                    {
                        "model": name,
                        "model_version": "controlled-v1",
                        "benchmark_version": benchmark.contract["protocol_version"],
                        "registry_sha256": benchmark.contract["feature_registry"][
                            "sha256"
                        ],
                        "feature_count": 0 if name == "zero_return" else 117,
                        "lookback": 8,
                        "horizon": h,
                        "train_count": len(train_ids),
                        "validation_count": len(val_ids),
                        "evaluation_count": len(test_ids),
                        "rmse": metrics["return_rmse"],
                        "mae": metrics["return_mae"],
                        "parameter_count": parameters
                        if name == "neural_deltanet2"
                        else (
                            937
                            if name in ("ridge", "online_rls", "linear_delta")
                            else (129 if name == "kernel_delta" else 0)
                        ),
                        "seed": SEED,
                        "update_policy": (
                            "online_matured_labels"
                            if name in ("online_rls", "linear_delta", "kernel_delta")
                            else "offline_fixed"
                        ),
                        "training_configuration": json.dumps(
                            {
                                "ridge_alpha": 10,
                                "rls_initial_precision": 1,
                                "delta_learning_rate": 0.1,
                                "kernel_features": 128,
                                "neural_epochs": epochs,
                                "neural_selected_epoch": best_epoch,
                            }
                        ),
                    }
                )
    # No artifact or ranking is written before all models pass alignment checks.
    assert_contract_unchanged(benchmark.contract)
    output.mkdir(parents=True, exist_ok=False)
    prediction_frame = pd.concat(predictions, ignore_index=True)
    prediction_frame.to_csv(
        output / "predictions.csv", index=False, float_format="%.17g"
    )
    prediction_hash = sha256_file(output / "predictions.csv")
    for record in records:
        record["prediction_artifact_sha256"] = prediction_hash
    pd.DataFrame(records).to_csv(
        output / "results.csv", index=False, float_format="%.17g"
    )
    preprocessing = {
        "fit_row_ids": benchmark.preprocessing_fit_rows.tolist(),
        "feature_order": list(benchmark.feature_names),
        "median": benchmark.medians.tolist(),
        "mean": benchmark.means.tolist(),
        "scale": benchmark.scales.tolist(),
    }
    (output / "preprocessing.json").write_text(
        json.dumps(preprocessing, indent=2, allow_nan=False) + "\n"
    )
    metadata = {
        "mode": "CONTROLLED_ARCHITECTURE",
        "status": "EXPLORATORY_UNVERIFIED_TIMING",
        "contract_sha256": benchmark.contract_sha256,
        "registry_sha256": benchmark.contract["feature_registry"]["sha256"],
        "training": training,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "torch": torch.__version__,
            "device": device,
        },
        "source_sha256": {
            str(p): sha256_file(p)
            for p in (
                Path(__file__),
                Path("src/quant/models/gold_benchmark_data.py"),
                Path("src/quant/models/gated_deltanet2.py"),
                Path("src/quant/models/unified_research_pipeline.py"),
                Path("src/quant/eda/datasets/contract.py"),
                Path("src/quant/models/metrics.py"),
            )
        },
        "artifacts": {
            f: sha256_file(output / f)
            for f in ("predictions.csv", "results.csv", "preprocessing.json")
        },
    }
    (output / "manifest.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n"
    )
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(
        json.dumps(run(args.output, epochs=args.epochs, device=args.device), indent=2)
    )


if __name__ == "__main__":
    main()
