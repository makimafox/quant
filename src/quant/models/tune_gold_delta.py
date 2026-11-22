"""Validation-only tuning of three delta models on the frozen Gold benchmark."""

from __future__ import annotations

import argparse
import itertools
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch
from torch import nn

from quant.models.neural.gated_deltanet2 import GatedDeltaNet2
from quant.models.gold_benchmark_data import (
    assert_contract_unchanged,
    load_benchmark,
    sha256_file,
    validate_predictions,
)
from quant.evaluation.metrics import forecasting_metrics

SEED = 1729
LINEAR_GRID = tuple(
    {"learning_rate": rate, "l2": l2}
    for rate, l2 in itertools.product((0.01, 0.1, 0.5, 1.0), (0.0, 0.001))
)
KERNEL_GRID = tuple(
    {"features": features, "bandwidth": bandwidth, "learning_rate": rate, "l2": l2}
    for features, bandwidth, rate, l2 in itertools.product(
        (64, 128), (0.5, 1.0, 2.0), (0.03, 0.1, 0.3), (0.0, 0.001)
    )
)
NEURAL_GRID = tuple(
    {
        "hidden_dim": hidden,
        "key_dim": memory,
        "value_dim": memory,
        "learning_rate": rate,
    }
    for hidden, memory, rate in (
        (16, 8, 0.001),
        (16, 8, 0.0003),
        (32, 16, 0.001),
        (32, 16, 0.0003),
    )
)


def features_for(
    model: str, windows: np.ndarray, config: dict
) -> tuple[np.ndarray, dict]:
    flat = windows.reshape(len(windows), -1)
    if model == "linear_delta":
        return np.column_stack((np.ones(len(flat)), flat)), {}
    rng = np.random.default_rng(SEED)
    projection = rng.normal(
        0,
        1 / (np.sqrt(flat.shape[1]) * config["bandwidth"]),
        size=(flat.shape[1], config["features"]),
    )
    phase = rng.uniform(0, 2 * np.pi, config["features"])
    phi = np.column_stack(
        (
            np.ones(len(flat)),
            np.sqrt(2 / config["features"]) * np.cos(flat @ projection + phase),
        )
    )
    return phi, {"projection": projection, "phase": phase}


def online_forecast(
    train_phi, train_y, eval_phi, eval_y, eval_ids, horizon, config, *, normalized
):
    """Fit on train, then prequentially predict before applying matured labels."""
    weights = np.zeros(train_phi.shape[1])
    rate, l2 = config["learning_rate"], config["l2"]

    def update(phi, y):
        weights[1:] *= 1 - rate * l2
        step = rate / (1 + phi @ phi) if normalized else rate
        weights[:] += step * phi * (y - phi @ weights)

    for phi, y in zip(train_phi, train_y):
        update(phi, y)
    predictions = np.empty(len(eval_ids))
    cursor = 0
    for i, t in enumerate(eval_ids):
        while cursor < i and eval_ids[cursor] + horizon <= t:
            update(eval_phi[cursor], eval_y[cursor])
            cursor += 1
        predictions[i] = eval_phi[i] @ weights
    if not np.isfinite(predictions).all() or not np.isfinite(weights).all():
        raise ValueError("non-finite online model output")
    return predictions, weights


def fit_neural(train_x, train_y, val_x, val_y, config, *, epochs, device):
    torch.manual_seed(SEED)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(SEED)
    model = GatedDeltaNet2(
        117, config["hidden_dim"], config["key_dim"], config["value_dim"]
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    scale = float(np.std(train_y)) or 1.0
    tx = torch.tensor(train_x, dtype=torch.float32, device=device)
    vx = torch.tensor(val_x, dtype=torch.float32, device=device)
    ty = torch.tensor(train_y / scale, dtype=torch.float32, device=device)
    vy = torch.tensor(val_y / scale, dtype=torch.float32, device=device)
    rng = torch.Generator().manual_seed(SEED)
    best_loss, best_epoch, best_state, history = float("inf"), 0, None, []
    for epoch in range(epochs):
        model.train()
        for ix in torch.randperm(len(tx), generator=rng).split(64):
            ix = ix.to(device)
            optimizer.zero_grad()
            forecast, _ = model(tx[ix])
            loss = nn.functional.mse_loss(forecast[:, -1], ty[ix])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            prediction, _ = model(vx)
            validation = float(nn.functional.mse_loss(prediction[:, -1], vy))
        if not np.isfinite(validation):
            raise ValueError("non-finite neural validation loss")
        history.append(validation)
        if validation < best_loss:
            best_loss, best_epoch = validation, epoch + 1
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
    model.load_state_dict(best_state)
    return model, scale, best_epoch, history


def run(output: Path, *, epochs=8, device="cpu"):
    if output.exists() or epochs < 1:
        raise ValueError("output must be new and epochs must be positive")
    benchmark = load_benchmark()
    torch.set_num_threads(1)
    search, choices, trained = [], {}, {}
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        # Selection across all horizons completes before evaluation targets are accessed.
        for h in (1, 5, 20):
            _, tx, ty = benchmark.batch(h, "train")
            vi, vx, vy = benchmark.batch(h, "validation")
            for model, grid in (
                ("linear_delta", LINEAR_GRID),
                ("kernel_delta", KERNEL_GRID),
            ):
                for number, config in enumerate(grid):
                    train_phi, _ = features_for(model, tx, config)
                    val_phi, _ = features_for(model, vx, config)
                    pred, _ = online_forecast(
                        train_phi,
                        ty,
                        val_phi,
                        vy,
                        vi,
                        h,
                        config,
                        normalized=model == "linear_delta",
                    )
                    score = float(np.sqrt(np.mean((pred - vy) ** 2)))
                    search.append(
                        {
                            "horizon": h,
                            "model": model,
                            "candidate": number,
                            "config": json.dumps(config, sort_keys=True),
                            "validation_rmse": score,
                            "selected_epoch": None,
                        }
                    )
                candidates = [
                    r for r in search if r["horizon"] == h and r["model"] == model
                ]
                best = min(
                    candidates, key=lambda r: (r["validation_rmse"], r["candidate"])
                )
                choices[(h, model)] = json.loads(best["config"])
            neural_candidates = []
            for number, config in enumerate(NEURAL_GRID):
                model, scale, epoch, history = fit_neural(
                    tx, ty, vx, vy, config, epochs=epochs, device=device
                )
                score = float(np.sqrt(min(history)) * scale)
                record = {
                    "horizon": h,
                    "model": "neural_deltanet2",
                    "candidate": number,
                    "config": json.dumps(config, sort_keys=True),
                    "validation_rmse": score,
                    "selected_epoch": epoch,
                    "validation_loss_scaled": json.dumps(history),
                }
                search.append(record)
                neural_candidates.append((score, number, model, scale, epoch, config))
            _, _, model, scale, epoch, config = min(
                neural_candidates, key=lambda item: (item[0], item[1])
            )
            choices[(h, "neural_deltanet2")] = {**config, "selected_epoch": epoch}
            trained[h] = (model, scale)
        predictions, results, artifacts = [], [], {}
        for h in (1, 5, 20):
            ti, tx, ty = benchmark.batch(h, "train")
            vi, vx, vy = benchmark.batch(h, "validation")
            ei, ex, ey = benchmark.batch(h, "evaluation")
            for name in ("linear_delta", "kernel_delta", "neural_deltanet2"):
                config = choices[(h, name)]
                if name == "neural_deltanet2":
                    model, scale = trained[h]
                    model.eval()
                    with torch.no_grad():
                        yhat, _ = model(
                            torch.tensor(ex, dtype=torch.float32, device=device)
                        )
                    prediction = yhat[:, -1].cpu().numpy() * scale
                    artifacts[f"{name}_h{h}"] = {
                        "state_dict": model.state_dict(),
                        "target_scale": scale,
                        "config": config,
                    }
                    parameters = sum(p.numel() for p in model.parameters())
                else:
                    train_phi, _ = features_for(name, tx, config)
                    eval_phi, mapping = features_for(name, ex, config)
                    prediction, weights = online_forecast(
                        train_phi,
                        ty,
                        eval_phi,
                        ey,
                        ei,
                        h,
                        config,
                        normalized=name == "linear_delta",
                    )
                    artifacts[f"{name}_h{h}"] = {
                        "weights_after_evaluation": weights,
                        **mapping,
                    }
                    parameters = len(weights)
                frame = pd.DataFrame(
                    {"sample_id": ei, "actual": ey, "prediction": prediction}
                )
                validate_predictions(ei, ey, frame)
                frame.insert(0, "horizon", h)
                frame.insert(0, "model", name)
                frame["observation_date"] = benchmark.dates[ei]
                predictions.append(frame)
                score = forecasting_metrics(ey, prediction)
                results.append(
                    {
                        "model": name,
                        "model_version": "validation-tuned-v1",
                        "horizon": h,
                        "benchmark_version": benchmark.contract["protocol_version"],
                        "contract_sha256": benchmark.contract_sha256,
                        "registry_sha256": benchmark.contract["feature_registry"][
                            "sha256"
                        ],
                        "train_count": len(ti),
                        "validation_count": len(vi),
                        "evaluation_count": len(ei),
                        "lookback": 8,
                        "feature_count": 117,
                        "rmse": score["return_rmse"],
                        "mae": score["return_mae"],
                        "parameter_count": parameters,
                        "seed": SEED,
                        "update_policy": "offline_fixed"
                        if name == "neural_deltanet2"
                        else "online_matured_labels",
                        "selected_configuration": json.dumps(config, sort_keys=True),
                    }
                )
    assert_contract_unchanged(benchmark.contract)
    output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(search).to_csv(
        output / "validation_search.csv", index=False, float_format="%.17g"
    )
    pd.concat(predictions, ignore_index=True).to_csv(
        output / "predictions.csv", index=False, float_format="%.17g"
    )
    digest = sha256_file(output / "predictions.csv")
    for row in results:
        row["prediction_artifact_sha256"] = digest
    pd.DataFrame(results).to_csv(
        output / "results.csv", index=False, float_format="%.17g"
    )
    for name, artifact in artifacts.items():
        if name.startswith("neural_"):
            torch.save(artifact, output / f"{name}.pt")
        else:
            np.savez_compressed(output / f"{name}.npz", **artifact)
    metadata = {
        "status": "EXPLORATORY_UNVERIFIED_TIMING",
        "mode": "CONTROLLED_ARCHITECTURE",
        "contract_sha256": benchmark.contract_sha256,
        "registry_sha256": benchmark.contract["feature_registry"]["sha256"],
        "selection": "minimum validation RMSE per model and horizon; no evaluation labels used in selection; validation labels not carried into evaluation state",
        "selection_candidates": {
            "linear": len(LINEAR_GRID),
            "kernel": len(KERNEL_GRID),
            "neural": len(NEURAL_GRID),
        },
        "epochs": epochs,
        "seed": SEED,
        "elapsed_seconds": time.perf_counter() - started,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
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
            p.name: sha256_file(p) for p in sorted(output.iterdir()) if p.is_file()
        },
    }
    (output / "manifest.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n"
    )
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    print(
        json.dumps(run(args.output, epochs=args.epochs, device=args.device), indent=2)
    )


if __name__ == "__main__":
    main()
