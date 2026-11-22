"""Validation-selected kernel-feature DeltaNet-2 on the frozen Gold benchmark."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from quant.models.gold_benchmark_data import (
    assert_contract_unchanged,
    load_benchmark,
    sha256_file,
    validate_predictions,
)
from quant.models.neural.kernel_deltanet2 import KernelDeltaNet2
from quant.evaluation.metrics import forecasting_metrics

SEED = 1729
CANDIDATES = tuple(
    {"rff_features": n, "bandwidth": b} for n in (64, 128) for b in (1.0, 4.0)
)


def fit_candidate(x, y, validation_x, validation_y, config, epochs, device):
    torch.manual_seed(SEED)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(SEED)
    model = KernelDeltaNet2(**config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0003)
    scale = float(np.std(y)) or 1.0
    train_x = torch.tensor(x, dtype=torch.float32, device=device)
    train_y = torch.tensor(y / scale, dtype=torch.float32, device=device)
    val_x = torch.tensor(validation_x, dtype=torch.float32, device=device)
    val_y = torch.tensor(validation_y / scale, dtype=torch.float32, device=device)
    generator = torch.Generator().manual_seed(SEED)
    best, best_epoch, state, losses = float("inf"), 0, None, []
    for epoch in range(epochs):
        model.train()
        for indices in torch.randperm(len(train_x), generator=generator).split(64):
            indices = indices.to(device)
            optimizer.zero_grad()
            prediction, _ = model(train_x[indices])
            loss = nn.functional.mse_loss(prediction[:, -1], train_y[indices])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            prediction, _ = model(val_x)
            val_loss = float(nn.functional.mse_loss(prediction[:, -1], val_y))
        if not np.isfinite(val_loss):
            raise ValueError("non-finite validation loss")
        losses.append(val_loss)
        if val_loss < best:
            best, best_epoch = val_loss, epoch + 1
            state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
    model.load_state_dict(state)
    return model, scale, best_epoch, losses


def run(output: Path, epochs: int = 8, device: str = "cpu"):
    if epochs < 1 or output.exists():
        raise ValueError("epochs must be positive and output directory must be new")
    b = load_benchmark()
    torch.set_num_threads(1)
    search, chosen = [], {}
    # Choose every model using validation labels before accessing evaluation labels.
    for horizon in (1, 5, 20):
        _, tx, ty = b.batch(horizon, "train")
        _, vx, vy = b.batch(horizon, "validation")
        candidates = []
        for number, config in enumerate(CANDIDATES):
            model, scale, epoch, losses = fit_candidate(
                tx, ty, vx, vy, config, epochs, device
            )
            score = float(np.sqrt(min(losses)) * scale)
            search.append(
                {
                    "horizon": horizon,
                    "candidate": number,
                    "config": json.dumps(config, sort_keys=True),
                    "selected_epoch": epoch,
                    "validation_rmse": score,
                    "validation_loss_scaled": json.dumps(losses),
                }
            )
            candidates.append((score, number, model, scale, epoch, config))
        chosen[horizon] = min(candidates, key=lambda item: (item[0], item[1]))
    predictions, results = [], []
    for horizon in (1, 5, 20):
        train_ids, _, _ = b.batch(horizon, "train")
        val_ids, _, _ = b.batch(horizon, "validation")
        ids, windows, actual = b.batch(horizon, "evaluation")
        _, _, model, scale, epoch, config = chosen[horizon]
        model.eval()
        with torch.inference_mode():
            predicted, _ = model(
                torch.tensor(windows, dtype=torch.float32, device=device)
            )
        predicted = predicted[:, -1].cpu().numpy() * scale
        frame = pd.DataFrame(
            {"sample_id": ids, "actual": actual, "prediction": predicted}
        )
        validate_predictions(ids, actual, frame)
        frame.insert(0, "horizon", horizon)
        frame.insert(0, "model", "kernel_deltanet2")
        frame["observation_date"] = b.dates[ids]
        predictions.append(frame)
        metrics = forecasting_metrics(actual, predicted)
        results.append(
            {
                "model": "kernel_deltanet2",
                "model_version": "kernel-deltanet2-v1",
                "benchmark_version": b.contract["protocol_version"],
                "registry_sha256": b.contract["feature_registry"]["sha256"],
                "feature_count": 117,
                "lookback": 8,
                "horizon": horizon,
                "train_count": len(train_ids),
                "validation_count": len(val_ids),
                "evaluation_count": len(ids),
                "rmse": metrics["return_rmse"],
                "mae": metrics["return_mae"],
                "parameter_count": sum(p.numel() for p in model.parameters()),
                "seed": SEED,
                "update_policy": "offline_fixed",
                "training_configuration": json.dumps(
                    {**config, "selected_epoch": epoch, "learning_rate": 0.0003},
                    sort_keys=True,
                ),
            }
        )
    assert_contract_unchanged(b.contract)
    output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(search).to_csv(
        output / "validation_search.csv", index=False, float_format="%.17g"
    )
    pd.concat(predictions, ignore_index=True).to_csv(
        output / "predictions.csv", index=False, float_format="%.17g"
    )
    for result in results:
        result["prediction_artifact_sha256"] = sha256_file(output / "predictions.csv")
    pd.DataFrame(results).to_csv(
        output / "results.csv", index=False, float_format="%.17g"
    )
    for h, (_, _, model, scale, epoch, config) in chosen.items():
        torch.save(
            {
                "state_dict": model.state_dict(),
                "config": config,
                "target_scale": scale,
                "selected_epoch": epoch,
            },
            output / f"kernel_deltanet2_h{h}.pt",
        )
    manifest = {
        "status": "EXPLORATORY_UNVERIFIED_TIMING",
        "mode": "CONTROLLED_ARCHITECTURE",
        "contract_sha256": b.contract_sha256,
        "registry_sha256": b.contract["feature_registry"]["sha256"],
        "selection": "minimum validation RMSE per horizon, before evaluation labels",
        "epochs": epochs,
        "seed": SEED,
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
                Path("src/quant/models/kernel_deltanet2.py"),
                Path("src/quant/models/gated_deltanet2.py"),
                Path("src/quant/models/gold_benchmark_data.py"),
                Path("src/quant/models/unified_research_pipeline.py"),
                Path("src/quant/eda/datasets/contract.py"),
            )
        },
        "artifacts": {
            p.name: sha256_file(p) for p in sorted(output.iterdir()) if p.is_file()
        },
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(json.dumps(run(args.output, args.epochs, args.device), indent=2))


if __name__ == "__main__":
    main()
