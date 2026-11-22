"""Exploratory Gold forecasting using a recurrent Gated DeltaNet-2 mixer.

Fixed-protocol pilot; this is not a replacement for a multi-seed ablation study.
"""

from __future__ import annotations

from quant.models.benchmark_metadata import native_benchmark_metadata

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from quant.models.delta_pipeline import compare_models
from quant.models.neural.gated_deltanet2 import GatedDeltaNet2
from quant.evaluation.metrics import forecasting_metrics
from quant.models.unified_research_pipeline import _canonical_inputs


def sequence_rows(
    available: np.ndarray,
    start: int,
    end: int,
    length: int,
    horizon: int,
    *,
    purge_end: bool,
):
    """Select complete consecutive windows contained in the given partition."""
    available = np.asarray(available, dtype=bool)
    stop = end - horizon if purge_end else end
    return np.array(
        [
            i
            for i in range(start + length - 1, stop)
            if available[i - length + 1 : i + 1].all()
        ],
        dtype=int,
    )


def run(dataset: Path, output: Path, epochs: int = 5, device: str = "cpu"):
    x, timeline, contract, rows, closes, _ = _canonical_inputs(dataset)
    split_path = dataset / contract["development_split"]["path"]
    split = json.loads(split_path.read_text())["final_development_split"]
    # Split indices refer to feature rows, whereas all calculations use canonical positions.
    boundary = int(rows[split["evaluation_row_indices"][0]])
    validation_start = int(rows[int(split["evaluation_row_indices"][0] * 0.8)])
    available = np.zeros(len(x), dtype=bool)
    available[rows] = True
    # Fixed train-only medians; original feature missingness is not disguised as a complete-case policy.
    raw = x.to_numpy(float)
    fit_features = raw[rows[rows < validation_start]]
    medians = np.array(
        [np.nanmedian(col) if np.isfinite(col).any() else 0.0 for col in fit_features.T]
    )
    filled = np.where(np.isfinite(raw), raw, medians)
    mean = filled[rows[rows < validation_start]].mean(axis=0)
    scale = filled[rows[rows < validation_start]].std(axis=0)
    scale[scale == 0] = 1
    z = (filled - mean) / scale
    torch.set_num_threads(1)
    all_predictions, all_metrics, losses = [], {}, []
    for horizon in (1, 5, 20):
        target = np.zeros(len(x))
        target[:-horizon] = np.log(closes[horizon:] / closes[:-horizon])
        # Windows may not cross partition boundaries, and fit labels must mature
        # strictly before validation. Evaluation target must exist on timeline.
        train = sequence_rows(
            available, 0, validation_start, 8, horizon, purge_end=True
        )
        valid = sequence_rows(
            available, validation_start, boundary, 8, horizon, purge_end=True
        )
        test = sequence_rows(
            available, boundary, len(x) - horizon, 8, horizon, purge_end=False
        )
        if min(len(train), len(valid), len(test)) < 2:
            raise ValueError(f"insufficient sequence windows for horizon {horizon}")
        windows = np.stack(
            [z[i - 7 : i + 1] for i in np.r_[train, valid, test]]
        ).astype("float32")
        target_scale = float(np.std(target[train])) or 1.0
        tensor_x = torch.from_numpy(windows).to(device)
        tensor_y = torch.from_numpy(
            (target[np.r_[train, valid, test]] / target_scale).astype("float32")
        ).to(device)
        torch.manual_seed(1729)
        model = GatedDeltaNet2(x.shape[1], 16, 8, 8).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        best_loss, best_state = float("inf"), None
        generator = torch.Generator().manual_seed(1729)
        for epoch in range(epochs):
            model.train()
            permutation = torch.randperm(len(train), generator=generator)
            batch_losses = []
            for batch in permutation.split(64):
                optimizer.zero_grad()
                prediction, _ = model(tensor_x[batch.to(device)])
                loss = nn.functional.mse_loss(
                    prediction[:, -1], tensor_y[batch.to(device)]
                )
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                batch_losses.append(float(loss.detach()))
            model.eval()
            with torch.no_grad():
                prediction, _ = model(tensor_x[len(train) : len(train) + len(valid)])
                val_loss = float(
                    nn.functional.mse_loss(
                        prediction[:, -1],
                        tensor_y[len(train) : len(train) + len(valid)],
                    )
                )
            losses.append(
                {
                    "horizon": horizon,
                    "epoch": epoch + 1,
                    "train_loss": float(np.mean(batch_losses)),
                    "validation_loss": val_loss,
                }
            )
            if val_loss < best_loss:
                best_loss = val_loss
                best_state = {
                    k: v.detach().clone() for k, v in model.state_dict().items()
                }
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            prediction, _ = model(tensor_x[len(train) + len(valid) :])
        neural = prediction[:, -1].cpu().numpy() * target_scale
        # Compare on exactly the sequence-eligible timestamps, using the same fit partition.
        baseline = compare_models(
            pd.DataFrame(filled),
            target,
            np.arange(len(x)),
            train,
            test,
            horizon=horizon,
        )
        baseline["neural_deltanet2"] = neural
        baseline["horizon"] = horizon
        baseline["observation_date"] = timeline.iloc[test].observation_date.to_numpy()
        names = [
            "zero_return",
            "ridge",
            "online_rls",
            "linear_delta",
            "kernel_delta",
            "neural_deltanet2",
        ]
        all_metrics[str(horizon)] = {
            "train_windows": len(train),
            "validation_windows": len(valid),
            "evaluation_windows": len(test),
            "models": {
                name: forecasting_metrics(
                    baseline.actual.to_numpy(), baseline[name].to_numpy()
                )
                for name in names
            },
        }
        all_predictions.append(baseline)
    output.mkdir(parents=True, exist_ok=False)
    pd.concat(all_predictions).to_csv(
        output / "predictions.csv", index=False, float_format="%.17g"
    )
    pd.DataFrame(losses).to_csv(output / "training_loss.csv", index=False)
    summary = {
        **native_benchmark_metadata(),
        "status": "EXPLORATORY_ONLY_UNVERIFIED_TIMING",
        "dataset": str(dataset),
        "contract_sha256": hashlib.sha256(
            (dataset / "contract.json").read_bytes()
        ).hexdigest(),
        "split_sha256": hashlib.sha256(split_path.read_bytes()).hexdigest(),
        "seed": 1729,
        "sequence_length": 8,
        "epochs": epochs,
        "device": device,
        "preprocessing": "fit-partition median imputation and standardization; each sequence stays within its own partition",
        "warning": "single-seed pilot; no hyperparameter ablation, independent audit, or confirmatory inference",
        "results": all_metrics,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    if args.epochs < 1:
        p.error("--epochs must be positive")
    print(
        json.dumps(run(args.dataset, args.output, args.epochs, args.device), indent=2)
    )


if __name__ == "__main__":
    main()
