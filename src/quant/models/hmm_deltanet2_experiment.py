"""Validation-selected HMM + Gated DeltaNet-2 on the frozen Gold benchmark."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import hmmlearn
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch
from torch import nn

from quant.models.gold_benchmark_data import (
    assert_contract_unchanged,
    load_benchmark,
    sha256_file,
    validate_predictions,
)
from quant.models.state_space.gold_hmm import HMMReturnForecaster
from quant.models.state_space.hmm_deltanet2 import HMMDeltaNet2, filtered_regime_paths
from quant.evaluation.metrics import forecasting_metrics

SEED = 1729
GRID = tuple(
    {"hidden_dim": hidden, "key_dim": memory, "value_dim": memory, "learning_rate": lr}
    for hidden, memory in ((16, 8), (32, 16))
    for lr in (0.001, 0.0003)
)


def fit_candidate(tx, tp, ty, vx, vp, vy, config, epochs, device):
    torch.manual_seed(SEED)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(SEED)
    model = HMMDeltaNet2(
        hidden_dim=config["hidden_dim"],
        key_dim=config["key_dim"],
        value_dim=config["value_dim"],
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    scale = float(np.std(ty)) or 1.0

    def tensor(a):
        return torch.tensor(a, dtype=torch.float32, device=device)

    tx, tp, ty, vx, vp, vy = (
        tensor(tx),
        tensor(tp),
        tensor(ty / scale),
        tensor(vx),
        tensor(vp),
        tensor(vy / scale),
    )
    rng = torch.Generator().manual_seed(SEED)
    best, best_epoch, best_state, history = float("inf"), 0, None, []
    for epoch in range(epochs):
        model.train()
        for ix in torch.randperm(len(tx), generator=rng).split(64):
            ix = ix.to(device)
            optimizer.zero_grad()
            out, _ = model(tx[ix], tp[ix])
            loss = nn.functional.mse_loss(out[:, -1], ty[ix])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            out, _ = model(vx, vp)
            loss = float(nn.functional.mse_loss(out[:, -1], vy))
        if not np.isfinite(loss):
            raise ValueError("non-finite validation loss")
        history.append(loss)
        if loss < best:
            best, best_epoch = loss, epoch + 1
            best_state = {
                name: val.detach().cpu().clone()
                for name, val in model.state_dict().items()
            }
    model.load_state_dict(best_state)
    return model, scale, best_epoch, history


def run(output: Path, epochs: int = 8, device: str = "cpu"):
    if output.exists() or epochs < 1:
        raise ValueError("output must be new and epochs must be positive")
    b = load_benchmark()
    torch.set_num_threads(1)
    selected, search = {}, []
    with threadpool_limits(limits=1):
        # No evaluation labels or features are used during model selection.
        for h in (1, 5, 20):
            _, tx, ty = b.batch(h, "train")
            _, vx, vy = b.batch(h, "validation")
            hmm = HMMReturnForecaster(n_states=2).fit(tx, ty)
            history = list(map(float, hmm.hmm.monitor_.history))
            if len(history) < 2 or not 0 <= history[-1] - history[-2] < hmm.hmm.tol:
                raise ValueError(f"training HMM did not converge for horizon {h}")
            tp, vp = filtered_regime_paths(hmm, tx), filtered_regime_paths(hmm, vx)
            candidates = []
            for number, config in enumerate(GRID):
                model, scale, epoch, losses = fit_candidate(
                    tx, tp, ty, vx, vp, vy, config, epochs, device
                )
                score = float(np.sqrt(min(losses)) * scale)
                search.append(
                    {
                        "horizon": h,
                        "candidate": number,
                        "config": json.dumps(config, sort_keys=True),
                        "selected_epoch": epoch,
                        "validation_rmse": score,
                        "validation_loss_scaled": json.dumps(losses),
                        "hmm_iterations": hmm.hmm.monitor_.iter,
                        "hmm_likelihood_trace": json.dumps(history),
                    }
                )
                candidates.append((score, number, model, scale, epoch, config))
            selected[h] = (hmm, min(candidates, key=lambda item: (item[0], item[1])))
        predictions, results, hmm_states = [], [], {}
        for h in (1, 5, 20):
            ti, _, _ = b.batch(h, "train")
            vi, _, _ = b.batch(h, "validation")
            ids, x, actual = b.batch(h, "evaluation")
            hmm, (_, _, model, scale, epoch, config) = selected[h]
            probs = filtered_regime_paths(hmm, x)
            model.eval()
            with torch.inference_mode():
                out, _ = model(
                    torch.tensor(x, dtype=torch.float32, device=device),
                    torch.tensor(probs, dtype=torch.float32, device=device),
                )
            prediction = out[:, -1].cpu().numpy() * scale
            frame = pd.DataFrame(
                {"sample_id": ids, "actual": actual, "prediction": prediction}
            )
            validate_predictions(ids, actual, frame)
            frame.insert(0, "horizon", h)
            frame.insert(0, "model", "hmm_deltanet2")
            frame["observation_date"] = b.dates[ids]
            predictions.append(frame)
            metrics = forecasting_metrics(actual, prediction)
            results.append(
                {
                    "model": "hmm_deltanet2",
                    "model_version": "hmm-deltanet2-v1",
                    "benchmark_version": b.contract["protocol_version"],
                    "registry_sha256": b.contract["feature_registry"]["sha256"],
                    "feature_count": 117,
                    "lookback": 8,
                    "horizon": h,
                    "train_count": len(ti),
                    "validation_count": len(vi),
                    "evaluation_count": len(ids),
                    "rmse": metrics["return_rmse"],
                    "mae": metrics["return_mae"],
                    "parameter_count": sum(p.numel() for p in model.parameters()) + 471,
                    "seed": SEED,
                    "update_policy": "offline_fixed",
                    "training_configuration": json.dumps(
                        {**config, "hmm_states": 2, "selected_epoch": epoch},
                        sort_keys=True,
                    ),
                }
            )
            hmm_states[h] = {
                "startprob": hmm.hmm.startprob_,
                "transmat": hmm.hmm.transmat_,
                "means": hmm.hmm.means_,
                "covars": hmm.hmm._covars_,
                "evaluation_regime_paths": probs,
            }
    assert_contract_unchanged(b.contract)
    output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(search).to_csv(
        output / "validation_search.csv", index=False, float_format="%.17g"
    )
    pd.concat(predictions, ignore_index=True).to_csv(
        output / "predictions.csv", index=False, float_format="%.17g"
    )
    for row in results:
        row["prediction_artifact_sha256"] = sha256_file(output / "predictions.csv")
    pd.DataFrame(results).to_csv(
        output / "results.csv", index=False, float_format="%.17g"
    )
    for h, (hmm, (_, _, model, scale, epoch, config)) in selected.items():
        np.savez_compressed(output / f"hmm_h{h}.npz", **hmm_states[h])
        torch.save(
            {
                "state_dict": model.state_dict(),
                "target_scale": scale,
                "config": config,
                "selected_epoch": epoch,
            },
            output / f"hmm_deltanet2_h{h}.pt",
        )
    manifest = {
        "status": "EXPLORATORY_UNVERIFIED_TIMING",
        "mode": "CONTROLLED_ARCHITECTURE",
        "contract_sha256": b.contract_sha256,
        "registry_sha256": b.contract["feature_registry"]["sha256"],
        "selection": "fixed two-state training HMM; neural configuration and epoch selected by validation RMSE",
        "seed": SEED,
        "epochs": epochs,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "torch": torch.__version__,
            "hmmlearn": hmmlearn.__version__,
            "device": device,
        },
        "source_sha256": {
            str(p): sha256_file(p)
            for p in (
                Path(__file__),
                Path("src/quant/models/hmm_deltanet2.py"),
                Path("src/quant/models/gold_hmm.py"),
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
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    print(json.dumps(run(args.output, args.epochs, args.device), indent=2))


if __name__ == "__main__":
    main()
