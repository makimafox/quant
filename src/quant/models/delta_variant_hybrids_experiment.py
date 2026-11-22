"""Optuna-tuned kernel and linear hybrids of three neural delta variants."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from threadpoolctl import threadpool_limits
import torch
from torch import nn

from quant.models.neural.delta_variant_hybrids import DeltaVariantHybrid
from quant.models.gold_benchmark_data import (
    assert_contract_unchanged,
    load_benchmark,
    sha256_file,
    validate_predictions,
)
from quant.evaluation.metrics import forecasting_metrics

SEED = 1729
MODELS = tuple(
    f"{hybrid}_{variant}"
    for hybrid in ("kernel", "linear")
    for variant in ("delta_rule", "gdn", "kda")
)


def fit_candidate(variant, hybrid, config, tx, ty, vx, vy, epochs, device):
    torch.manual_seed(SEED)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(SEED)
    model = DeltaVariantHybrid(variant, hybrid, **config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0003)
    scale = float(np.std(ty)) or 1.0

    def tensor(x):
        return torch.tensor(x, dtype=torch.float32, device=device)

    train_x, train_y, val_x, val_y = (
        tensor(tx),
        tensor(ty / scale),
        tensor(vx),
        tensor(vy / scale),
    )
    generator = torch.Generator().manual_seed(SEED)
    best, epoch_best, state, losses = float("inf"), 0, None, []
    for epoch in range(epochs):
        model.train()
        for ix in torch.randperm(len(train_x), generator=generator).split(64):
            ix = ix.to(device)
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(train_x[ix]), train_y[ix])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            value = float(nn.functional.mse_loss(model(val_x), val_y))
        if not np.isfinite(value):
            raise ValueError("non-finite validation loss")
        losses.append(value)
        if value < best:
            best, epoch_best = value, epoch + 1
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return model, scale, epoch_best, losses


def run(output: Path, trials=5, epochs=5, device="cpu"):
    if output.exists() or min(trials, epochs) < 1:
        raise ValueError("output must be new; trials and epochs must be positive")
    b = load_benchmark()
    torch.set_num_threads(1)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    selected, trial_rows = {}, []
    with threadpool_limits(limits=1):
        # Finish all model selections before accessing evaluation samples.
        for h in (1, 5, 20):
            _, tx, ty = b.batch(h, "train")
            _, vx, vy = b.batch(h, "validation")
            for name in MODELS:
                hybrid, variant = name.split("_", 1)
                study = optuna.create_study(
                    direction="minimize",
                    sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=1),
                )
                fitted = {}

                def objective(trial):
                    config = {
                        "hidden_dim": trial.suggest_categorical("hidden_dim", [16, 32])
                    }
                    if hybrid == "kernel":
                        config["rff_features"] = trial.suggest_categorical(
                            "rff_features", [64, 128]
                        )
                        config["bandwidth"] = trial.suggest_float(
                            "bandwidth", 0.5, 4.0, log=True
                        )
                    model, scale, epoch, losses = fit_candidate(
                        variant, hybrid, config, tx, ty, vx, vy, epochs, device
                    )
                    trial.set_user_attr("selected_epoch", epoch)
                    trial.set_user_attr("losses", losses)
                    fitted[trial.number] = (model, scale, epoch, config)
                    return float(np.sqrt(min(losses)) * scale)

                study.optimize(objective, n_trials=trials)
                selected[(h, name)] = fitted[study.best_trial.number]
                for trial in study.trials:
                    trial_rows.append(
                        {
                            "horizon": h,
                            "model": name,
                            "trial": trial.number,
                            "validation_rmse": trial.value,
                            "parameters": json.dumps(trial.params, sort_keys=True),
                            "selected_epoch": trial.user_attrs["selected_epoch"],
                            "validation_loss_scaled": json.dumps(
                                trial.user_attrs["losses"]
                            ),
                        }
                    )
        predictions, results = [], []
        for h in (1, 5, 20):
            ti, _, _ = b.batch(h, "train")
            vi, _, _ = b.batch(h, "validation")
            ids, x, y = b.batch(h, "evaluation")
            for name in MODELS:
                model, scale, epoch, config = selected[(h, name)]
                model.eval()
                with torch.inference_mode():
                    forecast = (
                        model(torch.tensor(x, dtype=torch.float32, device=device))
                        .cpu()
                        .numpy()
                        * scale
                    )
                frame = pd.DataFrame(
                    {"sample_id": ids, "actual": y, "prediction": forecast}
                )
                validate_predictions(ids, y, frame)
                frame.insert(0, "horizon", h)
                frame.insert(0, "model", name)
                frame["observation_date"] = b.dates[ids]
                predictions.append(frame)
                metric = forecasting_metrics(y, forecast)
                results.append(
                    {
                        "model": name,
                        "model_version": "delta-hybrid-v1",
                        "benchmark_version": b.contract["protocol_version"],
                        "registry_sha256": b.contract["feature_registry"]["sha256"],
                        "feature_count": 117,
                        "lookback": 8,
                        "horizon": h,
                        "train_count": len(ti),
                        "validation_count": len(vi),
                        "evaluation_count": len(ids),
                        "rmse": metric["return_rmse"],
                        "mae": metric["return_mae"],
                        "parameter_count": sum(p.numel() for p in model.parameters()),
                        "seed": SEED,
                        "update_policy": "offline_fixed",
                        "training_configuration": json.dumps(
                            {
                                **config,
                                "learning_rate": 0.0003,
                                "selected_epoch": epoch,
                            },
                            sort_keys=True,
                        ),
                    }
                )
    assert_contract_unchanged(b.contract)
    output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(trial_rows).to_csv(
        output / "trials.csv", index=False, float_format="%.17g"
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
    for (h, name), (model, scale, epoch, config) in selected.items():
        torch.save(
            {
                "state_dict": model.state_dict(),
                "target_scale": scale,
                "configuration": config,
                "selected_epoch": epoch,
            },
            output / f"{name}_h{h}.pt",
        )
    manifest = {
        "status": "EXPLORATORY_UNVERIFIED_TIMING",
        "mode": "CONTROLLED_ARCHITECTURE",
        "contract_sha256": b.contract_sha256,
        "registry_sha256": b.contract["feature_registry"]["sha256"],
        "selection": "Optuna minimum validation RMSE; evaluation data excluded from tuning",
        "trials_per_study": trials,
        "max_epochs": epochs,
        "seed": SEED,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "torch": torch.__version__,
            "optuna": optuna.__version__,
            "device": device,
        },
        "source_sha256": {
            str(p): sha256_file(p)
            for p in (
                Path(__file__),
                Path("src/quant/models/delta_variant_hybrids.py"),
                Path("src/quant/models/delta_variants.py"),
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
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    print(json.dumps(run(a.output, a.trials, a.epochs, a.device), indent=2))


if __name__ == "__main__":
    main()
