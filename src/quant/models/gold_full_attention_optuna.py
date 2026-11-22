"""Optuna comparison of causal full-attention + DeltaNet-family hybrids."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import torch
from torch import nn
from threadpoolctl import threadpool_limits

from quant.models.neural.full_attention_delta import FullAttentionDeltaHybrid
from quant.models.gold_benchmark_data import (
    assert_contract_unchanged,
    load_benchmark,
    sha256_file,
    validate_predictions,
)
from quant.models.gold_optuna_early import SEED, runtime_versions
from quant.evaluation.metrics import forecasting_metrics

MODELS = (
    "attention_deltanet2",
    "attention_delta_rule",
    "attention_gdn",
    "attention_kda",
)
SOURCE_FILES = (
    Path("src/quant/models/gold_full_attention_optuna.py"),
    Path("src/quant/models/full_attention_delta.py"),
    Path("src/quant/models/gold_optuna_early.py"),
    Path("src/quant/models/gold_benchmark_data.py"),
    Path("src/quant/models/gated_deltanet2.py"),
    Path("src/quant/models/delta_variants.py"),
    Path("src/quant/models/metrics.py"),
)


def model_variant(name: str) -> str:
    return name.removeprefix("attention_")


def build_model(name: str, params: dict, input_dim: int, sequence_length: int):
    return FullAttentionDeltaHybrid(
        input_dim=input_dim,
        variant=model_variant(name),
        hidden_dim=params["hidden_dim"],
        heads=params["heads"],
        max_sequence_length=sequence_length,
        key_dim=params["hidden_dim"] // 2,
        value_dim=params["hidden_dim"] // 2,
    )


def fit(name, params, train, validation, *, patience, epochs, trial=None, device="cpu"):
    _, train_x, train_y = train
    _, valid_x, valid_y = validation
    torch.manual_seed(SEED)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(SEED)
    model = build_model(name, params, train_x.shape[-1], train_x.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=params["learning_rate"])
    scale = float(np.std(train_y)) or 1.0

    def tensor(value):
        return torch.as_tensor(value, dtype=torch.float32, device=device)

    x, y = tensor(train_x), tensor(train_y / scale)
    vx, vy = tensor(valid_x), tensor(valid_y / scale)
    generator = torch.Generator().manual_seed(SEED)
    best_score, best_epoch, stale, best_state = float("inf"), 0, 0, None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        for indices in torch.randperm(len(x), generator=generator).split(64):
            indices = indices.to(device)
            optimizer.zero_grad(set_to_none=True)
            result = model(x[indices])
            prediction = result[0] if isinstance(result, tuple) else result
            loss = nn.functional.mse_loss(prediction[:, -1], y[indices])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            result = model(vx)
            prediction = result[0] if isinstance(result, tuple) else result
            score = (
                float(torch.sqrt(nn.functional.mse_loss(prediction[:, -1], vy))) * scale
            )
        history.append(score)
        if score < best_score:
            best_score, best_epoch, stale = score, epoch, 0
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        else:
            stale += 1
        if trial is not None:
            trial.report(score, epoch - 1)
            trial.set_user_attr("epochs_completed", epoch)
            trial.set_user_attr("validation_rmse_history", history)
            if trial.should_prune():
                raise optuna.TrialPruned(f"validation pruning at epoch {epoch}")
        if stale >= patience:
            break
    if best_state is None:
        raise ValueError("training did not produce a finite validation checkpoint")
    model.load_state_dict(best_state)
    return model, scale, best_epoch, history


def search(
    output: Path, *, trials=30, epochs=50, patience=5, device="cpu", resume=False
):
    benchmark = load_benchmark()
    assert_contract_unchanged(benchmark.contract)
    settings = {
        "protocol": "gold-full-causal-attention-delta-v1",
        "benchmark_sha256": benchmark.contract_sha256,
        "models": list(MODELS),
        "horizons": [1, 5, 20],
        "trials": trials,
        "epochs": epochs,
        "patience": patience,
        "seed": SEED,
        "device": device,
        "feature_count": len(benchmark.feature_names),
        "lookback": 8,
        "source_sha256": {str(path): sha256_file(path) for path in SOURCE_FILES},
        "runtime": runtime_versions(),
    }
    if output.exists():
        if not resume:
            raise ValueError(
                "output exists; pass --resume to continue the matching search"
            )
        if (output / "manifest.json").exists():
            raise ValueError(
                "evaluated output is frozen; choose a new output directory"
            )
        if json.loads((output / "settings.json").read_text()) != settings:
            raise ValueError("resume settings do not match the saved search")
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    storage = optuna.storages.RDBStorage(
        url=f"sqlite:///{(output / 'optuna.sqlite3').resolve()}",
        heartbeat_interval=5,
        grace_period=30,
    )
    sampler_seed = SEED
    torch.set_num_threads(1)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with threadpool_limits(limits=1):
        for horizon in settings["horizons"]:
            train, valid = (
                benchmark.batch(horizon, "train"),
                benchmark.batch(horizon, "validation"),
            )
            for name in MODELS:
                study = optuna.create_study(
                    study_name=f"{name}_h{horizon}",
                    storage=storage,
                    load_if_exists=True,
                    direction="minimize",
                    sampler=optuna.samplers.TPESampler(seed=sampler_seed),
                    pruner=optuna.pruners.MedianPruner(
                        n_startup_trials=5, n_warmup_steps=5, n_min_trials=2
                    ),
                )
                optuna.storages.fail_stale_trials(study)
                if any(
                    t.state == optuna.trial.TrialState.RUNNING for t in study.trials
                ):
                    raise ValueError(f"{study.study_name} has a live or stale trial")
                study.sampler = optuna.samplers.TPESampler(
                    seed=SEED + len(study.trials)
                )
                remaining = max(0, trials - len(study.trials))

                def objective(trial):
                    params = {
                        "hidden_dim": trial.suggest_categorical("hidden_dim", [16, 32]),
                        "heads": trial.suggest_categorical("heads", [2, 4]),
                        "learning_rate": trial.suggest_float(
                            "learning_rate", 0.0002, 0.001, log=True
                        ),
                    }
                    model, _, epoch, history = fit(
                        name,
                        params,
                        train,
                        valid,
                        patience=patience,
                        epochs=epochs,
                        trial=trial,
                        device=device,
                    )
                    trial.set_user_attr("selected_epoch", epoch)
                    trial.set_user_attr(
                        "stop_reason",
                        "patience" if len(history) < epochs else "epoch_limit",
                    )
                    return min(history)

                if remaining:
                    study.optimize(
                        objective, n_trials=remaining, catch=(ValueError, RuntimeError)
                    )
                print(f"{name} h={horizon}: {len(study.trials)} attempts", flush=True)
    return settings


def evaluate(output: Path):
    settings = json.loads((output / "settings.json").read_text())
    benchmark = load_benchmark()
    if settings["benchmark_sha256"] != benchmark.contract_sha256:
        raise ValueError("benchmark changed since search")
    if settings["source_sha256"] != {
        str(path): sha256_file(path) for path in SOURCE_FILES
    }:
        raise ValueError("source changed since search")
    if settings["runtime"] != runtime_versions():
        raise ValueError("runtime changed since search")
    if (output / "manifest.json").exists():
        raise ValueError("evaluation already exists; choose a new output directory")
    storage = f"sqlite:///{(output / 'optuna.sqlite3').resolve()}"
    studies = {}
    for horizon in settings["horizons"]:
        for name in MODELS:
            study = optuna.load_study(study_name=f"{name}_h{horizon}", storage=storage)
            if len(study.trials) < settings["trials"]:
                raise ValueError(
                    f"{study.study_name} has fewer than the requested trials"
                )
            if any(
                t.state
                in (optuna.trial.TrialState.RUNNING, optuna.trial.TrialState.WAITING)
                for t in study.trials
            ):
                raise ValueError(f"{study.study_name} contains unfinished trials")
            if not any(
                t.state == optuna.trial.TrialState.COMPLETE for t in study.trials
            ):
                raise ValueError(f"{study.study_name} has no successful trials")
            studies[horizon, name] = study

    predictions, records = [], []
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        # Recreate all selected candidates and check validation results before reading evaluation rows.
        fitted = {}
        for horizon in settings["horizons"]:
            train, valid = (
                benchmark.batch(horizon, "train"),
                benchmark.batch(horizon, "validation"),
            )
            for name in MODELS:
                best = studies[horizon, name].best_trial
                model, scale, epoch, history = fit(
                    name,
                    best.params,
                    train,
                    valid,
                    patience=settings["patience"],
                    epochs=settings["epochs"],
                    device=settings["device"],
                )
                if epoch != best.user_attrs.get("selected_epoch") or not np.isclose(
                    min(history), best.value, rtol=1e-6, atol=1e-10
                ):
                    raise ValueError(
                        f"{name} h={horizon}: selected validation checkpoint did not reproduce"
                    )
                fitted[horizon, name] = (model, scale, best, epoch)
        for horizon in settings["horizons"]:
            ids, x, y = benchmark.batch(horizon, "evaluation")
            for name in MODELS:
                model, scale, best, epoch = fitted[horizon, name]
                model.eval()
                with torch.inference_mode():
                    result = model(
                        torch.as_tensor(
                            x, dtype=torch.float32, device=settings["device"]
                        )
                    )
                    forecast = (result[0] if isinstance(result, tuple) else result)[
                        :, -1
                    ].cpu().numpy() * scale
                frame = pd.DataFrame(
                    {"sample_id": ids, "actual": y, "prediction": forecast}
                )
                validate_predictions(ids, y, frame)
                frame.insert(0, "horizon", horizon)
                frame.insert(0, "model", name)
                frame["observation_date"] = benchmark.dates[ids]
                predictions.append(frame)
                metrics = forecasting_metrics(y, forecast)
                records.append(
                    {
                        "model": name,
                        "model_version": settings["protocol"],
                        "benchmark_version": benchmark.contract["protocol_version"],
                        "feature_count": settings["feature_count"],
                        "lookback": settings["lookback"],
                        "horizon": horizon,
                        "evaluation_count": len(ids),
                        "rmse": metrics["return_rmse"],
                        "mae": metrics["return_mae"],
                        "mse": metrics["return_rmse"] ** 2,
                        "validation_rmse": best.value,
                        "selected_trial": best.number,
                        "selected_epoch": epoch,
                        "configuration": json.dumps(best.params, sort_keys=True),
                        "parameter_count": sum(p.numel() for p in model.parameters()),
                        "update_policy": "offline_fixed",
                    }
                )
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "target_scale": scale,
                        "configuration": best.params,
                        "selected_epoch": epoch,
                    },
                    output / f"{name}_h{horizon}.pt",
                )
    assert_contract_unchanged(benchmark.contract)
    pd.concat(predictions, ignore_index=True).to_csv(
        output / "predictions.csv", index=False, float_format="%.17g"
    )
    pd.DataFrame(records).to_csv(
        output / "results.csv", index=False, float_format="%.17g"
    )
    trials = []
    for (horizon, name), study in studies.items():
        for trial in study.trials:
            trials.append(
                {
                    "model": name,
                    "horizon": horizon,
                    "trial": trial.number,
                    "state": trial.state.name,
                    "validation_rmse": trial.value,
                    "parameters": json.dumps(trial.params, sort_keys=True),
                    "user_attrs": json.dumps(trial.user_attrs, sort_keys=True),
                }
            )
    pd.DataFrame(trials).to_csv(output / "trials.csv", index=False)
    manifest = {
        "status": "EXPLORATORY_UNVERIFIED_TIMING",
        "settings": settings,
        "artifacts": {
            p.relative_to(output).as_posix(): sha256_file(p)
            for p in sorted(output.rglob("*"))
            if p.is_file()
            and p.name not in ("manifest.json", "optuna.sqlite3")
            and not p.name.startswith("optuna.sqlite3-")
        },
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    if args.evaluate:
        print(json.dumps(evaluate(args.output), indent=2))
    else:
        search(
            args.output,
            trials=args.trials,
            epochs=args.epochs,
            patience=args.patience,
            device=args.device,
            resume=args.resume,
        )


if __name__ == "__main__":
    main()
