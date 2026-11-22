"""Tune full-attention hybrids with kernel, linear and HMM delta variants."""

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

from quant.models.neural.attention_classical_delta import AttentionClassicalDeltaHybrid
from quant.models.gold_benchmark_data import (
    assert_contract_unchanged,
    load_benchmark,
    sha256_file,
    validate_predictions,
)
from quant.models.gold_full_attention_optuna import SEED, runtime_versions
from quant.models.gold_optuna_early import hmm_for
from quant.models.state_space.hmm_deltanet2 import filtered_regime_paths
from quant.evaluation.metrics import forecasting_metrics

VARIANTS = ("deltanet2", "delta_rule", "gdn", "kda")
MODES = ("kernel", "linear", "hmm")
MODELS = tuple(f"attention_{mode}_{variant}" for mode in MODES for variant in VARIANTS)
SOURCE_FILES = tuple(
    Path(path)
    for path in (
        "src/quant/models/gold_attention_classical_optuna.py",
        "src/quant/models/attention_classical_delta.py",
        "src/quant/models/full_attention_delta.py",
        "src/quant/models/gated_deltanet2.py",
        "src/quant/models/delta_variants.py",
        "src/quant/models/gold_optuna_early.py",
        "src/quant/models/gold_full_attention_optuna.py",
        "src/quant/models/gold_benchmark_data.py",
        "src/quant/models/hmm_deltanet2.py",
        "src/quant/models/gold_hmm.py",
        "src/quant/models/metrics.py",
    )
)


def parts(name):
    _, mode, variant = name.split("_", 2)
    return mode, variant


def suggest(trial, name):
    mode, _ = parts(name)
    params = {
        "hidden_dim": trial.suggest_categorical("hidden_dim", [16, 32]),
        "heads": trial.suggest_categorical("heads", [2, 4]),
        "learning_rate": trial.suggest_float("learning_rate", 0.0002, 0.001, log=True),
    }
    if mode == "kernel":
        params["rff_features"] = trial.suggest_categorical("rff_features", [64, 128])
        params["bandwidth"] = trial.suggest_float("bandwidth", 0.5, 4.0, log=True)
    return params


def build(name, params, feature_dim, sequence_length):
    mode, variant = parts(name)
    return AttentionClassicalDeltaHybrid(
        feature_dim,
        variant,
        mode,
        hidden_dim=params["hidden_dim"],
        heads=params["heads"],
        max_sequence_length=sequence_length,
        rff_features=params.get("rff_features", 64),
        bandwidth=params.get("bandwidth", 1.0),
        n_states=2,
        seed=SEED,
    )


def fit(
    name,
    params,
    train,
    valid,
    train_regimes,
    valid_regimes,
    *,
    epochs,
    patience,
    trial=None,
    device="cpu",
):
    _, train_x, train_y = train
    _, valid_x, valid_y = valid
    torch.manual_seed(SEED)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(SEED)
    model = build(name, params, train_x.shape[-1], train_x.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=params["learning_rate"])
    scale = float(np.std(train_y)) or 1.0

    def as_tensor(v):
        return torch.tensor(np.array(v, copy=True), dtype=torch.float32, device=device)

    x, y = as_tensor(train_x), as_tensor(train_y / scale)
    vx, vy = as_tensor(valid_x), as_tensor(valid_y / scale)
    pt = as_tensor(train_regimes) if train_regimes is not None else None
    pv = as_tensor(valid_regimes) if valid_regimes is not None else None
    generator = torch.Generator().manual_seed(SEED)
    best_score, best_epoch, stale, best_state = float("inf"), 0, 0, None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        for indices in torch.randperm(len(x), generator=generator).split(64):
            indices = indices.to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction, _ = model(x[indices], pt[indices] if pt is not None else None)
            loss = nn.functional.mse_loss(prediction, y[indices])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            prediction, _ = model(vx, pv)
            score = float(torch.sqrt(nn.functional.mse_loss(prediction, vy))) * scale
        history.append(score)
        if score < best_score:
            best_score, best_epoch, stale = score, epoch, 0
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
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


def regime_inputs(mode, horizon, train, valid, cache):
    if mode != "hmm":
        return None, None
    hmm = hmm_for(horizon, train[1], train[2], cache)
    return filtered_regime_paths(hmm, train[1]), filtered_regime_paths(hmm, valid[1])


def search(
    output: Path, *, trials=30, epochs=50, patience=5, device="cpu", resume=False
):
    benchmark = load_benchmark()
    assert_contract_unchanged(benchmark.contract)
    settings = {
        "protocol": "gold-full-attention-kernel-linear-hmm-delta-v1",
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
        "hmm_states": 2,
        "source_sha256": {str(p): sha256_file(p) for p in SOURCE_FILES},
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
    torch.set_num_threads(1)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cache = {"feature_names": benchmark.feature_names}
    with threadpool_limits(limits=1):
        for horizon in settings["horizons"]:
            train, valid = (
                benchmark.batch(horizon, "train"),
                benchmark.batch(horizon, "validation"),
            )
            for name in MODELS:
                mode, _ = parts(name)
                train_regimes, valid_regimes = regime_inputs(
                    mode, horizon, train, valid, cache
                )
                study = optuna.create_study(
                    study_name=f"{name}_h{horizon}",
                    storage=storage,
                    load_if_exists=True,
                    direction="minimize",
                    sampler=optuna.samplers.TPESampler(seed=SEED),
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
                    params = suggest(trial, name)
                    model, _, epoch, history = fit(
                        name,
                        params,
                        train,
                        valid,
                        train_regimes,
                        valid_regimes,
                        epochs=epochs,
                        patience=patience,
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
    assert_contract_unchanged(benchmark.contract)
    return settings


def evaluate(output: Path):
    settings = json.loads((output / "settings.json").read_text())
    benchmark = load_benchmark()
    if settings["benchmark_sha256"] != benchmark.contract_sha256:
        raise ValueError("benchmark changed since search")
    if settings["source_sha256"] != {str(p): sha256_file(p) for p in SOURCE_FILES}:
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
            if len(study.trials) < settings["trials"] or any(
                t.state
                in (optuna.trial.TrialState.RUNNING, optuna.trial.TrialState.WAITING)
                for t in study.trials
            ):
                raise ValueError(f"{study.study_name} has unfinished or missing trials")
            if not any(
                t.state == optuna.trial.TrialState.COMPLETE for t in study.trials
            ):
                raise ValueError(f"{study.study_name} has no successful candidate")
            studies[horizon, name] = study
    cache = {"feature_names": benchmark.feature_names}
    fitted, records, predictions = {}, [], []
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        # Reproduce every selected validation checkpoint before reading evaluation samples.
        for horizon in settings["horizons"]:
            train, valid = (
                benchmark.batch(horizon, "train"),
                benchmark.batch(horizon, "validation"),
            )
            for name in MODELS:
                mode, _ = parts(name)
                pr, vr = regime_inputs(mode, horizon, train, valid, cache)
                best = studies[horizon, name].best_trial
                model, scale, epoch, history = fit(
                    name,
                    best.params,
                    train,
                    valid,
                    pr,
                    vr,
                    epochs=settings["epochs"],
                    patience=settings["patience"],
                    device=settings["device"],
                )
                if epoch != best.user_attrs.get("selected_epoch") or not np.isclose(
                    min(history), best.value, rtol=1e-6, atol=1e-10
                ):
                    raise ValueError(
                        f"{name} h={horizon}: validation result did not reproduce"
                    )
                fitted[horizon, name] = model, scale, best, epoch
        for horizon in settings["horizons"]:
            train, valid = (
                benchmark.batch(horizon, "train"),
                benchmark.batch(horizon, "validation"),
            )
            eval_ids, eval_x, eval_y = benchmark.batch(horizon, "evaluation")
            for name in MODELS:
                mode, _ = parts(name)
                regimes = None
                if mode == "hmm":
                    hmm = hmm_for(horizon, train[1], train[2], cache)
                    regimes = filtered_regime_paths(hmm, eval_x)
                model, scale, best, epoch = fitted[horizon, name]
                model.eval()
                x = torch.tensor(
                    np.array(eval_x, copy=True),
                    dtype=torch.float32,
                    device=settings["device"],
                )
                p = (
                    torch.tensor(
                        regimes, dtype=torch.float32, device=settings["device"]
                    )
                    if regimes is not None
                    else None
                )
                with torch.inference_mode():
                    pred = model(x, p)[0].cpu().numpy() * scale
                frame = pd.DataFrame(
                    {"sample_id": eval_ids, "actual": eval_y, "prediction": pred}
                )
                validate_predictions(eval_ids, eval_y, frame)
                frame.insert(0, "horizon", horizon)
                frame.insert(0, "model", name)
                frame["observation_date"] = benchmark.dates[eval_ids]
                predictions.append(frame)
                metric = forecasting_metrics(eval_y, pred)
                records.append(
                    {
                        "model": name,
                        "model_version": settings["protocol"],
                        "benchmark_version": benchmark.contract["protocol_version"],
                        "registry_sha256": benchmark.contract["feature_registry"][
                            "sha256"
                        ],
                        "feature_count": settings["feature_count"],
                        "lookback": settings["lookback"],
                        "horizon": horizon,
                        "train_count": len(train[0]),
                        "validation_count": len(valid[0]),
                        "evaluation_count": len(eval_ids),
                        "rmse": metric["return_rmse"],
                        "mae": metric["return_mae"],
                        "seed": SEED,
                        "validation_rmse": best.value,
                        "selected_trial": best.number,
                        "selected_epoch": epoch,
                        "configuration": json.dumps(best.params, sort_keys=True),
                        "parameter_count": sum(p.numel() for p in model.parameters())
                        + (471 if mode == "hmm" else 0),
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
        for horizon in settings["horizons"]:
            if (horizon, 2) in cache:
                hmm = cache[horizon, 2]
                np.savez_compressed(
                    output / f"hmm_h{horizon}.npz",
                    startprob=hmm.hmm.startprob_,
                    transmat=hmm.hmm.transmat_,
                    means=hmm.hmm.means_,
                    covars=hmm.hmm._covars_,
                )
    assert_contract_unchanged(benchmark.contract)
    pred_frame = pd.concat(predictions, ignore_index=True)
    pred_frame.to_csv(output / "predictions.csv", index=False, float_format="%.17g")
    prediction_hash = sha256_file(output / "predictions.csv")
    for record in records:
        record["prediction_artifact_sha256"] = prediction_hash
    pd.DataFrame(records).to_csv(
        output / "results.csv", index=False, float_format="%.17g"
    )
    trial_rows = []
    for (horizon, name), study in studies.items():
        for trial in study.trials:
            trial_rows.append(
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
    pd.DataFrame(trial_rows).to_csv(output / "trials.csv", index=False)
    manifest = {
        "mode": "CONTROLLED_ARCHITECTURE",
        "status": "EXPLORATORY_UNVERIFIED_TIMING",
        "contract_sha256": benchmark.contract_sha256,
        "registry_sha256": benchmark.contract["feature_registry"]["sha256"],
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
