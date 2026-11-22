"""Resumable Optuna Gold search with neural early stopping and trial pruning.

Each study uses only the frozen train/validation partitions. Evaluation is a
separate explicit step, available only after every requested study completes.
"""

from __future__ import annotations

import argparse
import json
import platform
from importlib import metadata
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from threadpoolctl import threadpool_limits
import torch
from torch import nn

from quant.models.neural.delta_variant_hybrids import DeltaVariantHybrid
from quant.models.neural.delta_variants import DeltaVariant
from quant.models.neural.gated_deltanet2 import GatedDeltaNet2
from quant.models.gold_benchmark_data import (
    assert_contract_unchanged,
    load_benchmark,
    sha256_file,
    validate_predictions,
)
from quant.models.state_space.gold_hmm import HMMReturnForecaster
from quant.models.gold_optuna import MODELS as ORIGINAL_MODELS, SEED, fit_model, suggest
from quant.models.state_space.hmm_deltanet2 import HMMDeltaNet2, filtered_regime_paths
from quant.models.state_space.hmm_delta_variants import HMMDeltaVariant
from quant.models.neural.kernel_deltanet2 import KernelDeltaNet2
from quant.models.neural.linear_deltanet2 import LinearDeltaNet2
from quant.evaluation.metrics import forecasting_metrics

VARIANTS = ("delta_rule", "gdn", "kda")
EXTRA_MODELS = (
    *VARIANTS,
    *(
        f"{kind}_{variant}"
        for kind in ("kernel", "linear", "hmm")
        for variant in VARIANTS
    ),
)
MODELS = (*ORIGINAL_MODELS, *EXTRA_MODELS)
BASELINE_MODELS = (
    "zero_return",
    "historical_mean_return",
    "ols",
    "elastic_net",
    "kernel_ridge",
    "rbf_svr",
)
AUTOGLUON_COMPONENTS = (
    "autogluon_gbm",
    "autogluon_catboost",
    "autogluon_xgboost",
    "autogluon_random_forest",
    "autogluon_extra_trees",
    "autogluon_knn",
)
MODELS = (*MODELS, *BASELINE_MODELS, *AUTOGLUON_COMPONENTS)
CLASSICAL = (
    "ridge",
    "online_rls",
    "linear_delta",
    "kernel_delta",
    "nadaraya_watson",
    "autogluon",
    *BASELINE_MODELS,
    *AUTOGLUON_COMPONENTS,
    "hmm",
    "hmm_delta",
)
HMM_NEURAL = ("hmm_deltanet2", "hmm_delta_rule", "hmm_gdn", "hmm_kda")
SOURCE_FILES = tuple(
    Path(p)
    for p in (
        "src/quant/models/gold_optuna_early.py",
        "src/quant/models/gold_optuna.py",
        "src/quant/models/gold_benchmark.py",
        "src/quant/models/gold_benchmark_data.py",
        "src/quant/models/gated_deltanet2.py",
        "src/quant/models/delta_variants.py",
        "src/quant/models/delta_variant_hybrids.py",
        "src/quant/models/kernel_deltanet2.py",
        "src/quant/models/linear_deltanet2.py",
        "src/quant/models/hmm_delta_variants.py",
        "src/quant/models/hmm_deltanet2.py",
        "src/quant/models/gold_hmm.py",
        "src/quant/models/hmm_delta.py",
        "src/quant/models/kernel_regression.py",
        "src/quant/models/tune_gold_delta.py",
        "src/quant/models/metrics.py",
        "src/quant/models/unified_research_pipeline.py",
        "src/quant/eda/datasets/contract.py",
    )
)


def runtime_versions():
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "optuna": optuna.__version__,
    }
    for package in ("pandas", "scipy", "scikit-learn", "hmmlearn", "autogluon.tabular"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "unavailable"
    return versions


def count_parameters(name, params, model):
    if name not in CLASSICAL:
        return sum(p.numel() for p in model.parameters()) + (
            471 if name in HMM_NEURAL else 0
        )
    if name in ("ridge", "online_rls", "linear_delta"):
        return 937
    if name == "kernel_delta":
        return params["features"] + 1
    if name == "hmm_delta":
        return 2345
    if name == "hmm":
        states = params["states"]
        return states - 1 + states * (states - 1) + 2 * states * 117 + states
    return None


@dataclass
class EarlyStopper:
    patience: int
    min_delta: float = 0.0
    best: float = float("inf")
    best_epoch: int = 0
    stale: int = 0

    def observe(self, value: float, epoch: int) -> bool:
        if not np.isfinite(value):
            raise ValueError("non-finite validation score")
        if value < self.best - self.min_delta:
            self.best, self.best_epoch, self.stale = value, epoch, 0
        else:
            self.stale += 1
        return self.stale >= self.patience


def suggest_neural(trial, name):
    p = {
        "hidden_dim": trial.suggest_categorical("hidden_dim", [16, 32]),
        "learning_rate": trial.suggest_float("learning_rate", 0.0002, 0.001, log=True),
    }
    if name == "kernel_deltanet2" or name in (
        "kernel_delta_rule",
        "kernel_gdn",
        "kernel_kda",
    ):
        p["rff_features"] = trial.suggest_categorical("rff_features", [64, 128])
        p["bandwidth"] = trial.suggest_float("bandwidth", 0.5, 4.0, log=True)
    return p


def make_neural(name, p, input_dim=117):
    hidden = p["hidden_dim"]
    if name == "neural_deltanet2":
        return GatedDeltaNet2(input_dim, hidden, hidden // 2, hidden // 2)
    if name == "kernel_deltanet2":
        return KernelDeltaNet2(
            input_dim=input_dim,
            hidden_dim=hidden,
            key_dim=hidden // 2,
            value_dim=hidden // 2,
            rff_features=p["rff_features"],
            bandwidth=p["bandwidth"],
        )
    if name == "linear_deltanet2":
        return LinearDeltaNet2(
            input_dim=input_dim,
            hidden_dim=hidden,
            key_dim=hidden // 2,
            value_dim=hidden // 2,
        )
    if name == "hmm_deltanet2":
        return HMMDeltaNet2(
            input_dim=input_dim,
            hidden_dim=hidden,
            key_dim=hidden // 2,
            value_dim=hidden // 2,
        )
    if name in VARIANTS:
        return DeltaVariant(input_dim, name, hidden, hidden // 2, hidden // 2)
    for prefix in ("kernel_", "linear_"):
        if name.startswith(prefix) and name[len(prefix) :] in VARIANTS:
            return DeltaVariantHybrid(
                name[len(prefix) :],
                prefix[:-1],
                input_dim=input_dim,
                hidden_dim=hidden,
                rff_features=p.get("rff_features", 64),
                bandwidth=p.get("bandwidth", 1.0),
            )
    if name.startswith("hmm_") and name[4:] in VARIANTS:
        return HMMDeltaVariant(
            name[4:],
            input_dim=input_dim,
            hidden_dim=hidden,
            key_dim=hidden // 2,
            value_dim=hidden // 2,
        )
    raise ValueError(f"unknown neural model {name}")


def hmm_for(h, tx, ty, cache):
    key = (h, 2)
    if key not in cache:
        hmm = HMMReturnForecaster(n_states=2).fit(tx, ty)
        trace = list(hmm.hmm.monitor_.history)
        if len(trace) < 2 or not 0 <= trace[-1] - trace[-2] < hmm.hmm.tol:
            raise ValueError(f"HMM did not converge for horizon {h}")
        cache[key] = hmm
    return cache[key]


def neural_fit(name, p, h, train, val, cache, *, epochs, patience, trial, device):
    """Train on fit rows; return best validation epoch, history and model."""
    _, tx, ty = train
    _, vx, vy = val
    torch.manual_seed(SEED)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(SEED)
    model = (
        make_neural(name, p)
        if tx.shape[-1] == 117
        else make_neural(name, p, input_dim=tx.shape[-1])
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=p["learning_rate"])
    scale = float(np.std(ty)) or 1.0

    def tensor(a):
        return torch.tensor(a, dtype=torch.float32, device=device)

    xt, yt, xv, yv = tensor(tx), tensor(ty / scale), tensor(vx), tensor(vy / scale)
    if name in HMM_NEURAL:
        hmm = hmm_for(h, tx, ty, cache)
        pt, pv = (
            tensor(filtered_regime_paths(hmm, tx)),
            tensor(filtered_regime_paths(hmm, vx)),
        )
    else:
        pt = pv = None
    generator = torch.Generator().manual_seed(SEED)
    stopper = EarlyStopper(patience)
    best_state, history = None, []

    def forecast(x, p):
        result = model(x, p) if p is not None else model(x)
        return result[0][:, -1] if isinstance(result, tuple) else result

    for epoch in range(1, epochs + 1):
        model.train()
        for ix in torch.randperm(len(xt), generator=generator).split(64):
            ix = ix.to(device)
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(
                forecast(xt[ix], pt[ix] if pt is not None else None), yt[ix]
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            score = (
                float(torch.sqrt(nn.functional.mse_loss(forecast(xv, pv), yv))) * scale
            )
        history.append(score)
        previous = stopper.best
        should_stop = stopper.observe(score, epoch)
        if stopper.best < previous:
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        if trial is not None:
            trial.report(score, step=epoch - 1)
            trial.set_user_attr("epochs_completed", epoch)
            trial.set_user_attr("validation_rmse_history", history)
            if trial.should_prune():
                raise optuna.TrialPruned(f"validation pruning at epoch {epoch}")
        if should_stop:
            break
    model.load_state_dict(best_state)
    return model, scale, stopper.best_epoch, history


def run_search(
    output: Path,
    *,
    models=MODELS,
    horizons=(1, 5, 20),
    trials=30,
    epochs=50,
    patience=5,
    startup_trials=5,
    warmup_epochs=5,
    device="cpu",
    resume=False,
):
    if (
        not models
        or len(set(models)) != len(models)
        or any(m not in MODELS for m in models)
        or not horizons
        or len(set(horizons)) != len(horizons)
        or any(h not in (1, 5, 20) for h in horizons)
        or min(trials, epochs, patience) < 1
        or min(startup_trials, warmup_epochs) < 0
    ):
        raise ValueError("invalid models, horizons or search settings")
    benchmark = load_benchmark()
    assert_contract_unchanged(benchmark.contract)
    settings = {
        "benchmark_sha256": benchmark.contract_sha256,
        "models": list(models),
        "horizons": list(horizons),
        "epochs": epochs,
        "patience": patience,
        "startup_trials": startup_trials,
        "warmup_epochs": warmup_epochs,
        "seed": SEED,
        "device": device,
        "protocol": "gold-optuna-early-v1",
        "source_sha256": {str(p): sha256_file(p) for p in SOURCE_FILES},
        "runtime": runtime_versions(),
    }
    if output.exists():
        if not resume:
            raise ValueError("output exists; pass --resume to continue the same search")
        if (output / "manifest.json").exists():
            raise ValueError("evaluated run is frozen; start a new run")
        if not (output / "optuna.sqlite3").is_file():
            raise ValueError("cannot resume: study database is missing")
        if json.loads((output / "settings.json").read_text()) != settings:
            raise ValueError("resume settings do not match original search")
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    target_path = output / "target_trials.json"
    previous_target = (
        json.loads(target_path.read_text())["trials"] if target_path.exists() else 0
    )
    if trials < previous_target:
        raise ValueError("cannot lower the target trial count when resuming")
    target_path.write_text(json.dumps({"trials": trials}) + "\n")
    storage = optuna.storages.RDBStorage(
        url=f"sqlite:///{(output / 'optuna.sqlite3').resolve()}",
        heartbeat_interval=5,
        grace_period=30,
    )
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    torch.set_num_threads(1)
    cache = {"feature_names": benchmark.feature_names}
    with threadpool_limits(limits=1):
        for h in horizons:
            train = benchmark.batch(h, "train")
            val = benchmark.batch(h, "validation")
            for name in models:
                study = optuna.create_study(
                    study_name=f"{name}_h{h}",
                    storage=storage,
                    load_if_exists=True,
                    direction="minimize",
                    sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=5),
                    pruner=optuna.pruners.MedianPruner(
                        n_startup_trials=startup_trials,
                        n_warmup_steps=warmup_epochs,
                        n_min_trials=2,
                    ),
                )
                optuna.storages.fail_stale_trials(study)
                # Avoid restarting the identical sampler stream after resume.
                study.sampler = optuna.samplers.TPESampler(
                    seed=SEED + len(study.trials), n_startup_trials=5
                )
                if any(
                    t.state == optuna.trial.TrialState.RUNNING for t in study.trials
                ):
                    raise ValueError(
                        f"{study.study_name} has a running/stale trial; resolve it before resuming"
                    )
                remaining = max(0, trials - len(study.trials))
                if name == "hmm" and not study.trials:
                    study.enqueue_trial({"states": 2})
                    remaining = max(0, trials - 1)
                # An enqueued WAITING trial is counted by optimize separately.
                run_count = remaining + sum(
                    t.state == optuna.trial.TrialState.WAITING for t in study.trials
                )

                def objective(trial):
                    try:
                        if name in CLASSICAL:
                            params = suggest(trial, name)
                            predictor = fit_model(
                                name,
                                params,
                                h,
                                train,
                                val,
                                cache,
                                output,
                                trial.number,
                                epochs,
                                device,
                            )
                            pred = predictor(val)
                            if (
                                pred.shape != val[2].shape
                                or not np.isfinite(pred).all()
                            ):
                                raise ValueError("invalid validation prediction")
                            return float(np.sqrt(np.mean((pred - val[2]) ** 2)))
                        params = suggest_neural(trial, name)
                        model, scale, best_epoch, history = neural_fit(
                            name,
                            params,
                            h,
                            train,
                            val,
                            cache,
                            epochs=epochs,
                            patience=patience,
                            trial=trial,
                            device=device,
                        )
                        trial.set_user_attr("selected_epoch", best_epoch)
                        trial.set_user_attr(
                            "stop_reason",
                            "patience" if len(history) < epochs else "epoch_limit",
                        )
                        return min(history)
                    except optuna.TrialPruned:
                        raise
                    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                        trial.set_user_attr("failure", f"{type(exc).__name__}: {exc}")
                        raise

                if run_count:
                    study.optimize(
                        objective,
                        n_trials=run_count,
                        catch=(ValueError, RuntimeError, np.linalg.LinAlgError),
                    )
                print(f"{name} h={h}: {len(study.trials)} trials", flush=True)
    assert_contract_unchanged(benchmark.contract)
    return settings


def evaluate_search(output: Path):
    """Refit selected configurations and score the frozen evaluation block once."""
    settings = json.loads((output / "settings.json").read_text())
    target = json.loads((output / "target_trials.json").read_text())["trials"]
    b = load_benchmark()
    if (
        settings["benchmark_sha256"] != b.contract_sha256
        or settings["source_sha256"] != {str(p): sha256_file(p) for p in SOURCE_FILES}
        or settings["runtime"] != runtime_versions()
    ):
        raise ValueError("benchmark, source, or runtime changed since the search")
    if (output / "manifest.json").exists():
        raise ValueError("evaluation already exists; use a new run directory")
    storage = f"sqlite:///{(output / 'optuna.sqlite3').resolve()}"
    studies = {}
    # Fail before touching holdout data when any study is incomplete.
    for h in settings["horizons"]:
        for name in settings["models"]:
            study = optuna.load_study(study_name=f"{name}_h{h}", storage=storage)
            if len(study.trials) < target or any(
                t.state
                in (optuna.trial.TrialState.RUNNING, optuna.trial.TrialState.WAITING)
                for t in study.trials
            ):
                raise ValueError(
                    f"{study.study_name} has not completed its requested trials"
                )
            if not any(
                t.state == optuna.trial.TrialState.COMPLETE for t in study.trials
            ):
                raise ValueError(f"{study.study_name} has no successful trial")
            studies[(h, name)] = study
    cache = {"feature_names": b.feature_names}
    fitted = {}
    histories = {}
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        # Refit from the chosen validation settings without reading evaluation data.
        for h in settings["horizons"]:
            train = b.batch(h, "train")
            val = b.batch(h, "validation")
            for name in settings["models"]:
                best = studies[(h, name)].best_trial
                params = dict(best.params)
                if name in CLASSICAL:
                    if name == "autogluon":
                        from autogluon.tabular import TabularPredictor

                        saved = TabularPredictor.load(
                            str(
                                output / "autogluon_trials" / f"h{h}_trial{best.number}"
                            )
                        )
                        names = [
                            f"lag{lag}__{column}"
                            for lag in range(7, -1, -1)
                            for column in b.feature_names
                        ]
                        if saved.features() != names:
                            raise ValueError("AutoGluon input columns changed")

                        def predictor(batch, saved=saved, names=names):
                            x = batch[1]
                            return saved.predict(
                                pd.DataFrame(x.reshape(len(x), -1), columns=names)
                            ).to_numpy(float)
                    else:
                        predictor = fit_model(
                            name,
                            params,
                            h,
                            train,
                            val,
                            cache,
                            output,
                            1_000_000 + best.number,
                            settings["epochs"],
                            settings["device"],
                        )
                    val_pred = predictor(val)
                    value = float(np.sqrt(np.mean((val_pred - val[2]) ** 2)))
                    if not np.isclose(value, best.value, rtol=1e-6, atol=1e-10):
                        raise ValueError(
                            f"{name} h={h} selected trial did not reproduce its validation RMSE"
                        )
                    fitted[(h, name)] = (predictor, params, best, None)
                else:
                    model, scale, epoch, history = neural_fit(
                        name,
                        params,
                        h,
                        train,
                        val,
                        cache,
                        epochs=settings["epochs"],
                        patience=settings["patience"],
                        trial=None,
                        device=settings["device"],
                    )
                    if not np.isclose(min(history), best.value, rtol=1e-6, atol=1e-10):
                        raise ValueError(
                            f"{name} h={h} selected trial did not reproduce its validation RMSE"
                        )
                    if epoch != best.user_attrs.get("selected_epoch"):
                        raise ValueError(
                            f"{name} h={h} selected epoch did not reproduce"
                        )
                    fitted[(h, name)] = (model, params, best, scale)
                    histories[(h, name)] = {
                        "selected_epoch": epoch,
                        "validation_rmse_history": history,
                    }
        predictions, records = [], []
        for h in settings["horizons"]:
            ti, tx, ty = b.batch(h, "train")
            vi, _, _ = b.batch(h, "validation")
            batch = b.batch(h, "evaluation")
            ids, x, y = batch
            for name in settings["models"]:
                model, params, best, scale = fitted[(h, name)]
                if name in CLASSICAL:
                    forecast = model(batch)
                else:
                    model.eval()
                    with torch.inference_mode():
                        xt = torch.tensor(
                            x, dtype=torch.float32, device=settings["device"]
                        )
                        if name in HMM_NEURAL:
                            hmm = hmm_for(h, tx, ty, cache)
                            probs = torch.tensor(
                                filtered_regime_paths(hmm, x),
                                dtype=torch.float32,
                                device=settings["device"],
                            )
                            result = model(xt, probs)
                        else:
                            result = model(xt)
                        forecast = (
                            result[0][:, -1] if isinstance(result, tuple) else result
                        ).cpu().numpy() * scale
                frame = pd.DataFrame(
                    {"sample_id": ids, "actual": y, "prediction": forecast}
                )
                validate_predictions(ids, y, frame)
                frame.insert(0, "horizon", h)
                frame.insert(0, "model", name)
                frame["observation_date"] = b.dates[ids]
                predictions.append(frame)
                metrics = forecasting_metrics(y, forecast)
                records.append(
                    {
                        "model": name,
                        "model_version": "optuna-early-v1",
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
                        "seed": SEED,
                        "selected_trial": best.number,
                        "validation_rmse": best.value,
                        "training_configuration": json.dumps(params, sort_keys=True),
                        "selected_epoch": histories.get((h, name), {}).get(
                            "selected_epoch"
                        ),
                        "parameter_count": count_parameters(name, params, model),
                        "update_policy": "online_matured_labels"
                        if name
                        in ("online_rls", "linear_delta", "kernel_delta", "hmm_delta")
                        else "offline_fixed",
                    }
                )
    assert_contract_unchanged(b.contract)
    pd.concat(predictions, ignore_index=True).to_csv(
        output / "predictions.csv", index=False, float_format="%.17g"
    )
    digest = sha256_file(output / "predictions.csv")
    for row in records:
        row["prediction_artifact_sha256"] = digest
    pd.DataFrame(records).to_csv(
        output / "results.csv", index=False, float_format="%.17g"
    )
    trial_rows = []
    for (h, name), study in studies.items():
        for trial in study.trials:
            trial_rows.append(
                {
                    "horizon": h,
                    "model": name,
                    "trial": trial.number,
                    "state": trial.state.name,
                    "validation_rmse": trial.value,
                    "parameters": json.dumps(trial.params, sort_keys=True),
                    "user_attrs": json.dumps(trial.user_attrs, sort_keys=True),
                }
            )
    pd.DataFrame(trial_rows).to_csv(
        output / "trials.csv", index=False, float_format="%.17g"
    )
    for (h, name), (model, params, best, scale) in fitted.items():
        if name not in CLASSICAL:
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "target_scale": scale,
                    "configuration": params,
                    "selected_epoch": histories[(h, name)]["selected_epoch"],
                },
                output / f"{name}_h{h}.pt",
            )
    for h in settings["horizons"]:
        if (h, 2) in cache:
            hmm = cache[(h, 2)]
            np.savez_compressed(
                output / f"hmm_h{h}.npz",
                startprob=hmm.hmm.startprob_,
                transmat=hmm.hmm.transmat_,
                means=hmm.hmm.means_,
                covars=hmm.hmm._covars_,
            )
    # SQLite may maintain sidecars while the storage engine is alive; pin the
    # exported trials rather than a mutable database file.
    manifest = {
        "status": "EXPLORATORY_UNVERIFIED_TIMING",
        "mode": "CONTROLLED_ARCHITECTURE",
        "contract_sha256": b.contract_sha256,
        "registry_sha256": b.contract["feature_registry"]["sha256"],
        "settings": settings,
        "target_trials": target,
        "optuna_version": optuna.__version__,
        "artifacts": {
            p.relative_to(output).as_posix(): sha256_file(p)
            for p in sorted(output.rglob("*"))
            if p.is_file()
            and p.name not in ("manifest.json", "optuna.sqlite3")
            and not p.name.startswith("optuna.sqlite3-")
        },
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    )
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    p.add_argument(
        "--horizons", nargs="+", type=int, choices=(1, 5, 20), default=[1, 5, 20]
    )
    p.add_argument("--trials", type=int, default=30)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--startup-trials", type=int, default=5)
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--device", default="cpu")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--evaluate", action="store_true")
    a = p.parse_args()
    if a.evaluate:
        print(json.dumps(evaluate_search(a.output), indent=2))
    else:
        print(
            json.dumps(
                run_search(
                    a.output,
                    models=a.models,
                    horizons=a.horizons,
                    trials=a.trials,
                    epochs=a.epochs,
                    patience=a.patience,
                    startup_trials=a.startup_trials,
                    warmup_epochs=a.warmup_epochs,
                    device=a.device,
                    resume=a.resume,
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
