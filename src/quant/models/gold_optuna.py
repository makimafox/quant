"""Validation-only Optuna search for Gold benchmark forecasting models."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import hmmlearn
import numpy as np
import optuna
import pandas as pd
from scipy.linalg import cho_solve
from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits
import torch

from quant.models.gold_benchmark import _linear_train
from quant.models.gold_benchmark_data import (
    assert_contract_unchanged,
    load_benchmark,
    sha256_file,
    validate_predictions,
)
from quant.models.state_space.gold_hmm import HMMReturnForecaster
from quant.models.state_space.hmm_delta import regime_delta_forecast
from quant.models.state_space.hmm_deltanet2 import filtered_regime_paths
from quant.models.hmm_deltanet2_experiment import fit_candidate as fit_hmm_neural
from quant.models.kernel_deltanet2_experiment import fit_candidate as fit_kernel_neural
from quant.models.kernel.nadaraya_watson import GaussianNadarayaWatsonRegressor
from quant.models.linear_deltanet2_experiment import fit_candidate as fit_linear_neural
from quant.evaluation.metrics import forecasting_metrics
from quant.models.tune_gold_delta import features_for, fit_neural, online_forecast

MODELS = (
    "ridge",
    "online_rls",
    "linear_delta",
    "kernel_delta",
    "neural_deltanet2",
    "nadaraya_watson",
    "autogluon",
    "kernel_deltanet2",
    "linear_deltanet2",
    "hmm",
    "hmm_delta",
    "hmm_deltanet2",
)
SEED = 1729


def rls_forecast(tx, ty, x, y, ids, horizon, alpha):
    flat = tx.reshape(len(tx), -1)
    ex = x.reshape(len(x), -1)
    coefficients, factor = _linear_train(flat, ty, alpha)
    covariance = cho_solve(factor, np.eye(flat.shape[1] + 1))
    design = np.column_stack((np.ones(len(ex)), ex))
    output = np.empty(len(ids))
    cursor = 0
    for i, t in enumerate(ids):
        while cursor < i and ids[cursor] + horizon <= t:
            vector = design[cursor]
            projected = covariance @ vector
            gain = projected / (1 + vector @ projected)
            coefficients += gain * (y[cursor] - vector @ coefficients)
            covariance -= np.outer(gain, projected)
            cursor += 1
        output[i] = design[i] @ coefficients
    return output


def suggest(trial, name):
    if name in ("ridge", "online_rls"):
        return {"alpha": trial.suggest_float("alpha", 0.1, 1000.0, log=True)}
    if name in ("linear_delta", "kernel_delta", "hmm_delta"):
        p = {
            "learning_rate": trial.suggest_float("learning_rate", 0.003, 0.3, log=True),
            "l2": trial.suggest_float("l2", 0.000001, 0.003, log=True),
        }
        if name == "kernel_delta":
            p.update(
                features=trial.suggest_categorical("features", [64, 128]),
                bandwidth=trial.suggest_float("bandwidth", 0.5, 4.0, log=True),
            )
        return p
    if name == "nadaraya_watson":
        return {"bandwidth": trial.suggest_float("bandwidth", 4.0, 80.0, log=True)}
    if name == "autogluon":
        return {
            "num_leaves": trial.suggest_categorical("num_leaves", [7, 15, 31]),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        }
    if name == "hmm":
        return {"states": trial.suggest_categorical("states", [2, 3])}
    hidden = trial.suggest_categorical("hidden_dim", [16, 32])
    p = {"hidden_dim": hidden, "key_dim": hidden // 2, "value_dim": hidden // 2}
    if name not in ("kernel_deltanet2", "linear_deltanet2"):
        p["learning_rate"] = trial.suggest_float(
            "learning_rate", 0.0002, 0.001, log=True
        )
    if name == "kernel_deltanet2":
        p.update(
            rff_features=trial.suggest_categorical("rff_features", [64, 128]),
            bandwidth=trial.suggest_float("bandwidth", 0.5, 4.0, log=True),
        )
    return p


def fit_model(
    name, p, h, train, validation, hmm_cache, output, trial_number, epochs, device
):
    ti, tx, ty = train
    vi, vx, vy = validation

    def flat(x):
        return x.reshape(len(x), -1)

    if name == "zero_return":
        return lambda batch: np.zeros(len(batch[0]), dtype=float)
    elif name == "historical_mean_return":
        mean = float(np.mean(ty))
        return lambda batch: np.full(len(batch[0]), mean, dtype=float)
    elif name in ("ols", "elastic_net", "kernel_ridge", "rbf_svr"):
        constructors = {
            "ols": lambda: LinearRegression(),
            "elastic_net": lambda: ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=5000),
            "kernel_ridge": lambda: KernelRidge(alpha=1.0, kernel="rbf", gamma=0.01),
            "rbf_svr": lambda: SVR(C=1.0, epsilon=0.01, kernel="rbf", gamma="scale"),
        }
        model = constructors[name]().fit(flat(tx), ty)
        return lambda batch: model.predict(flat(batch[1]))
    elif name == "ridge":
        coeff, _ = _linear_train(flat(tx), ty, p["alpha"], penalize_intercept=False)

        def predict(batch):
            _, x, _ = batch
            return np.column_stack((np.ones(len(x)), flat(x))) @ coeff
    elif name == "online_rls":
        coefficients, _ = _linear_train(flat(tx), ty, p["alpha"])

        def predict(batch, *, update_online=True):
            ids, x, y = batch
            if update_online:
                return rls_forecast(tx, ty, x, y, ids, h, p["alpha"])
            return np.column_stack((np.ones(len(x)), flat(x))) @ coefficients
    elif name in ("linear_delta", "kernel_delta"):
        a, _ = features_for(name, tx, p)

        def predict(batch, *, update_online=True):
            ids, x, y = batch
            phi, _ = features_for(name, x, p)
            if update_online:
                return online_forecast(
                    a, ty, phi, y, ids, h, p, normalized=name == "linear_delta"
                )[0]
            _, weights = online_forecast(
                a,
                ty,
                np.empty((0, a.shape[1])),
                np.empty(0),
                np.empty(0, dtype=int),
                h,
                p,
                normalized=name == "linear_delta",
            )
            return phi @ weights
    elif name == "nadaraya_watson":
        model = GaussianNadarayaWatsonRegressor(p["bandwidth"], standardize=False).fit(
            flat(tx), ty
        )

        def predict(batch):
            return model.predict(flat(batch[1]))
    elif name == "autogluon" or name.startswith("autogluon_"):
        from autogluon.features.generators import IdentityFeatureGenerator
        from autogluon.tabular import TabularPredictor

        names = [
            f"lag{lag}__{name}"
            for lag in range(7, -1, -1)
            for name in hmm_cache["feature_names"]
        ]
        a = pd.DataFrame(flat(tx), columns=names)
        a["__target"] = ty
        v = pd.DataFrame(flat(vx), columns=names)
        v["__target"] = vy
        cache_key = ("autogluon_components", h)
        if cache_key not in hmm_cache:
            path = output / "autogluon_pipeline" / f"h{h}"
            model = TabularPredictor(
                label="__target",
                problem_type="regression",
                eval_metric="root_mean_squared_error",
                path=str(path),
                verbosity=0,
                learner_kwargs={"random_state": SEED},
            )
            model.fit(
                train_data=a,
                tuning_data=v,
                time_limit=60,
                hyperparameters={
                    "GBM": {
                        "num_leaves": p.get("num_leaves", 15),
                        "learning_rate": p.get("learning_rate", 0.03),
                    },
                    "CAT": {"iterations": 300, "learning_rate": 0.03},
                    "XGB": {"n_estimators": 300, "learning_rate": 0.03, "max_depth": 5},
                    "RF": {"n_estimators": 300, "max_features": 0.8},
                    "XT": {"n_estimators": 300, "max_features": 0.8},
                    "KNN": {"n_neighbors": 10},
                },
                feature_generator=IdentityFeatureGenerator(random_state=SEED),
                fit_weighted_ensemble=False,
                num_cpus=1,
                num_gpus=0,
            )
            if model.features() != names:
                raise ValueError("AutoGluon did not preserve all ordered input columns")
            cache_key_models = model.model_names()
            hmm_cache[cache_key] = (model, names, cache_key_models)
        model, names, model_names = hmm_cache[cache_key]

        component_prefix = {
            "autogluon_gbm": "LightGBM",
            "autogluon_catboost": "CatBoost",
            "autogluon_xgboost": "XGBoost",
            "autogluon_random_forest": "RandomForest",
            "autogluon_extra_trees": "ExtraTrees",
            "autogluon_knn": "KNeighbors",
        }
        component = None
        if name != "autogluon":
            prefix = component_prefix[name]
            component = next(
                (candidate for candidate in model_names if candidate.startswith(prefix)),
                None,
            )
            if component is None:
                raise ValueError(
                    f"AutoGluon learner {prefix} was not trained; available={model_names}"
                )

        def predict(batch):
            frame = pd.DataFrame(flat(batch[1]), columns=names)
            return model.predict(frame, model=component).to_numpy(float)
    elif name in ("hmm", "hmm_delta", "hmm_deltanet2"):
        states = p.get("states", 2)
        cache_key = (h, states)
        if cache_key not in hmm_cache:
            hmm = HMMReturnForecaster(n_states=states).fit(tx, ty)
            hist = list(hmm.hmm.monitor_.history)
            if len(hist) < 2 or not 0 <= hist[-1] - hist[-2] < hmm.hmm.tol:
                raise ValueError(
                    "HMM candidate did not converge by likelihood tolerance"
                )
            hmm_cache[cache_key] = hmm
        hmm = hmm_cache[cache_key]
        if name == "hmm":

            def predict(batch):
                return hmm.predict(batch[1])
        elif name == "hmm_delta":
            train_p = hmm.state_probabilities(tx)

            def predict(batch):
                ids, x, y = batch
                prob = hmm.state_probabilities(x)
                return regime_delta_forecast(
                    flat(tx), ty, train_p, flat(x), y, prob, ids, h, **p
                )[0]
        else:
            tp, vp = filtered_regime_paths(hmm, tx), filtered_regime_paths(hmm, vx)
            model, scale, epoch, _ = fit_hmm_neural(
                tx, tp, ty, vx, vp, vy, p, epochs, device
            )

            def predict(batch):
                x = batch[1]
                prob = filtered_regime_paths(hmm, x)
                model.eval()
                with torch.inference_mode():
                    result, _ = model(
                        torch.tensor(x, dtype=torch.float32, device=device),
                        torch.tensor(prob, dtype=torch.float32, device=device),
                    )
                return result[:, -1].cpu().numpy() * scale
    elif name == "neural_deltanet2":
        model, scale, epoch, _ = fit_neural(
            tx, ty, vx, vy, p, epochs=epochs, device=device
        )

        def predict(batch):
            model.eval()
            with torch.inference_mode():
                out, _ = model(
                    torch.tensor(batch[1], dtype=torch.float32, device=device)
                )
            return out[:, -1].cpu().numpy() * scale
    elif name == "kernel_deltanet2":
        cfg = {
            "rff_features": p["rff_features"],
            "bandwidth": p["bandwidth"],
            "hidden_dim": p["hidden_dim"],
            "key_dim": p["key_dim"],
            "value_dim": p["value_dim"],
        }
        # Existing kernel model trainer uses fixed Adam rate 0.0003.
        model, scale, epoch, _ = fit_kernel_neural(tx, ty, vx, vy, cfg, epochs, device)

        def predict(batch):
            model.eval()
            with torch.inference_mode():
                out, _ = model(
                    torch.tensor(batch[1], dtype=torch.float32, device=device)
                )
            return out[:, -1].cpu().numpy() * scale
    elif name == "linear_deltanet2":
        cfg = {k: p[k] for k in ("hidden_dim", "key_dim", "value_dim")}
        # Existing linear-branch trainer uses fixed Adam rate 0.0003.
        model, scale, epoch, _ = fit_linear_neural(tx, ty, vx, vy, cfg, epochs, device)

        def predict(batch):
            model.eval()
            with torch.inference_mode():
                out = model(torch.tensor(batch[1], dtype=torch.float32, device=device))
            return out.cpu().numpy() * scale
    else:
        raise ValueError(f"unknown model: {name}")
    return predict


def run(output: Path, *, n_trials=5, epochs=5, device="cpu"):
    if output.exists() or n_trials < 1 or epochs < 1:
        raise ValueError("output must be new; trials and epochs must be positive")
    b = load_benchmark()
    assert_contract_unchanged(b.contract)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    selections = {}
    studies = []
    failures = []
    hmm_cache = {"feature_names": b.feature_names}
    start = time.perf_counter()
    with threadpool_limits(limits=1):
        # Search all horizons and models before reading any evaluation labels.
        for h in (1, 5, 20):
            train = b.batch(h, "train")
            val = b.batch(h, "validation")
            for name in MODELS:
                study = optuna.create_study(
                    direction="minimize",
                    sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=1),
                )
                if name == "hmm":
                    study.enqueue_trial({"states": 2})
                objects = {}

                def objective(trial):
                    params = suggest(trial, name)
                    # These existing trainers have a fixed learning rate; do not
                    # pretend their unused suggested rate affected training.
                    if name in ("kernel_deltanet2", "linear_deltanet2"):
                        params["learning_rate"] = 0.0003
                    try:
                        predictor = fit_model(
                            name,
                            params,
                            h,
                            train,
                            val,
                            hmm_cache,
                            output,
                            trial.number,
                            epochs,
                            device,
                        )
                        out = predictor(val)
                        if out.shape != val[2].shape or not np.isfinite(out).all():
                            raise ValueError("invalid validation predictions")
                        score = float(np.sqrt(np.mean((out - val[2]) ** 2)))
                        objects[trial.number] = (predictor, params)
                        return score
                    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                        trial.set_user_attr("failure", f"{type(exc).__name__}: {exc}")
                        raise optuna.TrialPruned(str(exc)) from exc

                study.optimize(objective, n_trials=n_trials)
                for t in study.trials:
                    studies.append(
                        {
                            "model": name,
                            "horizon": h,
                            "trial": t.number,
                            "state": t.state.name,
                            "validation_rmse": t.value,
                            "suggested_parameters": json.dumps(
                                t.params, sort_keys=True
                            ),
                            "failure": t.user_attrs.get("failure"),
                        }
                    )
                if not objects:
                    failures.append(
                        {
                            "model": name,
                            "horizon": h,
                            "reason": "all trials failed or were pruned",
                        }
                    )
                    continue
                best = study.best_trial
                selections[(h, name)] = (
                    objects[best.number][0],
                    objects[best.number][1],
                    best.value,
                    best.number,
                )
        preds = []
        results = []
        for h in (1, 5, 20):
            ti, _, _ = b.batch(h, "train")
            vi, _, _ = b.batch(h, "validation")
            batch = b.batch(h, "evaluation")
            ids, x, y = batch
            for name in MODELS:
                if (h, name) not in selections:
                    continue
                predictor, params, validation, trial_number = selections[(h, name)]
                predicted = predictor(batch)
                frame = pd.DataFrame(
                    {"sample_id": ids, "actual": y, "prediction": predicted}
                )
                validate_predictions(ids, y, frame)
                frame.insert(0, "horizon", h)
                frame.insert(0, "model", name)
                frame["observation_date"] = b.dates[ids]
                preds.append(frame)
                met = forecasting_metrics(y, predicted)
                results.append(
                    {
                        "model": name,
                        "model_version": "optuna-v1",
                        "benchmark_version": b.contract["protocol_version"],
                        "registry_sha256": b.contract["feature_registry"]["sha256"],
                        "feature_count": 117,
                        "lookback": 8,
                        "horizon": h,
                        "train_count": len(ti),
                        "validation_count": len(vi),
                        "evaluation_count": len(ids),
                        "rmse": met["return_rmse"],
                        "mae": met["return_mae"],
                        "seed": SEED,
                        "update_policy": "online_matured_labels"
                        if name
                        in ("online_rls", "linear_delta", "kernel_delta", "hmm_delta")
                        else "offline_fixed",
                        "selected_trial": trial_number,
                        "validation_rmse": validation,
                        "training_configuration": json.dumps(params, sort_keys=True),
                    }
                )
    assert_contract_unchanged(b.contract)
    pd.DataFrame(studies).to_csv(
        output / "trials.csv", index=False, float_format="%.17g"
    )
    if preds:
        pd.concat(preds, ignore_index=True).to_csv(
            output / "predictions.csv", index=False, float_format="%.17g"
        )
        digest = sha256_file(output / "predictions.csv")
        for r in results:
            r["prediction_artifact_sha256"] = digest
    pd.DataFrame(results).to_csv(
        output / "results.csv", index=False, float_format="%.17g"
    )
    manifest = {
        "status": "EXPLORATORY_UNVERIFIED_TIMING",
        "mode": "CONTROLLED_ARCHITECTURE",
        "contract_sha256": b.contract_sha256,
        "registry_sha256": b.contract["feature_registry"]["sha256"],
        "selection": "Optuna validation RMSE; all studies complete before evaluation",
        "trials_per_model_horizon": n_trials,
        "neural_epochs": epochs,
        "seed": SEED,
        "elapsed_seconds": time.perf_counter() - start,
        "failures": failures,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "torch": torch.__version__,
            "optuna": optuna.__version__,
            "hmmlearn": hmmlearn.__version__,
            "device": device,
        },
        "source_sha256": {
            str(p): sha256_file(p)
            for p in (
                Path(__file__),
                Path("src/quant/models/gold_benchmark_data.py"),
                Path("src/quant/models/gold_benchmark.py"),
                Path("src/quant/models/tune_gold_delta.py"),
                Path("src/quant/models/hmm_delta.py"),
                Path("src/quant/models/hmm_deltanet2.py"),
                Path("src/quant/models/gated_deltanet2.py"),
                Path("src/quant/models/kernel_deltanet2.py"),
                Path("src/quant/models/linear_deltanet2.py"),
                Path("src/quant/models/gold_hmm.py"),
            )
        },
        "artifacts": {
            p.relative_to(output).as_posix(): sha256_file(p)
            for p in sorted(output.rglob("*"))
            if p.is_file()
        },
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    )
    return results, failures


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    results, failures = run(
        a.output, n_trials=a.trials, epochs=a.epochs, device=a.device
    )
    print(json.dumps({"results": results, "failures": failures}, indent=2))


if __name__ == "__main__":
    main()
