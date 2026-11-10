"""Bounded exploratory model benchmark over frozen Phase 10 folds.

The module consumes folds from :mod:`quant.models.evaluation`; it never
creates a random split and it never accesses rows outside those fold indices.
Only JSON-friendly model cards are returned; fitted estimators are discarded.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .evaluation import NestedEvaluation, EvaluationFold


WARNING = "UNVERIFIED_EXPLORATORY_REAL / NOT VALIDATED / NOT FOR TRADING"


def _metrics(actual: np.ndarray, pred: np.ndarray) -> dict[str, float | int | None]:
    err = actual - pred
    return {"n": int(len(actual)), "rmse": float(np.sqrt(np.mean(err ** 2))),
            "mae": float(np.mean(np.abs(err))),
            "directional_accuracy": float(np.mean(np.sign(actual) == np.sign(pred)))}


def _pipe(kind: str, params: dict, seed: int):
    if kind == "ridge":
        est = Ridge(alpha=params["alpha"])
    elif kind == "elastic_net":
        est = ElasticNet(alpha=params["alpha"], l1_ratio=params["l1_ratio"],
                         max_iter=10000, tol=1e-4, selection="cyclic")
    elif kind == "random_forest":
        est = RandomForestRegressor(n_estimators=100, max_depth=4, min_samples_leaf=10,
                                    max_features=0.7, random_state=seed, n_jobs=1)
    elif kind == "hist_gradient_boosting":
        est = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=7,
                                            min_samples_leaf=20, l2_regularization=1.0,
                                            learning_rate=0.05, random_state=seed)
    else:
        raise ValueError(f"unknown estimator: {kind}")
    if kind in {"random_forest", "hist_gradient_boosting"}:
        return make_pipeline(SimpleImputer(strategy="median"), est)
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), est)


def _candidate_grid(include_trees: bool, available_features: int) -> dict[str, list[dict]]:
    # Tiny fixed grids. Tree candidates are omitted for very narrow/small inputs.
    result = {
        "ridge": [{"alpha": a} for a in (0.1, 1.0, 10.0)],
        "elastic_net": [{"alpha": a, "l1_ratio": l} for a in (1e-4, 1e-3, 1e-2)
                        for l in (0.2, 0.8)],
    }
    if include_trees and available_features >= 3:
        result["random_forest"] = [{}]
        result["hist_gradient_boosting"] = [{}]
    return result


def _select(kind: str, params: list[dict], x: np.ndarray, y: np.ndarray,
            folds: Sequence[EvaluationFold], seed: int) -> tuple[dict, list[dict]]:
    trials = []
    for pi, param in enumerate(params):
        losses = []
        for fold in folds:
            tr, va = np.asarray(fold.train_indices), np.asarray(fold.evaluation_indices)
            estimator = _pipe(kind, param, seed + pi)
            estimator.fit(x[tr], y[tr])
            losses.append(float(np.sqrt(np.mean((y[va] - estimator.predict(x[va])) ** 2))))
        trials.append({"parameters": param, "inner_fold_rmse": losses,
                       "mean_inner_rmse": float(np.mean(losses))})
    # Stable tie-break follows declaration order.
    return min(trials, key=lambda t: t["mean_inner_rmse"])["parameters"], trials


def _moving_block_delta_interval(actual: np.ndarray, left: np.ndarray, right: np.ndarray,
                                 *, seed: int, block: int, replicates: int = 1000) -> dict:
    """Paired percentile interval for RMSE difference (left minus right)."""
    n = len(actual)
    if n < 2:
        return {"lower_95": None, "upper_95": None, "replicates": 0}
    rng = np.random.default_rng(seed)
    starts = np.arange(n)
    vals = []
    for _ in range(replicates):
        ids = []
        while len(ids) < n:
            s = int(rng.choice(starts))
            ids.extend((s + np.arange(block)) % n)
        ids = np.asarray(ids[:n])
        vals.append(np.sqrt(np.mean((actual[ids] - left[ids]) ** 2)) -
                    np.sqrt(np.mean((actual[ids] - right[ids]) ** 2)))
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return {"lower_95": float(lo), "upper_95": float(hi), "replicates": replicates,
            "seed": seed, "block_length": block,
            "method": "paired circular moving-block percentile; exploratory, serial dependence assumptions remain"}


def _regime_diagnostic(x: np.ndarray, names: Sequence[str], train_ids: np.ndarray,
                       eval_ids: np.ndarray, actual: np.ndarray,
                       predictions: Mapping[str, np.ndarray]) -> dict:
    """Score by a high-volatility flag whose threshold uses training rows only."""
    col = names.index("volatility_regime_ratio_20_60") if "volatility_regime_ratio_20_60" in names else None
    if col is None:
        return {"status": "SKIPPED_FEATURE_UNAVAILABLE", "feature": "volatility_regime_ratio_20_60"}
    train_values = x[train_ids, col]
    train_values = train_values[np.isfinite(train_values)]
    if not len(train_values):
        return {"status": "SKIPPED_NO_FINITE_TRAINING_REGIME_VALUES",
                "feature": "volatility_regime_ratio_20_60"}
    threshold = float(np.quantile(train_values, .75))
    values = x[eval_ids, col]
    masks = {"high_volatility": np.isfinite(values) & (values >= threshold),
             "other": np.isfinite(values) & (values < threshold),
             "missing_regime": ~np.isfinite(values)}
    return {"status": "COMPLETED", "feature": "volatility_regime_ratio_20_60",
            "threshold_quantile": .75, "training_only_threshold": threshold,
            "groups": {group: {name: (_metrics(actual[mask], pred[mask]) if mask.any() else {"n": 0, "rmse": None, "mae": None, "directional_accuracy": None})
                               for name, pred in predictions.items()}
                       for group, mask in masks.items()}}


def _shuffled_label_negative_control(x: np.ndarray, y: np.ndarray,
                                    evaluation: NestedEvaluation, *, seed: int,
                                    replicates: int = 50) -> dict:
    """Train fixed Ridge controls on permuted outer-training labels.

    Each permutation is confined to the current outer training window. Scores
    are against the unpermuted outer evaluation targets, so this can only serve
    as a leakage/sanity diagnostic, never as a model candidate or claim.
    """
    if replicates < 1:
        raise ValueError("negative-control replicates must be positive")
    rng = np.random.default_rng(seed)
    deltas = []
    fold_results = []
    for fold in evaluation.outer_folds:
        train_ids = np.asarray(fold.train_indices)
        eval_ids = np.asarray(fold.evaluation_indices)
        actual = y[eval_ids]
        zero_rmse = float(np.sqrt(np.mean(actual ** 2)))
        fold_deltas = []
        for _ in range(replicates):
            shuffled = rng.permutation(y[train_ids])
            estimator = _pipe("ridge", {"alpha": 1.0}, seed)
            estimator.fit(x[train_ids], shuffled)
            pred = estimator.predict(x[eval_ids])
            fold_deltas.append(float(np.sqrt(np.mean((actual - pred) ** 2)) - zero_rmse))
        deltas.extend(fold_deltas)
        fold_results.append({
            "fold": fold.fold,
            "replicates": len(fold_deltas),
            "mean_rmse_delta_vs_zero": float(np.mean(fold_deltas)),
            "improved_replicates": int(np.sum(np.asarray(fold_deltas) < 0)),
        })
    values = np.asarray(deltas)
    return {
        "method": "fixed Ridge alpha=1; independently permute labels within each outer training window; score on original outer evaluation labels",
        "classification": "SANITY_CONTROL_ONLY",
        "seed": int(seed),
        "replicates_per_outer_fold": int(replicates),
        "outer_fold_count": len(fold_results),
        "mean_rmse_delta_vs_zero": float(np.mean(values)),
        "median_rmse_delta_vs_zero": float(np.median(values)),
        "improved_replicates": int(np.sum(values < 0)),
        "total_replicates": int(len(values)),
        "improved_fraction": float(np.mean(values < 0)),
        "reproducible_improvement_flag": bool(np.mean(values < 0) >= 0.8),
        "folds": fold_results,
        "limitation": "A shuffled-label negative control is a leakage sanity check, not evidence of validity or absence of leakage.",
    }


def benchmark_nested(
    features: pd.DataFrame | np.ndarray,
    target: Sequence[float],
    evaluation: NestedEvaluation,
    *,
    feature_groups: Mapping[str, Sequence[str]] | None = None,
    seed: int = 2718,
    include_trees: bool = True,
    bootstrap_replicates: int = 1000,
) -> dict:
    """Tune and score compact models using the supplied chronological folds.

    ``features`` and ``target`` are row-aligned to evaluation indices. The
    estimator's imputer and scaler are fitted afresh inside each fold. Every
    score and confidence interval is explicitly adaptive/exploratory.
    """
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer")
    seed = int(seed)
    names = list(features.columns) if isinstance(features, pd.DataFrame) else [f"x{i}" for i in range(np.asarray(features).shape[1])]
    x = features.to_numpy(dtype=float) if isinstance(features, pd.DataFrame) else np.asarray(features, dtype=float)
    y = np.asarray(target, dtype=float)
    if x.ndim != 2 or y.ndim != 1 or len(x) != len(y) or not len(y):
        raise ValueError("features and target must be nonempty, row-aligned arrays")
    if np.isinf(x).any() or not np.isfinite(y).all():
        raise ValueError("features may contain NaN but no infinity; targets must be finite")
    folds = evaluation.outer_folds
    if not folds or len(evaluation.inner_folds) != len(folds):
        raise ValueError("nested evaluation must provide matching nonempty outer and inner folds")
    models = {"zero_return": [], "historical_mean": [], "persistence": []}
    model_specs = _candidate_grid(include_trees, x.shape[1])
    models.update({k: [] for k in model_specs})
    trial_ledger = []
    skipped_models = {}
    # Fold-mean means the training-fold target average, recalculated per fold.
    persistence_col = names.index("log_return_1") if "log_return_1" in names else None
    for outer_i, fold in enumerate(folds):
        tr, va = np.asarray(fold.train_indices), np.asarray(fold.evaluation_indices)
        actual = y[va]
        baseline_preds = {
            "zero_return": np.zeros(len(va)),
            "historical_mean": np.full(len(va), np.mean(y[tr])),
            "persistence": (evaluation.horizon * x[va, persistence_col].copy() if persistence_col is not None else np.zeros(len(va))),
        }
        if persistence_col is None:
            models["persistence"] = None
        else:
            models["persistence"].append({"fold": fold.fold, **_metrics(actual, baseline_preds["persistence"])})
        for name in ("zero_return", "historical_mean"):
            models[name].append({"fold": fold.fold, **_metrics(actual, baseline_preds[name])})
        if persistence_col is not None:
            models["persistence"][-1]["regime_metrics"] = _regime_diagnostic(
                x, names, tr, va, actual, {"persistence": baseline_preds["persistence"]})
        for name in ("zero_return", "historical_mean"):
            models[name][-1]["regime_metrics"] = _regime_diagnostic(
                x, names, tr, va, actual, {name: baseline_preds[name]})
        comparison_baselines = {key: value for key, value in baseline_preds.items()
                                if key != "persistence" or persistence_col is not None}
        for kind, params in model_specs.items():
            if models[kind] is None:
                continue
            try:
                selected, trials = _select(kind, params, x, y, evaluation.inner_folds[outer_i], seed + outer_i * 100)
                estimator = _pipe(kind, selected, seed + outer_i)
                estimator.fit(x[tr], y[tr])
                pred = estimator.predict(x[va])
            except Exception as exc:
                if kind not in {"random_forest", "hist_gradient_boosting"}:
                    raise
                models[kind] = None
                skipped_models[kind] = f"{type(exc).__name__}: {exc}"
                trial_ledger = [item for item in trial_ledger if item["model"] != kind]
                continue
            trial_ledger.append({"model": kind, "outer_fold": fold.fold, "trials": trials,
                                 "selected_parameters": selected})
            deltas = {baseline: float(_metrics(actual, pred)["rmse"] - _metrics(actual, baseline_pred)["rmse"])
                      for baseline, baseline_pred in comparison_baselines.items()}
            models[kind].append({"fold": fold.fold, **_metrics(actual, pred), "parameters": selected,
                                 "rmse_delta_vs_baselines": deltas,
                                 "regime_metrics": _regime_diagnostic(x, names, tr, va, actual, {kind: pred})})
    # Pool each model's outer predictions only for descriptive paired bootstrap.
    pooled_actual = []
    pooled_predictions = {key: ([] if value is not None else None) for key, value in models.items()}
    for outer_i, fold in enumerate(folds):
        va = np.asarray(fold.evaluation_indices)
        a = y[va]
        pooled_actual.extend(a)
        preds = {"zero_return": np.zeros(len(va)), "historical_mean": np.full(len(va), np.mean(y[np.asarray(fold.train_indices)]))}
        preds["persistence"] = evaluation.horizon * x[va, persistence_col] if persistence_col is not None else np.zeros(len(va))
        for kind in model_specs:
            if models[kind] is None:
                continue
            selected = trial_ledger[[i for i, item in enumerate(trial_ledger) if item["model"] == kind][outer_i]]["selected_parameters"]
            estimator = _pipe(kind, selected, seed + outer_i)
            estimator.fit(x[np.asarray(fold.train_indices)], y[np.asarray(fold.train_indices)])
            preds[kind] = estimator.predict(x[va])
        for key in pooled_predictions:
            if pooled_predictions[key] is not None and key in preds:
                pooled_predictions[key].extend(preds[key])
    actual_all = np.asarray(pooled_actual)
    ref = np.asarray(pooled_predictions["zero_return"])
    comparisons = {}
    keys = []
    for key, values in pooled_predictions.items():
        if key == "zero_return" or values is None:
            continue
        pred = np.asarray(values)
        bootstrap_seed = seed + len(keys)
        block_length = max(evaluation.horizon, int(math.ceil(len(actual_all) ** (1 / 3))))
        interval = _moving_block_delta_interval(actual_all, pred, ref, seed=bootstrap_seed,
                                                block=block_length, replicates=bootstrap_replicates)
        diff = _metrics(actual_all, pred)["rmse"] - _metrics(actual_all, ref)["rmse"]
        # Normal approximation based on paired squared-error differences is reported
        # only as a diagnostic input to familywise correction, not a formal claim.
        d = (actual_all - pred) ** 2 - (actual_all - ref) ** 2
        se = float(np.std(d, ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("inf")
        p = float(2 * norm.sf(abs(float(np.mean(d)) / se))) if se > 0 and np.isfinite(se) else 1.0
        keys.append(key)
        comparisons[key] = {"rmse_delta_vs_zero": float(diff), "paired_rmse_delta_block_bootstrap_95pct": interval,
                            "bootstrap": {"seed": bootstrap_seed, "replicates": bootstrap_replicates,
                                          "block_length": block_length},
                            "raw_diagnostic_iid_squared_error_p": p,
                            "p_value_interpretation": "uncorrected descriptive iid approximation; serial dependence and nested selection invalidate formal inference"}
    comparisons_vs_baselines = {}
    baseline_names = ("zero_return", "historical_mean", "persistence")
    candidate_names = ("ridge", "elastic_net", "random_forest", "hist_gradient_boosting")
    for candidate in candidate_names:
        candidate_predictions = pooled_predictions.get(candidate)
        comparisons_vs_baselines[candidate] = {}
        for baseline in baseline_names:
            baseline_predictions = pooled_predictions.get(baseline)
            if candidate_predictions is None or baseline_predictions is None:
                comparisons_vs_baselines[candidate][baseline] = {
                    "status": "UNAVAILABLE_COUNTED_AS_P_ONE",
                    "raw_diagnostic_iid_squared_error_p": 1.0,
                }
                continue
            candidate_array = np.asarray(candidate_predictions)
            baseline_array = np.asarray(baseline_predictions)
            diff = _metrics(actual_all, candidate_array)["rmse"] - _metrics(actual_all, baseline_array)["rmse"]
            interval = _moving_block_delta_interval(
                actual_all, candidate_array, baseline_array, seed=seed + 10000 + len(comparisons_vs_baselines) * 3 + len(comparisons_vs_baselines[candidate]),
                block=max(evaluation.horizon, int(math.ceil(len(actual_all) ** (1 / 3)))),
                replicates=bootstrap_replicates)
            squared_error_delta = ((actual_all - candidate_array) ** 2 - (actual_all - baseline_array) ** 2)
            se = float(np.std(squared_error_delta, ddof=1) / np.sqrt(len(squared_error_delta))) if len(squared_error_delta) > 1 else float("inf")
            p_value = float(2 * norm.sf(abs(float(np.mean(squared_error_delta)) / se))) if se > 0 and np.isfinite(se) else 1.0
            comparisons_vs_baselines[candidate][baseline] = {
                "status": "COMPLETED", "rmse_delta": float(diff),
                "paired_rmse_delta_block_bootstrap_95pct": interval,
                "raw_diagnostic_iid_squared_error_p": p_value,
                "p_value_interpretation": "uncorrected descriptive iid approximation; serial dependence and nested selection invalidate formal inference",
            }
    # Predeclared Ridge ablations: complete feature set and leave-one-family-out.
    ablations = {"all_features": {"removed_features": [], "folds": []}}
    if feature_groups:
        normalized = {str(g): [names.index(c) for c in cols if c in names] for g, cols in feature_groups.items()}
        for group, removed in normalized.items():
            kept = [i for i in range(x.shape[1]) if i not in removed]
            if not kept:
                ablations[group] = {"status": "SKIPPED_EMPTY_FEATURE_SET"}
                continue
            ablations[group] = {"removed_features": [names[i] for i in removed], "folds": []}
    for ablation_name, ablation in ablations.items():
        if ablation.get("status", "").startswith("SKIPPED"):
            continue
        kept_names = [name for name in names if name not in ablation["removed_features"]]
        kept = [names.index(name) for name in kept_names]
        for outer_i, fold in enumerate(folds):
            tr, va = np.asarray(fold.train_indices), np.asarray(fold.evaluation_indices)
            params, trials = _select("ridge", model_specs["ridge"], x[:, kept], y,
                                     evaluation.inner_folds[outer_i], seed + 5000 + outer_i)
            est = _pipe("ridge", params, seed + 5000 + outer_i)
            est.fit(x[tr][:, kept], y[tr])
            ablation["folds"].append({"fold": fold.fold, **_metrics(y[va], est.predict(x[va][:, kept])),
                                      "selected_parameters": params, "inner_trial_count": len(trials)})
            trial_ledger.append({"model": "ridge_ablation", "ablation": ablation_name,
                                 "outer_fold": fold.fold, "trials": trials,
                                 "selected_parameters": params,
                                 "retained_features": kept_names})
        ablation["retained_features"] = kept_names
    negative_control = _shuffled_label_negative_control(
        x, y, evaluation, seed=seed + 9000, replicates=50)
    return {"schema_version": "1.0.0", "status": "ADAPTIVE_EXPLORATORY",
            "classification": "UNVERIFIED_EXPLORATORY_REAL", "warning": WARNING,
            "horizon": evaluation.horizon, "seed": seed, "feature_names": names,
            "preprocessing": "Simple median imputer and standard scaler refit within each train fold; no serialized estimators",
            "outer_folds": len(folds), "inner_folds_per_outer": [len(fs) for fs in evaluation.inner_folds],
            "models": models, "comparisons_vs_zero": comparisons, "trial_ledger": trial_ledger,
            "comparisons_vs_baselines": comparisons_vs_baselines,
            "skipped_models": skipped_models,
            "negative_control": negative_control,
            "trial_count": sum(len(t["trials"]) for t in trial_ledger),
            "multiplicity": {"method": "pending_global_adjustment_by_runner", "family": keys,
                             "scope": "raw p-values exposed for one Holm family across model by horizon comparisons; no formal inference"},
            "ablations": ablations,
            "limitations": ["Prior full-history screening makes all scores adaptive/exploratory.",
                            "Folds are development-only; the inspected 504-row tail is excluded by evaluation protocol.",
                            "Moving-block intervals and diagnostic iid p-values are not validation evidence.",
                            "No PIT authentication, prospective holdout, trading rule, or profitability claim."],
            "protocol_sha256": hashlib.sha256(json.dumps({"horizon": evaluation.horizon,
                "outer": [[f.train_indices, f.evaluation_indices] for f in folds]}, sort_keys=True).encode()).hexdigest()}
