"""Small chronological baselines for explicitly exploratory quant datasets."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

from quant.eda.datasets import load_dataset
from quant.eda.validation import create_purged_walk_forward_splits
from quant.eda.validation.chronological import PurgedFold


def train_baseline(
    dataset_dir: str | Path,
    output_dir: str | Path,
    *,
    model: str = "ridge",
    mode: str = "engineering_demo",
    train_fraction: float | None = None,
    alpha: float = 1.0,
    l1_ratio: float = 0.5,
    alpha_grid: Sequence[float] | None = None,
    l1_ratio_grid: Sequence[float] | None = None,
    fee_bps_grid: Sequence[float] = (0.0, 5.0, 10.0, 20.0),
    slippage_bps: float = 5.0,
    seed: int = 2718,
) -> dict[str, Any]:
    """Fit a naive or linear baseline on an initial chronological segment.

    Preprocessing parameters are estimated on training rows only. Demo artifacts
    are labeled and must not be interpreted as validated or tradable results.
    """
    if mode not in {"engineering_demo", "exploratory_unverified", "validated"}:
        raise ValueError("mode must be engineering_demo, exploratory_unverified, or validated")
    if model not in {"zero", "persistence", "ridge", "elastic_net"}:
        raise ValueError("model must be zero, persistence, ridge, or elastic_net")
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be non-negative")
    if not np.isfinite(l1_ratio) or not 0 <= l1_ratio <= 1:
        raise ValueError("l1_ratio must be between zero and one")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer")
    seed = int(seed)
    if mode == "exploratory_unverified":
        if alpha_grid is not None or l1_ratio_grid is not None:
            raise ValueError("nested hyperparameter search is disabled for unverified exploratory datasets")
        return _train_exploratory_unverified(dataset_dir, output_dir, model=model,
                                             train_fraction=train_fraction, alpha=alpha,
                                             l1_ratio=l1_ratio, seed=seed)
    if not np.isfinite(slippage_bps) or slippage_bps < 0:
        raise ValueError("slippage_bps must be non-negative")
    fee_scenarios = _validated_grid(fee_bps_grid, fallback=0.0, name="fee_bps", lower=0.0)
    candidate_alphas = _validated_grid(alpha_grid, fallback=alpha, name="alpha", lower=0.0)
    candidate_l1_ratios = _validated_grid(l1_ratio_grid, fallback=l1_ratio, name="l1_ratio", lower=0.0, upper=1.0)
    if model in {"zero", "persistence"} and (alpha_grid is not None or l1_ratio_grid is not None):
        raise ValueError(f"{model} baseline has no tunable regularization parameters")
    if model == "ridge" and l1_ratio_grid is not None:
        raise ValueError("l1_ratio_grid is only valid for elastic_net")
    parameter_candidates = ([{"alpha": a, "l1_ratio": r} for a in candidate_alphas for r in candidate_l1_ratios]
                           if model == "elastic_net" else [{"alpha": a, "l1_ratio": l1_ratio} for a in candidate_alphas])
    nested_tuning = len(parameter_candidates) > 1
    x, y, metadata, contract = load_dataset(dataset_dir, mode=mode)
    research_classification = contract.get("research_classification")
    frozen_split_definition = None
    split_ref = contract.get("development_split")
    if isinstance(split_ref, dict) and isinstance(split_ref.get("path"), str):
        frozen_split_definition = json.loads((Path(dataset_dir) / split_ref["path"]).read_text(encoding="utf-8"))
    frozen_fraction = (frozen_split_definition or {}).get("train_fraction_before_label_purge", 0.8)
    if train_fraction is not None and not np.isclose(train_fraction, frozen_fraction, rtol=0, atol=1e-12):
        raise ValueError("train_fraction differs from the immutable dataset development split")
    train_fraction = float(frozen_fraction)
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between zero and one")
    persistence_column = None
    if model == "persistence":
        if "log_return_1" not in x.columns:
            raise ValueError("persistence baseline requires the log_return_1 feature")
        persistence_column = list(x.columns).index("log_return_1")
    regime_column = next((name for name in ("volatility_20", "volatility_regime_ratio_20_60")
                          if name in x.columns), None)
    if mode == "validated" and contract.get("status") != "VERIFIED_PIT_TRAINABLE":
        raise PermissionError("dataset is not approved for verified PIT training")
    n_train = int(len(x) * train_fraction)
    if n_train < 2 or n_train >= len(x):
        raise ValueError("dataset needs at least two training and one evaluation row")
    values = x.to_numpy(dtype=float)
    targets = y.to_numpy(dtype=float)
    if np.isinf(values).any() or not np.isfinite(targets).all():
        raise ValueError("features may contain NaN but not infinity; targets must be finite")
    decision_times = label_available_times = None
    walk_forward_rows: list[dict[str, Any]] = []
    walk_forward_folds: list[dict[str, Any]] = []
    outer_parameter_selections: list[dict[str, Any]] = []
    outer_fold_definitions: list[dict[str, Any]] = []
    walk_forward_status = "SKIPPED_MISSING_TIME_METADATA"
    if {"decision_time", "label_available_at"}.issubset(metadata.columns):
        decision_times = pd.to_datetime(metadata["decision_time"], utc=True, errors="coerce")
        label_available_times = pd.to_datetime(metadata["label_available_at"], utc=True, errors="coerce")
        if decision_times.isna().any() or label_available_times.isna().any():
            raise ValueError("decision_time and label_available_at must be parseable when supplied")
    if {"decision_time", "label_available_at"}.issubset(metadata.columns) and n_train >= 6:
        min_train = max(2, n_train // 2)
        if frozen_split_definition and frozen_split_definition.get("outer_walk_forward_splits"):
            folds = tuple(PurgedFold(
                fold=item["fold"], train_indices=tuple(item["train_row_indices"]),
                validation_indices=tuple(item["validation_row_indices"]),
                purged_indices=tuple(item["purged_row_indices"]),
                embargoed_indices=tuple(item["embargoed_row_indices"]),
                validation_start=item["validation_start"], validation_end=item["validation_end"],
            ) for item in frozen_split_definition["outer_walk_forward_splits"])
        else:
            folds = create_purged_walk_forward_splits(
                decision_times.iloc[:n_train].tolist(), label_available_times.iloc[:n_train].tolist(), n_splits=3,
                min_train_size=min_train, embargo_observations=0)
        for fold in folds:
            fold_train = np.asarray(fold.train_indices, dtype=int)
            fold_valid = np.asarray(fold.validation_indices, dtype=int)
            if nested_tuning:
                selected_parameters, selection_detail = _select_parameters(
                    model, values[fold_train], targets[fold_train],
                    decision_times.iloc[fold_train].tolist(), label_available_times.iloc[fold_train].tolist(),
                    parameter_candidates, row_indices=fold_train,
                )
                outer_parameter_selections.append({"outer_fold": fold.fold, **selection_detail})
            else:
                selected_parameters = parameter_candidates[0]
                outer_parameter_selections.append({"outer_fold": fold.fold, "method": "fixed_parameters",
                                                   "selected": selected_parameters})
            fold_prediction, _, _, _, _ = _fit_predict(
                model, values[fold_train], targets[fold_train], values[fold_valid],
                selected_parameters["alpha"], selected_parameters["l1_ratio"],
                persistence_column=persistence_column)
            fold_actual = targets[fold_valid]
            fold_regime_metrics = _fold_local_regime_metrics(
                values[fold_train, list(x.columns).index(regime_column)] if regime_column else None,
                values[fold_valid, list(x.columns).index(regime_column)] if regime_column else None,
                fold_actual, fold_prediction,
                np.full(len(fold_valid), float(np.mean(targets[fold_train]))),
                feature_name=regime_column,
            )
            fold_rows = [{
                "fold": fold.fold,
                "row_index": int(index),
                "decision_time": decision_times.iloc[index].isoformat(),
                "actual": float(actual),
                "predicted": float(predicted),
            } for index, actual, predicted in zip(fold_valid, fold_actual, fold_prediction)]
            walk_forward_rows.extend(fold_rows)
            walk_forward_folds.append({
                "fold": fold.fold,
                "train_rows": len(fold_train), "validation_rows": len(fold_valid),
                "purged_rows": len(fold.purged_indices), "embargoed_rows": len(fold.embargoed_indices),
                "training_start": decision_times.iloc[fold_train[0]].isoformat(),
                "training_end": decision_times.iloc[fold_train[-1]].isoformat(),
                "validation_start": fold.validation_start, "validation_end": fold.validation_end,
                "selected_alpha": selected_parameters["alpha"],
                "selected_l1_ratio": selected_parameters["l1_ratio"] if model == "elastic_net" else None,
                "volatility_regime_metrics": fold_regime_metrics,
            })
            outer_fold_definitions.append({
                "fold": fold.fold,
                "train_row_indices": list(fold.train_indices),
                "validation_row_indices": list(fold.validation_indices),
                "purged_row_indices": list(fold.purged_indices),
                "embargoed_row_indices": list(fold.embargoed_indices),
            })
        walk_forward_status = "COMPLETED"

    if frozen_split_definition:
        frozen_final = frozen_split_definition["final_development_split"]
        train_indices = np.asarray(frozen_final["train_row_indices"], dtype=int)
        eval_indices = np.asarray(frozen_final["evaluation_row_indices"], dtype=int)
        final_purged_indices = np.asarray(frozen_final["purged_row_indices"], dtype=int)
        purged = len(final_purged_indices)
    else:
        train_indices = np.arange(n_train)
        eval_indices = np.arange(n_train, len(x))
        purged = 0
        final_purged_indices = np.asarray([], dtype=int)
    if not frozen_split_definition and {"decision_time", "label_available_at"}.issubset(metadata.columns):
        decisions = decision_times if decision_times is not None else pd.to_datetime(metadata["decision_time"], utc=True, errors="coerce")
        label_available = label_available_times if label_available_times is not None else pd.to_datetime(metadata["label_available_at"], utc=True, errors="coerce")
        if decisions.isna().any() or label_available.isna().any():
            raise ValueError("decision_time and label_available_at must be parseable when supplied")
        first_eval_decision = decisions.iloc[n_train]
        keep = (label_available.iloc[:n_train] < first_eval_decision).to_numpy()
        purged = int((~keep).sum())
        final_purged_indices = train_indices[~keep]
        train_indices = train_indices[keep]
        if len(train_indices) < 2:
            raise ValueError("purging target overlap leaves fewer than two training rows")
    train_x, eval_x = values[train_indices], values[eval_indices]
    train_y, eval_y = targets[train_indices], targets[eval_indices]
    imputation_values = _fit_medians(train_x)
    if nested_tuning:
        final_parameters, final_selection = _select_parameters(
            model, train_x, train_y,
            decision_times.iloc[train_indices].tolist(), label_available_times.iloc[train_indices].tolist(),
            parameter_candidates, row_indices=train_indices,
        )
    else:
        final_parameters = parameter_candidates[0]
        final_selection = {"method": "fixed_parameters", "selected": final_parameters}
    prediction, center, scale, coef, intercept = _fit_predict(
        model, train_x, train_y, eval_x, final_parameters["alpha"], final_parameters["l1_ratio"],
        persistence_column=persistence_column)
    final_regime_metrics = _fold_local_regime_metrics(
        values[train_indices, list(x.columns).index(regime_column)] if regime_column else None,
        values[eval_indices, list(x.columns).index(regime_column)] if regime_column else None,
        eval_y, prediction, np.full(len(eval_y), float(np.mean(train_y))),
        feature_name=regime_column,
    )
    residual = eval_y - prediction
    mae = float(np.mean(np.abs(residual)))
    rmse = float(np.sqrt(np.mean(residual**2)))
    directional = (None if np.ptp(prediction) == 0 and np.all(prediction == 0)
                   else float(np.mean(np.sign(eval_y) == np.sign(prediction))))
    prevalence = float(max(np.mean(eval_y >= 0), np.mean(eval_y < 0)))
    rank_corr = (
        float(spearmanr(prediction, eval_y).statistic)
        if len(eval_y) > 1 and np.ptp(prediction) > 0 and np.ptp(eval_y) > 0
        else None
    )
    target_overlap_span = _maximum_target_overlap_span(
        metadata["decision_time"], metadata["target_end_time"], start_index=n_train)
    metric_intervals = _block_bootstrap_metric_intervals(
        prediction, eval_y, seed=seed, minimum_block_length=target_overlap_span)
    interval_sensitivity = _block_bootstrap_block_length_sensitivity(
        prediction, eval_y, seed=seed, minimum_block_length=target_overlap_span)
    training_mean_prediction = np.full(len(eval_y), float(np.mean(train_y)))
    paired_mse_improvement = (eval_y - training_mean_prediction) ** 2 - (eval_y - prediction) ** 2
    hac_sensitivity = _hac_mse_improvement_sensitivity(
        paired_mse_improvement, target_overlap_span=target_overlap_span)
    portfolio_scenarios = _illustrative_portfolio_scenarios(
        prediction, eval_y,
        decision_times=metadata["decision_time"].iloc[eval_indices],
        target_end_times=metadata["target_end_time"].iloc[eval_indices],
        fee_bps_grid=fee_scenarios, slippage_bps=slippage_bps)
    split_definition = {
        "schema_version": "1.0.0",
        "dataset_contract_sha256": hashlib.sha256((Path(dataset_dir) / "contract.json").read_bytes()).hexdigest(),
        "policy": {
            "method": "chronological_expanding_walk_forward_and_final_development_evaluation",
            "train_fraction_before_purge": train_fraction,
            "final_split_purge_clock": "label_available_at",
            "final_split_purge_rule": "retain training rows only when label_available_at < first evaluation decision_time",
            "final_split_embargo_observations": 0,
            "outer_walk_forward_folds": 3,
            "fold_purge_clock": "label_available_at",
            "fold_embargo_observations": 0,
            "nested_selection": nested_tuning,
            "nested_selection_rule": "expanding chronological RMSE on inner training rows only" if nested_tuning else None,
        },
        "final_development_split": {
            "train_row_indices": train_indices.tolist(),
            "evaluation_row_indices": eval_indices.tolist(),
            "purged_row_indices": final_purged_indices.tolist(),
            "training_start_time": pd.Timestamp(metadata["decision_time"].iloc[train_indices[0]]).isoformat(),
            "training_end_time": pd.Timestamp(metadata["decision_time"].iloc[train_indices[-1]]).isoformat(),
            "evaluation_start_time": pd.Timestamp(metadata["decision_time"].iloc[eval_indices[0]]).isoformat(),
            "evaluation_end_time": pd.Timestamp(metadata["decision_time"].iloc[eval_indices[-1]]).isoformat(),
        },
        "outer_walk_forward_splits": outer_fold_definitions,
        "nested_parameter_selection": {
            "final_development_training": final_selection.get("fold_definitions", []),
            "outer_folds": [
                {"outer_fold": selection["outer_fold"], "inner_folds": selection.get("fold_definitions", [])}
                for selection in outer_parameter_selections
            ],
        } if nested_tuning else None,
    }
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=False)
    split_path = out / "split_definitions.json"
    split_path.write_text(json.dumps(split_definition, indent=2, sort_keys=True, allow_nan=False) + "\n")
    split_sha256 = hashlib.sha256(split_path.read_bytes()).hexdigest()
    predictions = pd.DataFrame({"actual": eval_y, "predicted": prediction})
    if "decision_time" in metadata:
        predictions.insert(0, "decision_time", metadata["decision_time"].iloc[n_train:].to_numpy())
    predictions.to_csv(out / "predictions.csv", index=False, float_format="%.17g")
    walk_forward_summary: dict[str, Any] = {
        "status": walk_forward_status, "folds": walk_forward_folds,
        "parameter_selection": outer_parameter_selections,
    }
    if walk_forward_rows:
        wf_frame = pd.DataFrame(walk_forward_rows)
        wf_frame.to_csv(out / "walk_forward_predictions.csv", index=False, float_format="%.17g")
        wf_metrics = []
        for fold_id, part in wf_frame.groupby("fold", sort=True):
            actual = part["actual"].to_numpy(dtype=float)
            predicted = part["predicted"].to_numpy(dtype=float)
            wf_metrics.append({
                "fold": int(fold_id), "rows": len(part),
                "mae": float(np.mean(np.abs(actual - predicted))),
                "rmse": float(np.sqrt(np.mean((actual - predicted) ** 2))),
                "directional_accuracy": (None if np.ptp(predicted) == 0 and np.all(predicted == 0)
                                         else float(np.mean(np.sign(actual) == np.sign(predicted)))),
                "spearman_ic": (float(spearmanr(predicted, actual).statistic)
                                if len(actual) > 1 and np.ptp(predicted) > 0 and np.ptp(actual) > 0 else None),
            })
        walk_forward_summary["metrics"] = wf_metrics
        (out / "walk_forward_metrics.json").write_text(
            json.dumps(walk_forward_summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
    metrics = {
        "model": model,
        "rows_train": len(train_indices),
        "rows_evaluation": len(eval_y),
        "rows_purged_for_label_overlap": purged,
        "mae": mae,
        "rmse": rmse,
        "directional_accuracy": directional,
        "directional_prevalence_baseline": prevalence,
        "mae_moving_block_bootstrap_95pct": metric_intervals["mae"],
        "rmse_moving_block_bootstrap_95pct": metric_intervals["rmse"],
        "directional_accuracy_moving_block_bootstrap_95pct": metric_intervals["directional_accuracy"],
        "spearman_ic": rank_corr,
        "volatility_regime_metrics": final_regime_metrics,
        "spearman_ic_block_bootstrap_95pct": metric_intervals["spearman_ic"],
        "uncertainty_block_length_sensitivity": interval_sensitivity,
        "hac_mse_improvement_sensitivity": hac_sensitivity,
        "uncertainty_method": {
            "method": "non-circular moving-block percentile bootstrap",
            "scope": "evaluation segment only",
            "requested_replicates": 500,
            "block_length_observations": min(len(eval_y), max(
                2, int(round(len(eval_y) ** (1 / 3))), target_overlap_span)) if len(eval_y) >= 8 else None,
            "minimum_block_length_from_target_overlap": target_overlap_span,
            "seed": seed,
            "limitation": "Illustrative dependence-aware uncertainty only; small-sample percentile bounds are not validated OOS inference.",
        },
        "evaluation_start_row": n_train,
        "training_start_row": int(train_indices[0]),
        "training_end_row_exclusive": int(train_indices[-1] + 1),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True, allow_nan=False) + "\n")
    (out / "illustrative_portfolio.json").write_text(
        json.dumps(portfolio_scenarios, indent=2, sort_keys=True, allow_nan=False) + "\n")
    portfolio_rows = pd.DataFrame(portfolio_scenarios["observations"])
    portfolio_rows.insert(0, "dataset_row_index", eval_indices)
    if "decision_time" in metadata and "decision_time" not in portfolio_rows:
        portfolio_rows.insert(1, "decision_time", metadata["decision_time"].iloc[eval_indices].to_numpy())
    portfolio_rows.to_csv(out / "illustrative_portfolio.csv", index=False, float_format="%.17g")
    model_card = {
        "model": model,
        "mode": mode,
        "status": "RESEARCH_SANDBOX" if mode == "engineering_demo" else "VERIFIED_PIT_TRAINING",
        "research_classification": research_classification,
        "warning": "NOT VALIDATED / NOT FOR TRADING" if mode == "engineering_demo" else None,
        "dataset_contract_sha256": hashlib.sha256((Path(dataset_dir) / "contract.json").read_bytes()).hexdigest(),
        "feature_columns": list(x.columns),
        "persistence_feature": "log_return_1" if model == "persistence" else None,
        "train_fraction": train_fraction,
        "alpha": alpha,
        "selected_alpha": final_parameters["alpha"] if model in {"ridge", "elastic_net"} else None,
        "l1_ratio": final_parameters["l1_ratio"] if model == "elastic_net" else None,
        "alpha_grid": candidate_alphas if alpha_grid is not None else None,
        "l1_ratio_grid": candidate_l1_ratios if l1_ratio_grid is not None else None,
        "parameter_selection": {
            "method": "nested_expanding_walk_forward_rmse" if nested_tuning else "fixed_parameters",
            "outer_folds": outer_parameter_selections,
            "final_development_selection": final_selection,
            "selection_data_boundary": "development training rows only; final evaluation segment excluded",
        },
        "preprocessing": ("training-fold median imputation and standardization fit on chronological training rows only"
                          if model in {"ridge", "elastic_net"} else
                          "training-fold median imputation only"),
        "imputation_values": imputation_values.tolist(),
        "scaler_mean": center.tolist(),
        "scaler_scale": scale.tolist(),
        "coefficients_standardized": coef.tolist(),
        "intercept": intercept,
        "metrics": metrics,
        "illustrative_portfolio": portfolio_scenarios,
        "walk_forward_evaluation": walk_forward_summary,
        "inference_artifact": "model_artifact.json",
        "split_definition": {"path": split_path.name, "sha256": split_sha256},
    }
    inference_artifact = {
        "schema_version": "1.1.0",
        "model": model,
        "feature_columns": list(x.columns),
        "persistence_feature": "log_return_1" if model == "persistence" else None,
        "preprocessing": model_card["preprocessing"],
        "scaler_mean": center.tolist(),
        "scaler_scale": scale.tolist(),
        "imputation_values": imputation_values.tolist(),
        "coefficients_standardized": coef.tolist(),
        "intercept": intercept,
        "selected_alpha": final_parameters["alpha"] if model in {"ridge", "elastic_net"} else None,
        "selected_l1_ratio": final_parameters["l1_ratio"] if model == "elastic_net" else None,
        "dataset_contract_sha256": model_card["dataset_contract_sha256"],
        "status": model_card["status"],
        "research_classification": research_classification,
        "warning": model_card["warning"],
    }
    (out / "model_artifact.json").write_text(
        json.dumps(inference_artifact, indent=2, sort_keys=True, allow_nan=False) + "\n")
    (out / "model_card.json").write_text(json.dumps(model_card, indent=2, sort_keys=True, allow_nan=False) + "\n")
    (out / "parameter_selection.json").write_text(
        json.dumps(model_card["parameter_selection"], indent=2, sort_keys=True, allow_nan=False) + "\n")
    checksums = {}
    for path in sorted(item for item in out.iterdir() if item.is_file()):
        if path.name == "manifest.json":
            continue
        checksums[path.name] = {
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    (out / "manifest.json").write_text(json.dumps({
        "status": model_card["status"],
        "research_classification": research_classification,
        "warning": model_card["warning"],
        "dataset_contract_sha256": model_card["dataset_contract_sha256"],
        "artifacts": checksums,
    }, indent=2, sort_keys=True) + "\n")
    return model_card


def _train_exploratory_unverified(dataset_dir: str | Path, output_dir: str | Path, *,
                                  model: str, train_fraction: float | None,
                                  alpha: float, l1_ratio: float,
                                  seed: int = 2718) -> dict[str, Any]:
    """Fit a baseline on row order only, never treating observation labels as clocks."""
    x, y, metadata, contract = load_dataset(dataset_dir, mode="exploratory_unverified")
    if (contract.get("status") != "EXPLORATORY_ONLY"
            or contract.get("temporal_semantics", {}).get("predictive_eligibility") != "BLOCKED_PIT"):
        raise PermissionError("exploratory_unverified training requires an explicitly PIT-blocked exploratory contract")
    research_classification = contract.get("research_classification")
    if research_classification != "UNVERIFIED_EXPLORATORY_REAL":
        raise PermissionError("exploratory training requires contract classification UNVERIFIED_EXPLORATORY_REAL")
    split_ref = contract["development_split"]
    split = json.loads((Path(dataset_dir) / split_ref["path"]).read_text(encoding="utf-8"))
    frozen_fraction = float(split["train_fraction_before_horizon_purge"])
    if train_fraction is not None and not np.isclose(train_fraction, frozen_fraction, rtol=0, atol=1e-12):
        raise ValueError("train_fraction differs from the immutable dataset development split")
    final = split["final_development_split"]
    train_indices = np.asarray(final["train_row_indices"], dtype=int)
    eval_indices = np.asarray(final["evaluation_row_indices"], dtype=int)
    values, targets = x.to_numpy(dtype=float), y.to_numpy(dtype=float)
    if np.isinf(values).any() or not np.isfinite(targets).all():
        raise ValueError("exploratory features may contain NaN but not infinity; targets must be finite")
    persistence_column = list(x.columns).index("log_return_1") if model == "persistence" and "log_return_1" in x else None
    if model == "persistence" and persistence_column is None:
        raise ValueError("persistence baseline requires the log_return_1 feature")
    train_x, eval_x = values[train_indices], values[eval_indices]
    train_y, eval_y = targets[train_indices], targets[eval_indices]
    prediction, center, scale, coef, intercept = _fit_predict(
        model, train_x, train_y, eval_x, alpha, l1_ratio, persistence_column=persistence_column)
    imputation_values = _fit_medians(train_x)
    walk_forward_rows = []
    walk_forward_metrics = []
    for fold in split["outer_walk_forward_splits"]:
        fold_train = np.asarray(fold["train_row_indices"], dtype=int)
        fold_valid = np.asarray(fold["validation_row_indices"], dtype=int)
        fold_prediction, _, _, _, _ = _fit_predict(
            model, values[fold_train], targets[fold_train], values[fold_valid], alpha, l1_ratio,
            persistence_column=persistence_column)
        fold_actual = targets[fold_valid]
        fold_errors = fold_actual - fold_prediction
        walk_forward_metrics.append({
            "fold": fold["fold"], "rows": len(fold_valid),
            "mae": float(np.mean(np.abs(fold_errors))),
            "rmse": float(np.sqrt(np.mean(fold_errors ** 2))),
            "temporal_basis": "row_order_only_unverified_observation_labels",
        })
        walk_forward_rows.extend({
            "fold": fold["fold"], "row_index": int(index),
            "observation_date_label": metadata["observation_date"].iloc[index],
            "actual": float(actual), "predicted": float(predicted),
        } for index, actual, predicted in zip(fold_valid, fold_actual, fold_prediction))
    residual = eval_y - prediction
    metric_intervals = _block_bootstrap_metric_intervals(
        prediction, eval_y, seed=seed,
        minimum_block_length=int(split["target_horizon_observations"]))
    interval_sensitivity = _block_bootstrap_block_length_sensitivity(
        prediction, eval_y, seed=seed,
        minimum_block_length=int(split["target_horizon_observations"]))
    directional = (None if np.ptp(prediction) == 0 and np.all(prediction == 0)
                   else float(np.mean(np.sign(eval_y) == np.sign(prediction))))
    metrics = {
        "status": "EXPLORATORY_ONLY_UNVERIFIED_TIMING",
        "research_classification": research_classification,
        "model": model,
        "rows_train": len(train_indices), "rows_evaluation": len(eval_indices),
        "rows_purged_by_target_horizon": len(final["purged_row_indices"]),
        "mae": float(np.mean(np.abs(residual))), "rmse": float(np.sqrt(np.mean(residual ** 2))),
        "directional_accuracy": directional,
        "target_horizon_observations": split["target_horizon_observations"],
        "temporal_basis": "row_order_only_unverified_observation_labels",
        "trading_metrics": "NOT_COMPUTED_NO_VERIFIED_DECISION_OR_EXECUTION_CLOCKS",
        "performance_claim": "PROHIBITED_EXPLORATORY_DIAGNOSTIC_ONLY",
        "moving_block_bootstrap_95pct": metric_intervals,
        "block_length_sensitivity": interval_sensitivity,
        "bootstrap_seed": seed,
        "walk_forward_folds": len(walk_forward_metrics),
    }
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=False)
    run_split = {
        "schema_version": "1.0.0", "dataset_contract_sha256": hashlib.sha256(
            (Path(dataset_dir) / "contract.json").read_bytes()).hexdigest(),
        "temporal_basis": split["temporal_basis"], "source_split_sha256": split_ref["sha256"],
        "policy": split["purge_rule"], "final_development_split": final,
        "outer_walk_forward_splits": split["outer_walk_forward_splits"],
        "decision_time": None, "pit_status": "BLOCKED_PIT",
    }
    split_path = out / "split_definitions.json"
    split_path.write_text(json.dumps(run_split, indent=2, sort_keys=True, allow_nan=False) + "\n")
    predictions = pd.DataFrame({"actual": eval_y, "predicted": prediction,
                                "observation_date_label": metadata["observation_date"].iloc[eval_indices].to_numpy(),
                                "timing_status": metadata["timing_status"].iloc[eval_indices].to_numpy()})
    predictions.to_csv(out / "predictions.csv", index=False, float_format="%.17g")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True, allow_nan=False) + "\n")
    if walk_forward_rows:
        pd.DataFrame(walk_forward_rows).to_csv(out / "walk_forward_predictions.csv", index=False,
                                               float_format="%.17g")
        (out / "walk_forward_metrics.json").write_text(json.dumps({
            "status": "EXPLORATORY_ONLY_UNVERIFIED_TIMING",
            "research_classification": research_classification, "folds": walk_forward_metrics,
            "selection_use": "PROHIBITED; fixed alpha only",
        }, indent=2, sort_keys=True, allow_nan=False) + "\n")
    warning = "UNVERIFIED_EXPLORATORY_REAL / NOT VALIDATED / NOT FOR TRADING"
    contract_sha = hashlib.sha256((Path(dataset_dir) / "contract.json").read_bytes()).hexdigest()
    artifact = {
        "schema_version": "1.1.0", "model": model, "feature_columns": list(x.columns),
        "persistence_feature": "log_return_1" if model == "persistence" else None,
        "preprocessing": "median imputation and standardization fit on development training rows only",
        "imputation_values": imputation_values.tolist(), "scaler_mean": center.tolist(),
        "scaler_scale": scale.tolist(), "coefficients_standardized": coef.tolist(),
        "intercept": intercept, "dataset_contract_sha256": contract_sha,
        "status": "EXPLORATORY_UNVERIFIED", "warning": warning,
        "research_classification": research_classification,
        "temporal_semantics": "observation date is not decision time; row order only",
    }
    artifact_path = out / "model_artifact.json"
    artifact_path.write_text(json.dumps(artifact, indent=2, sort_keys=True, allow_nan=False) + "\n")
    split_hash = hashlib.sha256(split_path.read_bytes()).hexdigest()
    model_card = {
        "model": model, "mode": "exploratory_unverified", "status": "EXPLORATORY_UNVERIFIED",
        "research_classification": research_classification,
        "warning": warning, "source_status": "UNVERIFIED", "pit_status": "BLOCKED_PIT",
        "dataset_contract_sha256": contract_sha, "feature_columns": list(x.columns),
        "train_fraction": frozen_fraction, "target_horizon_observations": split["target_horizon_observations"],
        "validation_method": "fixed-parameter expanding row-order folds; labels/times unverified",
        "imputation_values": imputation_values.tolist(), "scaler_mean": center.tolist(),
        "scaler_scale": scale.tolist(), "coefficients_standardized": coef.tolist(),
        "intercept": intercept, "metrics": metrics,
        "split_definition": {"path": split_path.name, "sha256": split_hash},
        "inference_artifact": artifact_path.name,
        "limitations": ["observation labels are not verified decision times",
                        "feature availability and bar completion are unknown",
                        "metrics cannot establish PIT validity, predictive skill, or trading performance"],
    }
    (out / "model_card.json").write_text(json.dumps(model_card, indent=2, sort_keys=True, allow_nan=False) + "\n")
    checksums = {path.name: {"bytes": path.stat().st_size,
                             "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                 for path in sorted(out.iterdir()) if path.is_file() and path.name != "manifest.json"}
    (out / "manifest.json").write_text(json.dumps({"status": model_card["status"],
        "research_classification": research_classification, "warning": warning,
        "dataset_contract_sha256": contract_sha, "artifacts": checksums}, indent=2, sort_keys=True) + "\n")
    return model_card


def predict_with_artifact(artifact: str | Path | dict[str, Any], features: pd.DataFrame) -> np.ndarray:
    """Apply a saved linear baseline to an exactly ordered feature frame."""
    if isinstance(artifact, (str, Path)):
        artifact = json.loads(Path(artifact).read_text())
    if not isinstance(artifact, dict) or artifact.get("schema_version") not in {"1.0.0", "1.1.0"}:
        raise ValueError("unsupported or malformed model artifact")
    columns = artifact.get("feature_columns")
    if not isinstance(columns, list) or list(features.columns) != columns:
        raise ValueError("feature columns and order must exactly match the model artifact")
    if artifact.get("model") not in {"zero", "persistence", "ridge", "elastic_net"}:
        raise ValueError("model artifact has an unsupported estimator")
    values = features.to_numpy(dtype=float)
    center = np.asarray(artifact.get("scaler_mean"), dtype=float)
    scale = np.asarray(artifact.get("scaler_scale"), dtype=float)
    coef = np.asarray(artifact.get("coefficients_standardized"), dtype=float)
    intercept = float(artifact.get("intercept"))
    if (values.ndim != 2 or values.shape[1] != len(columns) or np.isinf(values).any()
            or center.shape != (len(columns),) or scale.shape != (len(columns),)
            or coef.shape != (len(columns),) or not np.isfinite(center).all()
            or not np.isfinite(scale).all() or np.any(scale <= 0) or not np.isfinite(coef).all()
            or not np.isfinite(intercept)):
        raise ValueError("model artifact or feature values are invalid")
    if artifact["schema_version"] == "1.1.0":
        imputation_values = np.asarray(artifact.get("imputation_values"), dtype=float)
        if imputation_values.shape != (len(columns),) or not np.isfinite(imputation_values).all():
            raise ValueError("model artifact imputation values are invalid")
        values = _apply_medians(values, imputation_values)
    elif not np.isfinite(values).all():
        raise ValueError("legacy model artifacts require finite feature values")
    if artifact["model"] == "zero":
        return np.zeros(len(features), dtype=float)
    return ((values - center) / scale) @ coef + intercept


def _validated_grid(values: Sequence[float] | None, *, fallback: float, name: str,
                    lower: float, upper: float | None = None) -> list[float]:
    supplied = [fallback] if values is None else list(values)
    if not supplied:
        raise ValueError(f"{name}_grid must contain at least one value")
    try:
        grid = [float(value) for value in supplied]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name}_grid values must be numeric") from exc
    if any(not np.isfinite(value) or value < lower or (upper is not None and value > upper) for value in grid):
        bounds = f"in [{lower}, {upper}]" if upper is not None else f">= {lower}"
        raise ValueError(f"{name}_grid values must be {bounds}")
    if len(grid) != len(set(grid)):
        raise ValueError(f"{name}_grid must not contain duplicates")
    return grid


def _fit_medians(train_x: np.ndarray) -> np.ndarray:
    """Fit a deterministic median imputer on one training partition only."""
    if train_x.ndim != 2 or not len(train_x) or np.isinf(train_x).any():
        raise ValueError("training features must be a non-empty matrix without infinity")
    if np.isnan(train_x).all(axis=0).any():
        raise ValueError("cannot impute a feature that is entirely missing in a training fold")
    medians = np.nanmedian(train_x, axis=0)
    if not np.isfinite(medians).all():
        raise ValueError("training-fold feature medians must be finite")
    return medians


def _apply_medians(values: np.ndarray, medians: np.ndarray) -> np.ndarray:
    if values.ndim != 2 or values.shape[1] != len(medians) or np.isinf(values).any():
        raise ValueError("feature matrix is incompatible with fitted training medians")
    return np.where(np.isnan(values), medians, values)


def _select_parameters(
    model: str,
    train_x: np.ndarray,
    train_y: np.ndarray,
    decision_times: Sequence[object],
    label_available_times: Sequence[object],
    candidates: Sequence[dict[str, float]],
    *, row_indices: Sequence[int] | None = None,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Select regularization settings using purged inner folds only."""
    n_rows = len(train_y)
    min_train_size = max(2, n_rows // 2)
    remaining = n_rows - min_train_size
    if remaining < 1:
        raise ValueError("nested selection needs an inner validation block")
    inner_folds = create_purged_walk_forward_splits(
        decision_times, label_available_times,
        n_splits=min(3, remaining), min_train_size=min_train_size, embargo_observations=0,
    )
    row_map = np.asarray(row_indices if row_indices is not None else np.arange(n_rows), dtype=int)
    if row_map.shape != (n_rows,):
        raise ValueError("row_indices must align with nested training rows")
    trial_reports: list[dict[str, Any]] = []
    fold_definitions = [{
        "fold": fold.fold,
        "train_row_indices": row_map[np.asarray(fold.train_indices, dtype=int)].tolist(),
        "validation_row_indices": row_map[np.asarray(fold.validation_indices, dtype=int)].tolist(),
        "purged_row_indices": row_map[np.asarray(fold.purged_indices, dtype=int)].tolist(),
        "embargoed_row_indices": row_map[np.asarray(fold.embargoed_indices, dtype=int)].tolist(),
    } for fold in inner_folds]
    for candidate_index, candidate in enumerate(candidates):
        squared_error = 0.0
        validation_rows = 0
        fold_reports = []
        failure = None
        for fold in inner_folds:
            fit_indices = np.asarray(fold.train_indices, dtype=int)
            validation_indices = np.asarray(fold.validation_indices, dtype=int)
            try:
                prediction, _, _, _, _ = _fit_predict(
                    model, train_x[fit_indices], train_y[fit_indices], train_x[validation_indices],
                    candidate["alpha"], candidate["l1_ratio"],
                )
            except (np.linalg.LinAlgError, ValueError, FloatingPointError) as exc:
                failure = f"{type(exc).__name__}: {exc}"
                break
            errors = train_y[validation_indices] - prediction
            fold_sse = float(errors @ errors)
            squared_error += fold_sse
            validation_rows += len(errors)
            fold_reports.append({
                "fold": fold.fold,
                "train_rows": len(fit_indices), "validation_rows": len(validation_indices),
                "purged_rows": len(fold.purged_indices), "embargoed_rows": len(fold.embargoed_indices),
                "train_row_indices": row_map[fit_indices].tolist(),
                "validation_row_indices": row_map[validation_indices].tolist(),
                "purged_row_indices": row_map[np.asarray(fold.purged_indices, dtype=int)].tolist(),
                "embargoed_row_indices": row_map[np.asarray(fold.embargoed_indices, dtype=int)].tolist(),
                "validation_start": fold.validation_start, "validation_end": fold.validation_end,
                "rmse": float(np.sqrt(np.mean(errors ** 2))),
            })
        rmse = float(np.sqrt(squared_error / validation_rows)) if validation_rows and failure is None else None
        trial_reports.append({
            "candidate_index": candidate_index,
            "parameters": candidate,
            "pooled_inner_rmse": rmse,
            "validation_rows": validation_rows,
            "folds": fold_reports,
            "failure": failure,
        })
    viable = [trial for trial in trial_reports if trial["pooled_inner_rmse"] is not None]
    if not viable:
        raise ValueError("all nested parameter candidates failed inner validation")
    selected_trial = min(viable, key=lambda trial: (trial["pooled_inner_rmse"], trial["candidate_index"]))
    return selected_trial["parameters"], {
        "method": "nested_expanding_walk_forward_rmse",
        "selected": selected_trial["parameters"],
        "selected_candidate_index": selected_trial["candidate_index"],
        "fold_definitions": fold_definitions,
        "trials": trial_reports,
        "inner_fold_count": len(inner_folds),
        "training_rows": n_rows,
    }


def _illustrative_portfolio_scenarios(
    prediction: np.ndarray,
    actual_log_return: np.ndarray,
    *,
    decision_times: Sequence[object],
    target_end_times: Sequence[object],
    fee_bps_grid: Sequence[float],
    slippage_bps: float,
) -> dict[str, Any]:
    """Report non-overlapping one-position cost sensitivity, never a backtest."""
    signals = np.sign(np.asarray(prediction, dtype=float))
    realized = np.asarray(actual_log_return, dtype=float)
    decisions = pd.to_datetime(pd.Series(decision_times), utc=True, errors="coerce")
    ends = pd.to_datetime(pd.Series(target_end_times), utc=True, errors="coerce")
    if (len(signals) != len(realized) or len(signals) != len(decisions) or len(signals) != len(ends)
            or not np.isfinite(signals).all() or not np.isfinite(realized).all()
            or decisions.isna().any() or ends.isna().any() or not decisions.is_monotonic_increasing
            or (ends < decisions).any()):
        raise ValueError("illustrative portfolio inputs must be finite and aligned")
    if decisions.duplicated().any():
        raise ValueError("illustrative portfolio decision times must be unique")

    observations = []
    trades = []
    active_position = 0.0
    active_until: pd.Timestamp | None = None
    exposure_seconds = 0.0
    total_turnover = 0.0
    gross_total = 0.0
    position_changes = 0
    skipped_overlaps = 0
    accepted_positions = []
    for row_index, (signal, actual, decision, target_end) in enumerate(
            zip(signals, realized, decisions, ends)):
        row_turnover = 0.0
        accepted = False
        skip_reason = None
        held_position = active_position
        if active_position != 0 and active_until is not None and decision < active_until:
            skipped_overlaps += int(signal != 0)
            skip_reason = "prior_target_interval_still_active" if signal != 0 else None
        else:
            if active_position != 0 and active_until is not None and decision > active_until:
                row_turnover += abs(active_position)
                active_position = 0.0
                active_until = None
            row_turnover += abs(float(signal) - active_position)
            if signal != 0:
                accepted = True
                active_position = float(signal)
                active_until = target_end
                accepted_positions.append(float(signal))
                trade_gross = float(signal * actual)
                duration = max(0.0, (target_end - decision).total_seconds())
                exposure_seconds += duration
                gross_total += trade_gross
                trades.append({
                    "evaluation_row": row_index,
                    "decision_time": decision.isoformat(),
                    "target_end_time": target_end.isoformat(),
                    "position": float(signal),
                    "actual_target_log_return": float(actual),
                    "gross_strategy_log_return": trade_gross,
                })
            else:
                active_position = 0.0
                active_until = None
        total_turnover += row_turnover
        position_changes += int(row_turnover > 0)
        observations.append({
            "evaluation_row": row_index,
            "decision_time": decision.isoformat(),
            "target_end_time": target_end.isoformat(),
            "predicted_log_return": float(prediction[row_index]),
            "actual_log_return": float(actual),
            "position": float(signal) if accepted else 0.0,
            "held_position_before_decision": float(held_position),
            "trade_accepted": accepted,
            "skip_reason": skip_reason,
            "unit_notional_turnover": float(row_turnover),
            "gross_strategy_log_return": float(signal * actual) if accepted else 0.0,
        })

    if active_position != 0 and observations:
        exit_turnover = abs(active_position)
        total_turnover += exit_turnover
        position_changes += 1
        observations[-1]["unit_notional_turnover"] += exit_turnover
        observations[-1]["terminal_close_turnover"] = float(exit_turnover)
        observations[-1]["terminal_close_time"] = active_until.isoformat() if active_until is not None else None
        active_position = 0.0
    else:
        for row in observations:
            row["terminal_close_turnover"] = 0.0
            row["terminal_close_time"] = None

    for row in observations:
        for fee_bps in fee_bps_grid:
            fee_key = f"net_log_return_fee_{float(fee_bps):g}bps"
            row[fee_key] = float(row["gross_strategy_log_return"] - row["unit_notional_turnover"]
                                 * (float(fee_bps) + slippage_bps) / 10_000)

    evaluation_start = decisions.iloc[0] if len(decisions) else None
    accepted_ends = [pd.Timestamp(trade["target_end_time"]) for trade in trades]
    evaluation_end = max([*accepted_ends, decisions.iloc[-1]]) if len(decisions) else None
    evaluation_seconds = ((evaluation_end - evaluation_start).total_seconds()
                          if evaluation_start is not None and evaluation_end is not None else 0.0)
    time_in_market_fraction = (min(1.0, exposure_seconds / evaluation_seconds)
                               if evaluation_seconds > 0 else 0.0)
    scenarios = []
    for fee_bps in fee_bps_grid:
        fee_cost = total_turnover * float(fee_bps) / 10_000
        slippage_cost = total_turnover * slippage_bps / 10_000
        net_log_return = gross_total - fee_cost - slippage_cost
        cumulative_return = float(np.expm1(net_log_return)) if abs(net_log_return) < 700 else None
        scenarios.append({
            "fee_bps_per_unit_turnover": float(fee_bps),
            "slippage_bps_per_unit_turnover": float(slippage_bps),
            "gross_cumulative_log_return": gross_total,
            "fee_cost_log_approximation": fee_cost,
            "slippage_cost_log_approximation": slippage_cost,
            "net_cumulative_log_return": net_log_return,
            "cumulative_net_return_approximation": cumulative_return,
            "total_unit_notional_turnover": total_turnover,
            "position_changes": position_changes,
            "trade_count": len(trades),
            "skipped_overlapping_signals": skipped_overlaps,
            "time_in_market_fraction_approximation": time_in_market_fraction,
            "long_fraction_of_trades": (float(np.mean(np.asarray(accepted_positions) > 0))
                                         if accepted_positions else 0.0),
            "short_fraction_of_trades": (float(np.mean(np.asarray(accepted_positions) < 0))
                                          if accepted_positions else 0.0),
        })
    return {
        "status": "ILLUSTRATIVE_ONLY_NOT_A_BACKTEST",
        "position_rule": "at most one unit-notional trade; accept sign(predicted forward return) only while flat; no signal threshold",
        "overlap_rule": "skip any signal whose decision time occurs before the active target_end_time; accepted target-return intervals do not overlap",
        "turnover_rule": "absolute exposure change at accepted entries, flips, exits, and terminal close; matching adjacent signals at a shared endpoint roll without extra turnover",
        "cost_rule": "fee and slippage bps multiplied by unit-notional turnover, subtracted as a log-return approximation",
        "assumptions": [
            "positions are assumed executable at the decision price, which is not established by this dataset",
            "non-overlapping target returns are treated as sequential unit-notional log returns; financing and reinvestment mechanics are simplified",
            "spread, market impact, funding, borrow, margin, capacity, and execution delay are omitted",
            "fee and slippage values are illustrative and have not been externally calibrated",
        ],
        "scenarios": scenarios,
        "observations": observations,
        "trades": trades,
        "trading_ready": False,
    }


def _fit_predict(model: str, train_x: np.ndarray, train_y: np.ndarray,
                 predict_x: np.ndarray, alpha: float,
                 l1_ratio: float = 0.5, *,
                 persistence_column: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit one baseline; every learned transform uses only its training rows."""
    medians = _fit_medians(train_x)
    train_x = _apply_medians(train_x, medians)
    predict_x = _apply_medians(predict_x, medians)
    if model == "zero":
        center, scale = np.zeros(train_x.shape[1]), np.ones(train_x.shape[1])
        coef, intercept = np.zeros(train_x.shape[1]), 0.0
        prediction = np.zeros(len(predict_x))
    elif model == "persistence":
        if persistence_column is None or not 0 <= persistence_column < train_x.shape[1]:
            raise ValueError("persistence baseline requires the log_return_1 feature column")
        center, scale = np.zeros(train_x.shape[1]), np.ones(train_x.shape[1])
        coef, intercept = np.zeros(train_x.shape[1]), 0.0
        coef[persistence_column] = 1.0
        prediction = predict_x[:, persistence_column].copy()
    elif model == "ridge":
        center = train_x.mean(axis=0)
        scale = train_x.std(axis=0)
        scale[scale == 0] = 1.0
        z_train = (train_x - center) / scale
        z_predict = (predict_x - center) / scale
        y_center = float(train_y.mean())
        gram = z_train.T @ z_train + alpha * np.eye(z_train.shape[1])
        coef = np.linalg.solve(gram, z_train.T @ (train_y - y_center))
        intercept = y_center
        prediction = z_predict @ coef + intercept
    else:
        center = train_x.mean(axis=0)
        scale = train_x.std(axis=0)
        scale[scale == 0] = 1.0
        z_train = (train_x - center) / scale
        z_predict = (predict_x - center) / scale
        y_center = float(train_y.mean())
        y_residual = train_y - y_center
        coef = np.zeros(z_train.shape[1], dtype=float)
        residual = y_residual.copy()
        n_rows = max(1, len(y_residual))
        l1_penalty = alpha * l1_ratio
        l2_penalty = alpha * (1 - l1_ratio)
        for _ in range(10000):
            largest_change = 0.0
            for column in range(z_train.shape[1]):
                values = z_train[:, column]
                previous = coef[column]
                partial = residual + values * previous
                covariance = float(values @ partial) / n_rows
                norm = float(values @ values) / n_rows
                thresholded = np.sign(covariance) * max(abs(covariance) - l1_penalty, 0.0)
                updated = thresholded / (norm + l2_penalty) if norm + l2_penalty > 0 else 0.0
                coef[column] = updated
                residual += values * (previous - updated)
                largest_change = max(largest_change, abs(updated - previous))
            if largest_change <= 1e-10:
                break
        intercept = y_center
        prediction = z_predict @ coef + intercept
    return prediction, center, scale, coef, float(intercept)


def _block_bootstrap_metric_intervals(prediction: np.ndarray, actual: np.ndarray,
                                      *, replicates: int = 500, seed: int = 2718,
                                      minimum_block_length: int = 1,
                                      block_length: int | None = None) -> dict[str, list[float] | None]:
    """Return deterministic dependence-aware intervals for evaluation metrics."""
    names = ("mae", "rmse", "directional_accuracy", "spearman_ic")
    if (len(prediction) != len(actual) or not np.isfinite(prediction).all()
            or not np.isfinite(actual).all() or replicates < 1 or minimum_block_length < 1):
        raise ValueError("bootstrap inputs must be finite and aligned, with positive replicates")
    if len(prediction) < 8:
        return {name: None for name in names}
    if block_length is not None and block_length < minimum_block_length:
        raise ValueError("block_length cannot be shorter than the target-overlap minimum")
    block = min(len(actual), block_length if block_length is not None else
                max(2, int(round(len(actual) ** (1 / 3))), minimum_block_length))
    if block >= len(actual):
        return {name: None for name in names}
    starts = np.arange(max(1, len(actual) - block + 1))
    rng = np.random.default_rng(seed)
    estimates: dict[str, list[float]] = {name: [] for name in names}
    blocks_needed = int(np.ceil(len(actual) / block))
    for _ in range(replicates):
        selected = np.concatenate([
            np.arange(start, min(start + block, len(actual)))
            for start in rng.choice(starts, size=blocks_needed, replace=True)
        ])[:len(actual)]
        errors = actual[selected] - prediction[selected]
        estimates["mae"].append(float(np.mean(np.abs(errors))))
        estimates["rmse"].append(float(np.sqrt(np.mean(errors**2))))
        if not (np.ptp(prediction) == 0 and np.all(prediction == 0)):
            estimates["directional_accuracy"].append(
                float(np.mean(np.sign(actual[selected]) == np.sign(prediction[selected]))))
        if np.ptp(prediction[selected]) > 0 and np.ptp(actual[selected]) > 0:
            estimate = spearmanr(prediction[selected], actual[selected]).statistic
            if np.isfinite(estimate):
                estimates["spearman_ic"].append(float(estimate))
    return {
        name: ([float(value) for value in np.quantile(values, [0.025, 0.975])] if values else None)
        for name, values in estimates.items()
    }


def _fold_local_regime_metrics(
    train_state_feature: np.ndarray | None, validation_state_feature: np.ndarray | None,
    actual: np.ndarray, prediction: np.ndarray, baseline_prediction: np.ndarray,
    *, feature_name: str | None, quantile: float = 0.75, minimum_training_rows: int = 30,
) -> dict[str, Any]:
    """Evaluate conditional errors using a state threshold fit only on training rows."""
    if train_state_feature is None or validation_state_feature is None or feature_name is None:
        return {"status": "skipped", "reason": "no registered volatility state feature in dataset"}
    train_state = np.asarray(train_state_feature, dtype=float)
    validation_state = np.asarray(validation_state_feature, dtype=float)
    actual = np.asarray(actual, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    baseline_prediction = np.asarray(baseline_prediction, dtype=float)
    if (len(train_state) < minimum_training_rows or len(validation_state) != len(actual)
            or len(prediction) != len(actual) or len(baseline_prediction) != len(actual)
            or not all(np.isfinite(values).all() for values in
                       (train_state, validation_state, actual, prediction, baseline_prediction))):
        return {"status": "skipped", "reason": "insufficient or invalid fold-local regime inputs",
                "minimum_training_rows": minimum_training_rows}
    threshold = float(np.quantile(train_state, quantile))
    high = validation_state > threshold
    states: dict[str, Any] = {}
    for name, mask in (("low_or_normal", ~high), ("high_volatility", high)):
        count = int(mask.sum())
        model_rmse = float(np.sqrt(np.mean((actual[mask] - prediction[mask]) ** 2))) if count else None
        baseline_rmse = float(np.sqrt(np.mean((actual[mask] - baseline_prediction[mask]) ** 2))) if count else None
        states[name] = {
            "validation_rows": count,
            "model_rmse": model_rmse,
            "training_mean_baseline_rmse": baseline_rmse,
            "improvement_vs_training_mean_baseline": (baseline_rmse - model_rmse
                                                       if count else None),
        }
    return {
        "status": "completed",
        "threshold_feature": feature_name,
        "threshold_quantile": quantile,
        "threshold_value_from_training_only": threshold,
        "state_rule": "high_volatility when validation feature exceeds its training-segment 75th percentile",
        "states": states,
        "interpretation": "Exploratory conditional diagnostics; the threshold is refit independently inside each training segment.",
    }


def _block_bootstrap_block_length_sensitivity(
    prediction: np.ndarray, actual: np.ndarray, *, replicates: int = 500,
    seed: int = 2718, minimum_block_length: int = 1,
) -> dict[str, Any]:
    """Show interval sensitivity across predeclared dependence block lengths."""
    n_rows = len(actual)
    if n_rows < 8:
        return {"status": "insufficient_rows", "scenarios": []}
    base = max(2, int(round(n_rows ** (1 / 3))), minimum_block_length)
    candidates = sorted({minimum_block_length, base, max(base, int(np.ceil(np.sqrt(n_rows)))),
                         max(base, 2 * base)})
    lengths = [length for length in candidates if length < n_rows]
    if not lengths:
        return {"status": "insufficient_independent_blocks", "scenarios": []}
    scenarios = [{
        "block_length_observations": length,
        "intervals_95pct": _block_bootstrap_metric_intervals(
            prediction, actual, replicates=replicates, seed=seed,
            minimum_block_length=minimum_block_length, block_length=length),
    } for length in lengths]
    return {
        "status": "illustrative_sensitivity",
        "minimum_block_length_from_target_overlap": minimum_block_length,
        "candidate_rule": "unique of overlap minimum, max(overlap minimum, round(n^(1/3))), max(base, ceil(sqrt(n))), and max(base, 2*base); lengths >= n omitted",
        "scenarios": scenarios,
        "interpretation": "Intervals are shown across block lengths; this sensitivity does not validate coverage or select a preferred inference method.",
    }


def _hac_mse_improvement_sensitivity(
    paired_improvement: np.ndarray, *, target_overlap_span: int,
    minimum_rows: int = 30,
) -> dict[str, Any]:
    """Report HAC intervals for paired MSE gain over a training-mean predictor."""
    values = np.asarray(paired_improvement, dtype=float)
    if target_overlap_span < 1:
        raise ValueError("target_overlap_span must be positive")
    if len(values) < minimum_rows:
        return {"status": "insufficient_rows", "minimum_rows": minimum_rows, "scenarios": []}
    if not np.isfinite(values).all():
        raise ValueError("paired MSE improvements must be finite")
    n_rows = len(values)
    candidate_lags = sorted({0, target_overlap_span - 1,
                             int(round(n_rows ** (1 / 3))),
                             int(np.ceil(np.sqrt(n_rows)))})
    scenarios = []
    for lag in candidate_lags:
        effective_lag = min(lag, n_rows - 1)
        centered = values - values.mean()
        long_run_variance = float(centered @ centered) / n_rows
        for offset in range(1, effective_lag + 1):
            covariance = float(centered[offset:] @ centered[:-offset]) / n_rows
            bartlett_weight = 1 - offset / (effective_lag + 1)
            long_run_variance += 2 * bartlett_weight * covariance
        if long_run_variance > 0:
            standard_error = float(np.sqrt(long_run_variance / n_rows))
            mean = float(values.mean())
            margin = float(norm.ppf(.975) * standard_error)
            interval = [mean - margin, mean + margin]
        else:
            standard_error = None
            interval = None
        scenarios.append({
            "hac_max_lag_observations": effective_lag,
            "mean_mse_improvement": float(values.mean()),
            "standard_error": standard_error,
            "normal_approximation_95pct_interval": interval,
        })
    return {
        "status": "illustrative_hac_sensitivity",
        "quantity": "training-mean baseline squared error minus model squared error; positive favors model",
        "lag_rule": "unique of 0, target-overlap span minus one, round(n^(1/3)), and ceil(sqrt(n)); capped at n-1",
        "scenarios": scenarios,
        "limitation": "Newey-West Bartlett HAC normal approximation is a sensitivity check, not validated finite-sample inference or a model-selection gate.",
    }


def _block_bootstrap_spearman_interval(prediction: np.ndarray, actual: np.ndarray,
                                       *, replicates: int = 500, seed: int = 2718) -> list[float] | None:
    """Backward-compatible rank IC interval helper."""
    return _block_bootstrap_metric_intervals(prediction, actual, replicates=replicates,
                                             seed=seed)["spearman_ic"]


def _maximum_target_overlap_span(decision_times: Sequence[object], target_end_times: Sequence[object],
                                 *, start_index: int) -> int:
    """Infer overlapping row spans from frozen decision and target-end clocks."""
    decisions = pd.to_datetime(pd.Series(decision_times), utc=True, errors="coerce")
    target_ends = pd.to_datetime(pd.Series(target_end_times), utc=True, errors="coerce")
    if (len(decisions) != len(target_ends) or decisions.isna().any() or target_ends.isna().any()
            or not decisions.is_monotonic_increasing or not 0 <= start_index < len(decisions)):
        raise ValueError("target overlap inference requires aligned, ordered, valid temporal metadata")
    decision_ns = decisions.astype("int64").to_numpy()
    end_ns = target_ends.astype("int64").to_numpy()
    spans = [max(1, int(np.searchsorted(decision_ns, end_ns[index], side="left") - index))
             for index in range(start_index, len(decisions))]
    return max(spans, default=1)
