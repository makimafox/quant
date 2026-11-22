"""Train Gold models on features and targets from one warehouse snapshot."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from quant.models.gold_benchmark_data import (
    load_snapshot_benchmark,
    sha256_file,
    validate_predictions,
)
from quant.models.gold_optuna_early import CLASSICAL, SEED, runtime_versions
from quant.models.gold_permutation_feature_run import (
    ALL_MODELS,
    OPTIONAL_DELTA_MODELS,
    fit_one,
    models_for_run,
    parameters_for,
    permutation_ranking,
    predict_one,
    stable_block_permutation_ranking,
)
from quant.models.gold_macro.online_update import adapt_residuals
from quant.evaluation.metrics import forecasting_metrics


ROOT = Path(__file__).resolve().parents[4]
MACRO_CLEANED = ROOT / "src/quant/data/cleaned"
OLD_RUN = ROOT / "reports/models/gold/online-40/base"
HORIZONS = (1, 5, 20)
LOOKBACK = 8
SELECTED_COUNT = 30
PERMUTATION_REPEATS = 5
MAX_TRAIN_MISSING_FRACTION = 0.05

NEW_MACRO_FEATURES = {
    "fed_rate_acceleration_1",
    "fed_rate_acceleration_5",
    "fed_rate_percentile_60",
    "days_since_rate_change",
    "policy_reversal_flag",
    "real_yield_zscore_20",
    "real_yield_rolling_std_5",
    "real_yield_shock_1",
    "us10y_change_1",
    "us10y_zscore_20",
    "us10y_rolling_std_5",
    "us10y_change_5",
    "us10y_return_5",
    "real_yield_zscore_60",
    "us10y_rolling_std_20",
    "yield_policy_ratio",
    "term_policy_spread_change_5",
    "policy_curve_inversion",
    "breakeven_10y_change_5",
    "cpi_yoy_change",
    "real_yield_x_cpi",
    "fed_policy_regime",
    "real_policy_rate",
    "real_policy_rate_change_20",
    "us10y_level",
    "us10y_change_20",
    "real_yield_duration_20",
    "real_yield_drawdown",
    "real_yield_regime",
    "breakeven_10y",
    "breakeven_10y_change_20",
    "cpi_mom_annualized",
    "cpi_3m_annualized",
    "cpi_6m_annualized",
    "cpi_trend_slope_6",
    "cpi_acceleration",
    "cpi_mom_acceleration",
    "cpi_direction",
    "fed_cpi_gap",
    "fed_minus_cpi_change",
    "real_policy_rate_zscore",
    "real_policy_rate_regime",
    "fed_vs_bond_divergence",
    "nominal_real_yield_decomposition",
    "real_share_of_yield_move",
    "macro_regime_state",
    "cpi_observation_age_bucket",
}


def _load_expanded_batches(
    benchmark,
    horizon: int,
    macro_feature_dir: Path = MACRO_CLEANED,
    *,
    warmup_policy: str = "train-filter",
    max_train_missing_fraction: float = MAX_TRAIN_MISSING_FRACTION,
):
    if warmup_policy not in {"train-filter", "impute-only"}:
        raise ValueError("warmup_policy must be train-filter or impute-only")
    if not 0 <= max_train_missing_fraction < 1:
        raise ValueError("max_train_missing_fraction must be in [0, 1)")
    timeline = pd.DataFrame(
        {"observation_date": pd.to_datetime(benchmark.dates)}
    )
    source_path = Path(macro_feature_dir) / f"h{horizon}_feature.csv"
    source = pd.read_csv(source_path, parse_dates=["trade_date"])
    candidate_columns = [
        f"macro_{name}"
        for name in sorted(NEW_MACRO_FEATURES)
        if f"macro_{name}" in source.columns
    ]
    interaction = f"yield_shock_x_gold_volatility_{horizon}"
    if interaction in source.columns:
        candidate_columns.append(interaction)
    candidate_columns = sorted(candidate_columns)
    if len(candidate_columns) < 30:
        raise ValueError(f"h={horizon} has fewer than 30 macro candidates")
    source = source[["trade_date", *candidate_columns]].sort_values("trade_date")
    aligned = pd.merge_asof(
        timeline.sort_values("observation_date"),
        source,
        left_on="observation_date",
        right_on="trade_date",
        direction="backward",
        allow_exact_matches=True,
    ).drop(columns="trade_date")
    raw_macro = (
        aligned[candidate_columns].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    )

    fit_rows = benchmark.preprocessing_fit_rows
    train_eligibility_rows = np.arange(
        int(benchmark.contract["split"]["validation_start"]), dtype=int
    )
    if benchmark.raw_feature_values is None:
        raise ValueError("snapshot benchmark must retain raw feature availability")
    raw_base = benchmark.raw_feature_values
    base_missing_fraction = (
        ~np.isfinite(raw_base[train_eligibility_rows])
    ).mean(axis=0)
    macro_missing_fraction = (
        ~np.isfinite(raw_macro[train_eligibility_rows])
    ).mean(axis=0)
    if warmup_policy == "train-filter":
        base_keep = base_missing_fraction <= max_train_missing_fraction
        macro_keep = macro_missing_fraction <= max_train_missing_fraction
    else:
        base_keep = np.ones(len(benchmark.feature_names), dtype=bool)
        macro_keep = np.ones(len(candidate_columns), dtype=bool)
    kept_base_names = [
        name for name, keep in zip(benchmark.feature_names, base_keep) if keep
    ]
    kept_macro_names = [
        name for name, keep in zip(candidate_columns, macro_keep) if keep
    ]
    if len(kept_base_names) + len(kept_macro_names) < SELECTED_COUNT:
        raise ValueError(
            f"h={horizon} warm-up eligibility retained fewer than "
            f"{SELECTED_COUNT} features"
        )
    base_indices = np.flatnonzero(base_keep)
    macro_indices = np.flatnonzero(macro_keep)
    complete_rows = np.isfinite(raw_base[:, base_indices]).all(axis=1)
    if len(macro_indices):
        complete_rows &= np.isfinite(raw_macro[:, macro_indices]).all(axis=1)

    def warmup_ready(ids):
        prefix_missing = np.r_[0, np.cumsum(~complete_rows)]
        starts = ids - LOOKBACK + 1
        return (starts >= 0) & (
            prefix_missing[ids + 1] - prefix_missing[np.maximum(starts, 0)] == 0
        )

    dropped = {}
    for partition in ("train", "validation", "evaluation"):
        ids, base_windows, target = benchmark.batch(horizon, partition)
        kept = base_windows[:, :, base_indices]
        macro_windows = np.stack(
            [raw_macro[i - LOOKBACK + 1 : i + 1, :][:, macro_indices] for i in ids]
        )
        if partition == "train" and warmup_policy == "train-filter":
            ready = warmup_ready(ids)
            ready_positions = np.flatnonzero(ready)
            if len(ready_positions) == 0:
                raise ValueError(f"h={horizon} has no complete warm-up window in train")
            first_ready = int(ready_positions[0])
            dropped[partition] = first_ready
            ids, kept, macro_windows, target = (
                ids[first_ready:],
                kept[first_ready:],
                macro_windows[first_ready:],
                target[first_ready:],
            )
        else:
            dropped[partition] = 0
        if not len(ids):
            raise ValueError(f"h={horizon} warm-up filtering removed all {partition} rows")
        if partition == "train" and len(ids) < max(100, horizon * 20):
            raise ValueError(
                f"h={horizon} warm-up filtering left too few training samples: {len(ids)}"
            )
        # Store filtered batches for deterministic selection and fitting below.
        if partition == "train":
            filtered_train = (ids, kept, target)

    # Fit macro imputation and scaling only on this snapshot's training rows.
    fit_rows = filtered_train[0]
    eligible_macro = raw_macro[:, macro_indices]
    fit_values = eligible_macro[fit_rows]
    if not np.isfinite(fit_values).any(axis=0).all():
        raise ValueError(
            f"h={horizon} macro candidate has no finite training observations"
        )
    medians = np.nanmedian(fit_values, axis=0)
    filled = np.where(np.isfinite(eligible_macro), eligible_macro, medians)
    means = filled[fit_rows].mean(axis=0)
    scales = filled[fit_rows].std(axis=0)
    scales[scales == 0] = 1.0
    macro_values = (filled - means) / scales

    def expanded_batch(partition: str):
        ids, base_windows, target = benchmark.batch(horizon, partition)
        if partition == "train":
            ids, base_windows, target = filtered_train
        else:
            base_windows = base_windows[:, :, base_indices]
        macro_windows = np.stack(
            [
                macro_values[i - LOOKBACK + 1 : i + 1]
                for i in ids
            ]
        )
        values = np.concatenate((base_windows, macro_windows), axis=2)
        if not np.isfinite(values).all():
            raise ValueError(f"non-finite expanded benchmark windows at h={horizon}")
        return ids, values, target

    return {
        "candidate_ids": kept_base_names + kept_macro_names,
        "candidate_count": len(kept_base_names) + len(kept_macro_names),
        "candidate_macro_ids": kept_macro_names,
        "warmup": {
            "policy": warmup_policy,
            "max_train_missing_fraction": max_train_missing_fraction,
            "excluded_base_features": [
                name
                for name, keep in zip(benchmark.feature_names, base_keep)
                if not keep
            ],
            "excluded_macro_features": [
                name for name, keep in zip(candidate_columns, macro_keep) if not keep
            ],
            "dropped_train_samples": dropped["train"],
            "first_train_sample_date": benchmark.dates[filtered_train[0][0]],
        },
        "source_sha256": sha256_file(source_path),
        "train": expanded_batch("train"),
        "validation": expanded_batch("validation"),
        "evaluation": expanded_batch("evaluation"),
        "dates": benchmark.dates,
    }


def _selector_configuration(selection_method: str):
    configurations = {
        "legacy": (
            permutation_ranking,
            "permutation-v1",
            "Ridge(alpha=100) grouped-window permutation; top 30; 5 repeats; training partition only",
        ),
        "stable-block": (
            stable_block_permutation_ranking,
            "stable-block-permutation-v1",
            "Ridge(alpha=100); four chronological ranking windows wholly inside training; "
            "5 whole-feature circular block shifts per fold; top 30 by mean fold rank",
        ),
    }
    try:
        return configurations[selection_method]
    except KeyError as exc:
        raise ValueError("selection_method must be legacy or stable-block") from exc


def _build_settings(
    benchmark,
    prepared,
    *,
    epochs,
    patience,
    device,
    selection_method,
    models,
    skip_attention_delta,
):
    selector, protocol_suffix, selection_description = _selector_configuration(
        selection_method
    )
    settings = {
        "protocol": f"gold-warehouse-snapshot-117-plus-macro-{protocol_suffix}-v1",
        "status": "EXPLORATORY_UNVERIFIED_TIMING",
        "base_registry_count": len(benchmark.feature_names),
        "selection": selection_description,
        "selection_method": selection_method,
        "hmm_convergence_policy": {
            "acceptance": "nonnegative monitor likelihood increment and nonnegative returned-model likelihood increment, each below tolerance",
            "covars_prior_attempt_order": [0.01, 0.5],
            "fallback_reason": "regularize near-degenerate state-specific diagonal variances when the default prior has no strictly converged seed",
        },
        "selection_source_sha256": sha256_file(
            Path("src/quant/models/gold_permutation_feature_run.py")
        ),
        "base_run_manifest_sha256": sha256_file(OLD_RUN / "manifest.json"),
        "base_selected_features_sha256": sha256_file(
            OLD_RUN / "selected_features.json"
        ),
        "contract_sha256": benchmark.contract_sha256,
        "models": list(models),
        "skip_optional_delta_models": skip_attention_delta,
        "skipped_optional_models": (
            list(OPTIONAL_DELTA_MODELS) if skip_attention_delta else []
        ),
        "horizons": list(HORIZONS),
        "lookback": LOOKBACK,
        "selected_count": SELECTED_COUNT,
        "permutation_repeats": PERMUTATION_REPEATS,
        "epochs": epochs,
        "patience": patience,
        "device": device,
        "seed": SEED,
        "runtime": runtime_versions(),
        "benchmark_mode": "same_snapshot_features_targets_and_chronological_split",
        "split": benchmark.contract["split"],
        "input_sha256": {
            str(h): {
                "macro_feature_file": data["source_sha256"],
                "candidate_feature_count": data["candidate_count"],
                "macro_candidate_count": len(data["candidate_macro_ids"]),
            }
            for h, data in prepared.items()
        },
        "warmup_policy": {
            "name": prepared[1]["warmup"]["policy"],
            "max_train_missing_fraction": prepared[1]["warmup"]["max_train_missing_fraction"],
            "eligibility_scope": (
                "training partition only, before permutation selection"
                if prepared[1]["warmup"]["policy"] == "train-filter"
                else "all candidates retained; imputation statistics fit on training only"
            ),
            "initial_train_rows_removed": (
                "leading train samples whose 8-observation input window contains missing values among eligible candidates"
                if prepared[1]["warmup"]["policy"] == "train-filter"
                else "none"
            ),
            "validation_evaluation": "same eligible candidates; remaining missing values use training-only medians",
            "per_horizon": {str(h): data["warmup"] for h, data in prepared.items()},
        },
    }
    return selector, settings


def _select_horizon_features(prepared, selector, output):
    selected_ids, selection_info, selected_batches = {}, {}, {}
    for horizon, data in prepared.items():
        table, chosen, mask, info = selector(
            data["train"],
            data["candidate_ids"],
            horizon=horizon,
            selected_count=SELECTED_COUNT,
            repeats=PERMUTATION_REPEATS,
        )
        table.to_csv(
            output / f"permutation_importance_h{horizon}.csv",
            index=False,
            float_format="%.12g",
        )
        selected_ids[horizon], selection_info[horizon] = chosen, info
        selected_batches[horizon] = {
            name: (batch[0], batch[1][:, :, mask], batch[2])
            for name, batch in (
                (part, data[part]) for part in ("train", "validation", "evaluation")
            )
        }
    return selected_ids, selection_info, selected_batches


def _write_selection_artifacts(
    output, prepared, selected_ids, selection_info, settings
):
    (output / "selected_features.json").write_text(
        json.dumps(
            {
                str(h): {
                    "feature_ids": selected_ids[h],
                    "candidate_count": prepared[h]["candidate_count"],
                    "macro_candidate_count": len(prepared[h]["candidate_macro_ids"]),
                    **selection_info[h],
                }
                for h in HORIZONS
            },
            indent=2,
        )
        + "\n"
    )
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")


def _fit_all_models(
    benchmark,
    prepared,
    selected_ids,
    selected_batches,
    output,
    models,
    *,
    epochs,
    patience,
    device,
    online_update_policy,
    online_learning_rate,
    online_rmse_window_observations,
    online_rmse_degradation_pct,
    online_rmse_check_every_observations,
    online_rmse_confirm_checks,
    online_max_correction_rmse_multiple,
):
    predictions, records, update_events, residual_weight_states = [], [], [], []
    torch.set_num_threads(1)
    cache = {}
    with threadpool_limits(limits=1):
        for horizon in HORIZONS:
            batches = selected_batches[horizon]
            train, validation, evaluation = (
                batches["train"],
                batches["validation"],
                batches["evaluation"],
            )
            mask = np.ones(SELECTED_COUNT, dtype=bool)
            cache.clear()
            cache["feature_names"] = tuple(selected_ids[horizon])
            for index, name in enumerate(models, start=1):
                trial = parameters_for(name, horizon)
                try:
                    fitted = fit_one(
                        name,
                        trial.params,
                        horizon,
                        train,
                        validation,
                        mask,
                        cache,
                        output,
                        epochs=epochs,
                        patience=patience,
                        device=device,
                    )
                    base_forecast = predict_one(
                        name,
                        fitted,
                        horizon,
                        train,
                        validation,
                        evaluation,
                        mask,
                        cache,
                        device,
                        update_online=False,
                    )
                    validation_rmse_reference = None
                    if online_update_policy != "none":
                        validation_forecast = predict_one(
                            name,
                            fitted,
                            horizon,
                            train,
                            validation,
                            validation,
                            mask,
                            cache,
                            device,
                            update_online=False,
                        )
                        validation_rmse_reference = float(
                            np.sqrt(np.mean((validation[2] - validation_forecast) ** 2))
                        )
                    if online_update_policy == "none":
                        forecast = base_forecast
                        correction = np.zeros(len(evaluation[0]), dtype=float)
                        update_counts = np.zeros(len(evaluation[0]), dtype=int)
                        model_events = []
                        residual_weights = np.zeros(evaluation[1].shape[-1] + 1)
                    else:
                        (
                            forecast,
                            correction,
                            update_counts,
                            model_events,
                            residual_weights,
                        ) = (
                            adapt_residuals(
                                evaluation[0],
                                evaluation[1][:, -1, :],
                                evaluation[2],
                                base_forecast,
                                horizon,
                                policy=online_update_policy,
                                learning_rate=online_learning_rate,
                                validation_rmse=validation_rmse_reference,
                                rmse_window_observations=online_rmse_window_observations,
                                rmse_degradation_pct=online_rmse_degradation_pct,
                                rmse_check_every_observations=online_rmse_check_every_observations,
                                rmse_confirm_checks=online_rmse_confirm_checks,
                                max_correction_rmse_multiple=online_max_correction_rmse_multiple,
                            )
                        )
                    validate_predictions(
                        evaluation[0],
                        evaluation[2],
                        pd.DataFrame(
                            {
                                "sample_id": evaluation[0],
                                "actual": evaluation[2],
                                "prediction": forecast,
                            }
                        ),
                    )
                    model, scale, epoch, history = fitted
                    metrics = forecasting_metrics(evaluation[2], forecast)
                    base_metrics = forecasting_metrics(evaluation[2], base_forecast)
                    for event in model_events:
                        update_events.append(
                            {
                                "model": name,
                                "horizon": horizon,
                                **event,
                                "observation_date": benchmark.dates[
                                    int(event["sample_id"])
                                ],
                            }
                        )
                    residual_weight_states.append(
                        {
                            "model": name,
                            "horizon": horizon,
                            "policy": online_update_policy,
                            "feature_ids": list(selected_ids[horizon]),
                            "weights": residual_weights.tolist(),
                            "matured_updates": int(update_counts[-1])
                            if len(update_counts)
                            else 0,
                            "last_evaluation_sample_id": int(evaluation[0][-1]),
                            "last_evaluation_date": benchmark.dates[
                                int(evaluation[0][-1])
                            ],
                        }
                    )
                    hmm_info = {}
                    if "hmm" in name:
                        model_key = cache.get("last_hmm_key")
                        if model_key in cache:
                            hmm = cache[model_key]
                            hmm_info = {
                                "hmm_states": int(model_key[2]),
                                "hmm_initialization_seed": int(
                                    hmm.selected_initialization_seed_
                                ),
                                "hmm_covars_prior": float(hmm.selected_covars_prior_),
                                "hmm_monitor_delta": float(hmm.selected_monitor_delta_),
                                "hmm_returned_likelihood_delta": float(
                                    hmm.selected_returned_likelihood_delta_
                                ),
                            }
                    predictions.append(
                        pd.DataFrame(
                            {
                                "model": name,
                                "horizon": horizon,
                                "sample_id": evaluation[0],
                                "actual": evaluation[2],
                                "prediction": forecast,
                                "base_prediction": base_forecast,
                                "online_correction": correction,
                                "matured_update_count": update_counts,
                                "observation_date": [
                                    benchmark.dates[i] for i in evaluation[0]
                                ],
                            }
                        )
                    )
                    records.append(
                        {
                            "model": name,
                            "horizon": horizon,
                            "status": "complete",
                            "train_rows": len(train[0]),
                            "validation_rows": len(validation[0]),
                            "evaluation_rows": len(evaluation[0]),
                            "base_feature_count": 117,
                            "candidate_feature_count": prepared[horizon][
                                "candidate_count"
                            ],
                            "selected_feature_count": SELECTED_COUNT,
                            "selected_feature_ids": json.dumps(selected_ids[horizon]),
                            "rmse": metrics["return_rmse"],
                            "mae": metrics["return_mae"],
                            "base_rmse": base_metrics["return_rmse"],
                            "base_mae": base_metrics["return_mae"],
                            "online_update_policy": online_update_policy,
                            "online_update_count": int(update_counts[-1])
                            if len(update_counts)
                            else 0,
                            "online_validation_rmse_reference": validation_rmse_reference,
                            "native_base_policy": "frozen after fit for paired adaptation comparison",
                            "validation_rmse_best_epoch": min(history)
                            if history
                            else None,
                            "selected_epoch": epoch,
                            "source_trial": trial.number,
                            "configuration_reused": json.dumps(
                                trial.params, sort_keys=True
                            ),
                            **hmm_info,
                        }
                    )
                    if name not in CLASSICAL:
                        torch.save(
                            {
                                "state_dict": model.state_dict(),
                                "target_scale": scale,
                                "configuration": trial.params,
                                "selected_epoch": epoch,
                                "selected_feature_ids": selected_ids[horizon],
                                "horizon": horizon,
                                "model": name,
                            },
                            output / f"{name}_h{horizon}.pt",
                        )
                except Exception as exc:
                    hmm_info = {}
                    if "hmm" in name:
                        model_key = cache.get("last_hmm_key")
                        if model_key in cache:
                            hmm = cache[model_key]
                            hmm_info = {
                                "hmm_states": int(model_key[2]),
                                "hmm_initialization_seed": int(
                                    hmm.selected_initialization_seed_
                                ),
                                "hmm_covars_prior": float(hmm.selected_covars_prior_),
                                "hmm_monitor_delta": float(hmm.selected_monitor_delta_),
                                "hmm_returned_likelihood_delta": float(
                                    hmm.selected_returned_likelihood_delta_
                                ),
                            }
                    records.append(
                        {
                            "model": name,
                            "horizon": horizon,
                            "status": "failed",
                            "error": f"{type(exc).__name__}: {exc}",
                            "source_trial": trial.number,
                            **hmm_info,
                        }
                    )
                print(
                    f"h={horizon} model {index}/{len(models)} {name}: {records[-1]['status']}",
                    flush=True,
                )
    pd.DataFrame(
        update_events,
        columns=[
            "model",
            "horizon",
            "sample_id",
            "matured_label_sample_id",
            "matured_label_sample_ids",
            "rolling_rmse",
            "validation_rmse",
            "degradation_pct",
            "matured_labels_used",
            "trigger",
            "observation_date",
        ],
    ).to_csv(
        output / "online_update_events.csv", index=False, float_format="%.17g"
    )
    (output / "online_residual_weights.json").write_text(
        json.dumps(residual_weight_states, indent=2, allow_nan=False) + "\n"
    )
    return predictions, records


def _write_run_artifacts(output, settings, predictions, records):
    if predictions:
        pd.concat(predictions, ignore_index=True).to_csv(
            output / "predictions.csv", index=False, float_format="%.17g"
        )
    result_table = pd.DataFrame(records)
    result_table.to_csv(output / "results.csv", index=False, float_format="%.17g")
    if "hmm_covars_prior" in result_table:
        hmm_diagnostics = (
            result_table.loc[
                result_table.hmm_covars_prior.notna(),
                [
                    "horizon",
                    "hmm_states",
                    "hmm_initialization_seed",
                    "hmm_covars_prior",
                    "hmm_monitor_delta",
                    "hmm_returned_likelihood_delta",
                ],
            ]
            .drop_duplicates()
            .sort_values(["horizon", "hmm_states"])
        )
        hmm_diagnostics.to_csv(
            output / "hmm_convergence.csv", index=False, float_format="%.17g"
        )
    manifest = {
        **settings,
        "completed_model_fits": int(result_table.status.eq("complete").sum()),
        "failed_model_fits": int(result_table.status.eq("failed").sum()),
        "artifacts": {
            path.relative_to(output).as_posix(): sha256_file(path)
            for path in sorted(output.rglob("*"))
            if path.is_file() and path.name != "manifest.json"
        },
        "evaluation_note": "Uses a chronological evaluation partition derived from this warehouse snapshot; historical source timing remains unverified and the results are exploratory.",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return result_table


def run(
    output: Path,
    *,
    epochs: int = 50,
    patience: int = 5,
    device: str = "cpu",
    selection_method: str = "legacy",
    base_features: pd.DataFrame | None = None,
    macro_feature_dir: Path = MACRO_CLEANED,
    train_fraction: float = 0.64,
    validation_fraction: float = 0.16,
    window_years: int = 10,
    common_source_start: str | None = None,
    warmup_policy: str = "train-filter",
    max_train_missing_fraction: float = MAX_TRAIN_MISSING_FRACTION,
    market_asof_max_age_days: int = 3,
    source_start_policy: str = "common",
    online_update_policy: str = "none",
    online_learning_rate: float = 0.1,
    online_rmse_window_observations: int = 20,
    online_rmse_degradation_pct: float = 0.10,
    online_rmse_check_every_observations: int = 5,
    online_rmse_confirm_checks: int = 2,
    online_max_correction_rmse_multiple: float = 1.0,
    skip_attention_delta: bool = False,
):
    if output.exists():
        raise ValueError("output exists; choose a new directory")
    if len(set(ALL_MODELS)) != len(ALL_MODELS):
        raise ValueError("model registry contains duplicate definitions")
    models = models_for_run(skip_attention_delta=skip_attention_delta)
    if online_update_policy not in {"none", "every-matured", "rmse-trigger"}:
        raise ValueError(
            "online_update_policy must be none, every-matured, or rmse-trigger"
        )
    if not 0 < online_learning_rate <= 1:
        raise ValueError("online_learning_rate must be in (0, 1]")
    if not np.isfinite(online_max_correction_rmse_multiple) or online_max_correction_rmse_multiple <= 0:
        raise ValueError("online_max_correction_rmse_multiple must be positive and finite")
    if online_rmse_window_observations < 1:
        raise ValueError("online_rmse_window_observations must be positive")
    if online_rmse_degradation_pct < 0:
        raise ValueError("online_rmse_degradation_pct must be nonnegative")
    if online_rmse_check_every_observations < 1 or online_rmse_confirm_checks < 1:
        raise ValueError("RMSE check interval and confirmation count must be positive")
    macro_feature_dir = Path(macro_feature_dir)
    if base_features is None:
        raise ValueError("warehouse-rebuilt base_features are required")
    market_prices = pd.read_csv(
        macro_feature_dir / "cleaned_market_prices.csv", parse_dates=["trade_date"]
    )
    benchmark = load_snapshot_benchmark(
        market_prices,
        base_features,
        dataset_path=output / "warehouse_snapshot_dataset",
        train_fraction=train_fraction,
        validation_fraction=validation_fraction,
        window_years=window_years,
        common_source_start=common_source_start,
        split_anchor_policy="gold-window",
    )
    output.mkdir(parents=True, exist_ok=False)
    base_features.to_csv(
        output / "base_feature_candidates.csv", index=False, float_format="%.17g"
    )
    pd.DataFrame(
        {"observation_date": benchmark.dates, "gold_close": benchmark.closes}
    ).to_csv(output / "benchmark_timeline.csv", index=False)
    prepared = {
        h: _load_expanded_batches(
            benchmark,
            h,
            macro_feature_dir,
            warmup_policy=warmup_policy,
            max_train_missing_fraction=max_train_missing_fraction,
        )
        for h in HORIZONS
    }
    selector, settings = _build_settings(
        benchmark,
        prepared,
        epochs=epochs,
        patience=patience,
        device=device,
        selection_method=selection_method,
        models=models,
        skip_attention_delta=skip_attention_delta,
    )
    settings["base_feature_generation"] = (
        "rebuilt from the same repeatable-read warehouse snapshot; lagged one Gold observation"
    )
    settings["market_asof_max_age_days"] = market_asof_max_age_days
    settings["source_start_policy"] = source_start_policy
    settings["modeling_source_start"] = common_source_start
    settings["online_update"] = {
        "policy": online_update_policy,
        "adaptation": "per-model normalized LMS residual correction on frozen base forecasts; base weights are frozen for all policies",
        "source_sha256": {
            str(path): sha256_file(path)
            for path in (
                Path("src/quant/models/gold_macro/online_update.py"),
                Path("src/quant/models/gold_optuna.py"),
                Path("src/quant/models/gold_permutation_feature_run.py"),
                Path("src/quant/models/state_space/hmm_delta.py"),
            )
        },
        "learning_rate": online_learning_rate,
        "max_correction_rmse_multiple": online_max_correction_rmse_multiple,
        "rmse_window_observations": online_rmse_window_observations,
        "rmse_degradation_pct": online_rmse_degradation_pct,
        "rmse_check_every_observations": online_rmse_check_every_observations,
        "rmse_confirm_checks": online_rmse_confirm_checks,
        "rmse_reference": "per-model validation RMSE before test; base forecast errors on matured test labels",
    }
    settings["base_feature_source_sha256"] = {
        path.name: sha256_file(path)
        for path in (
            macro_feature_dir / "cleaned_market_prices.csv",
            macro_feature_dir / "cleaned_macro_indicators.csv",
            macro_feature_dir / "cleaned_cot_positioning.csv",
            macro_feature_dir / "quant_daily_features.csv",
            Path("src/quant/features/gold.py"),
            Path("src/quant/features/market.py"),
            Path("src/quant/features/silver.py"),
            Path("src/quant/features/alignment.py"),
            Path("src/quant/features/gold_registry.py"),
            Path("src/quant/features/fred.py"),
            Path("src/quant/features/timeframe.py"),
        )
    }
    selected_ids, selection_info, selected_batches = _select_horizon_features(
        prepared, selector, output
    )
    _write_selection_artifacts(output, prepared, selected_ids, selection_info, settings)
    predictions, records = _fit_all_models(
        benchmark,
        prepared,
        selected_ids,
        selected_batches,
        output,
        models,
        epochs=epochs,
        patience=patience,
        device=device,
        online_update_policy=online_update_policy,
        online_learning_rate=online_learning_rate,
        online_rmse_window_observations=online_rmse_window_observations,
        online_rmse_degradation_pct=online_rmse_degradation_pct,
        online_rmse_check_every_observations=online_rmse_check_every_observations,
        online_rmse_confirm_checks=online_rmse_confirm_checks,
        online_max_correction_rmse_multiple=online_max_correction_rmse_multiple,
    )
    return _write_run_artifacts(output, settings, predictions, records)


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--selection-method", choices=("legacy", "stable-block"), default="legacy"
    )
    parser.add_argument(
        "--skip-optional-delta-models",
        "--skip-attention-delta",
        action="store_true",
        dest="skip_attention_delta",
        help="Skip optional attention, kernel and linear Delta-family models",
    )
    args = parser.parse_args()
    run(
        args.output,
        epochs=args.epochs,
        patience=args.patience,
        device=args.device,
        selection_method=args.selection_method,
        skip_attention_delta=args.skip_attention_delta,
    )


if __name__ == "__main__":
    main()
