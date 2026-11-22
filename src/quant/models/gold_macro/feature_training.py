"""Fit the registered Gold model tournament on the fold-safe macro features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from quant.eda.validation.chronological import create_purged_walk_forward_splits
from quant.models.gold_benchmark_data import sha256_file
from quant.models.gold_optuna_early import CLASSICAL, SEED, runtime_versions
from quant.models.gold_permutation_feature_run import (
    ALL_MODELS,
    OPTIONAL_DELTA_MODELS,
    fit_one,
    models_for_run,
    parameters_for,
    permutation_ranking,
    predict_one,
)
from quant.evaluation.metrics import forecasting_metrics


ROOT = Path(__file__).resolve().parents[4]
CLEANED = ROOT / "src" / "quant" / "data" / "cleaned"
HORIZONS = (1, 5, 20)
LOOKBACK = 8
NEW_MACRO_CANDIDATES = {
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


def _load_fold(
    horizon: int,
    fold_number: int = 3,
    feature_scope: str = "combined",
    selected_count: int = 30,
    repeats: int = 5,
):
    path = CLEANED / f"h{horizon}_feature.csv"
    frame = (
        pd.read_csv(path, parse_dates=["trade_date"])
        .sort_values("trade_date")
        .reset_index(drop=True)
    )
    if feature_scope not in {"combined", "original"}:
        raise ValueError("feature_scope must be combined or original")
    metadata = {
        "trade_date",
        "horizon_observations",
        "gold_close",
        "source_report_date",
        "cot_age_days",
        "gold_ohlc_valid_source",
        "macro_availability_status",
        "macro_row_status",
        "macro_warmup_features",
        "macro_warmup_feature_count",
        "macro_source_missing_feature_count",
    }
    candidates = [
        column
        for column in frame.columns
        if column not in metadata
        and not column.endswith(
            (
                "_obs_date",
                "_age_days",
                "_age_months",
                "_availability_status",
                "_is_carried",
            )
        )
        and pd.api.types.is_numeric_dtype(frame[column])
    ]
    if feature_scope == "original":
        new_names = {f"macro_{name}" for name in NEW_MACRO_CANDIDATES}
        new_names.add(f"yield_shock_x_gold_volatility_{horizon}")
        candidates = [name for name in candidates if name not in new_names]
    features = sorted(candidates)
    if len(features) < selected_count:
        raise ValueError(
            f"h={horizon} feature_scope={feature_scope} has only {len(features)} candidates; "
            f"need at least {selected_count}"
        )
    if not features:
        raise ValueError(f"h={horizon} fold={fold_number} selected no features")
    missing = sorted(set(features) - set(frame.columns))
    if missing:
        raise ValueError(f"h={horizon} selected features absent from input: {missing}")

    dates = frame["trade_date"].dt.tz_localize("UTC")
    label_end_positions = np.minimum(np.arange(len(frame)) + horizon, len(frame) - 1)
    folds = create_purged_walk_forward_splits(
        dates,
        dates.iloc[label_end_positions],
        n_splits=3,
        min_train_size=max(horizon * 20, len(frame) // 2),
        embargo_observations=horizon,
    )
    fold = next(item for item in folds if item.fold == fold_number)
    train_ids = np.asarray(fold.train_indices, dtype=int)
    valid_ids = np.asarray(fold.validation_indices, dtype=int)

    # Fit missing-value and scale statistics only on feature rows preceding the
    # validation boundary. Validation values are transformed with these stats.
    fit_start = max(0, int(train_ids.min()) - LOOKBACK + 1)
    fit_positions = np.arange(fit_start, int(train_ids.max()) + 1)
    raw = frame[features].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    fit_values = raw[fit_positions]
    if not np.isfinite(fit_values).any(axis=0).all():
        raise ValueError(
            f"h={horizon} has a feature without finite training observations"
        )
    medians = np.nanmedian(fit_values, axis=0)
    filled = np.where(np.isfinite(raw), raw, medians)
    means = filled[fit_positions].mean(axis=0)
    scales = filled[fit_positions].std(axis=0)
    scales[scales == 0] = 1.0
    values = (filled - means) / scales
    closes = frame["gold_close"].to_numpy(dtype=float)
    targets = np.full(len(closes), np.nan, dtype=float)
    targets[:-horizon] = np.log(closes[horizon:] / closes[:-horizon])
    valid_target = np.isfinite(targets)
    train_ids, valid_ids = (
        train_ids[valid_target[train_ids]],
        valid_ids[valid_target[valid_ids]],
    )

    def batch(ids):
        keep = ids[ids >= LOOKBACK - 1]
        windows = np.stack([values[i - LOOKBACK + 1 : i + 1] for i in keep])
        y = targets[keep]
        if not np.isfinite(windows).all() or not np.isfinite(y).all():
            raise ValueError(f"h={horizon} has non-finite prepared model inputs")
        return keep, windows, y

    train = batch(train_ids)
    validation = batch(valid_ids)
    rank_table, selected, mask, rank_info = permutation_ranking(
        train,
        features,
        horizon=horizon,
        selected_count=selected_count,
        repeats=repeats,
    )
    train = (train[0], train[1][:, :, mask], train[2])
    validation = (validation[0], validation[1][:, :, mask], validation[2])

    return {
        "train": train,
        "validation": validation,
        "candidate_feature_ids": features,
        "feature_ids": selected,
        "permutation_ranking": rank_table,
        "selection_info": rank_info,
        "dates": frame["trade_date"].astype(str).to_numpy(),
        "input_sha256": sha256_file(path),
        "fold": fold,
    }


def run(
    output: Path,
    *,
    epochs: int = 50,
    patience: int = 5,
    device: str = "cpu",
    feature_scope: str = "combined",
    selected_count: int = 30,
    repeats: int = 5,
    skip_attention_delta: bool = False,
):
    if output.exists():
        raise ValueError("output exists; choose a new directory")
    if len(set(ALL_MODELS)) != len(ALL_MODELS):
        raise ValueError("model registry contains duplicate definitions")
    models = models_for_run(skip_attention_delta=skip_attention_delta)
    output.mkdir(parents=True, exist_ok=False)
    settings = {
        "protocol": "gold-macro-permutation-model-tournament-v2",
        "status": "EXPLORATORY_UNVERIFIED_TIMING",
        "selection": "permutation_ranking on fold-3 training data only; Ridge(alpha=100), internal 80/20 chronological split with horizon purge",
        "feature_scope": feature_scope,
        "training_fold": 3,
        "lookback": LOOKBACK,
        "horizons": list(HORIZONS),
        "selected_feature_count": selected_count,
        "permutation_repeats": repeats,
        "target_policy": "forward close[t+h]/close[t]; drop origins without a fully observed future label",
        "models": list(models),
        "skip_optional_delta_models": skip_attention_delta,
        "skipped_optional_models": (
            list(OPTIONAL_DELTA_MODELS) if skip_attention_delta else []
        ),
        "epochs": epochs,
        "patience": patience,
        "device": device,
        "seed": SEED,
        "runtime": runtime_versions(),
        "permutation_selector_sha256": sha256_file(
            Path("src/quant/models/gold_permutation_feature_run.py")
        ),
        "source_runs": {
            "early": sha256_file(
                Path("reports/figures/gold_optuna_early_v1/manifest.json")
            ),
            "attention": sha256_file(
                Path("reports/figures/gold_full_attention_delta_v1/manifest.json")
            ),
            "attention_hybrid": sha256_file(
                Path(
                    "reports/figures/gold_attention_kernel_linear_hmm_v1/manifest.json"
                )
            ),
        },
    }
    prepared = {
        horizon: _load_fold(
            horizon,
            feature_scope=feature_scope,
            selected_count=selected_count,
            repeats=repeats,
        )
        for horizon in HORIZONS
    }
    for horizon, data in prepared.items():
        data["permutation_ranking"].to_csv(
            output / f"permutation_importance_h{horizon}.csv",
            index=False,
            float_format="%.12g",
        )
    (output / "selected_features.json").write_text(
        json.dumps(
            {
                str(horizon): {
                    "candidate_feature_count": len(data["candidate_feature_ids"]),
                    "selected_feature_ids": data["feature_ids"],
                    **data["selection_info"],
                }
                for horizon, data in prepared.items()
            },
            indent=2,
        )
        + "\n"
    )
    settings["inputs"] = {
        str(horizon): {
            "feature_file_sha256": data["input_sha256"],
            "candidate_feature_count": len(data["candidate_feature_ids"]),
            "selected_feature_ids": data["feature_ids"],
            "permutation_selection": data["selection_info"],
            "training_rows": len(data["train"][0]),
            "validation_rows": len(data["validation"][0]),
            "validation_start": data["fold"].validation_start,
            "validation_end": data["fold"].validation_end,
            "purged_rows": len(data["fold"].purged_indices),
            "embargoed_rows": len(data["fold"].embargoed_indices),
        }
        for horizon, data in prepared.items()
    }
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")

    predictions, records = [], []
    torch.set_num_threads(1)
    cache = {}
    with threadpool_limits(limits=1):
        for horizon, data in prepared.items():
            train, validation = data["train"], data["validation"]
            mask = np.ones(len(data["feature_ids"]), dtype=bool)
            cache.clear()
            cache["feature_names"] = tuple(data["feature_ids"])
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
                    forecast = predict_one(
                        name,
                        fitted,
                        horizon,
                        train,
                        validation,
                        validation,
                        mask,
                        cache,
                        device,
                    )
                    metrics = forecasting_metrics(validation[2], forecast)
                    model, scale, epoch, history = fitted
                    prediction = pd.DataFrame(
                        {
                            "model": name,
                            "horizon": horizon,
                            "sample_id": validation[0],
                            "actual": validation[2],
                            "prediction": forecast,
                            "observation_date": data["dates"][validation[0]],
                        }
                    )
                    predictions.append(prediction)
                    records.append(
                        {
                            "model": name,
                            "horizon": horizon,
                            "status": "complete",
                            "training_rows": len(train[0]),
                            "validation_rows": len(validation[0]),
                            "selected_feature_count": len(data["feature_ids"]),
                            "selected_feature_ids": json.dumps(data["feature_ids"]),
                            "rmse": metrics["return_rmse"],
                            "mae": metrics["return_mae"],
                            "validation_rmse_best_epoch": min(history)
                            if history
                            else None,
                            "selected_epoch": epoch,
                            "source_trial": trial.number,
                            "configuration_reused": json.dumps(
                                trial.params, sort_keys=True
                            ),
                        }
                    )
                    if name not in CLASSICAL:
                        torch.save(
                            {
                                "state_dict": model.state_dict(),
                                "target_scale": scale,
                                "configuration": trial.params,
                                "selected_epoch": epoch,
                                "selected_feature_ids": data["feature_ids"],
                                "horizon": horizon,
                                "model": name,
                            },
                            output / f"{name}_h{horizon}.pt",
                        )
                except Exception as exc:
                    records.append(
                        {
                            "model": name,
                            "horizon": horizon,
                            "status": "failed",
                            "error": f"{type(exc).__name__}: {exc}",
                            "source_trial": trial.number,
                            "selected_feature_count": len(data["feature_ids"]),
                        }
                    )
                print(
                    f"h={horizon} model {index}/{len(models)} {name}: {records[-1]['status']}",
                    flush=True,
                )

    if predictions:
        prediction_table = pd.concat(predictions, ignore_index=True)
        prediction_table.to_csv(
            output / "predictions.csv", index=False, float_format="%.17g"
        )
    result_table = pd.DataFrame(records)
    result_table.to_csv(output / "results.csv", index=False, float_format="%.17g")
    complete = int(result_table["status"].eq("complete").sum())
    artifacts = {
        path.relative_to(output).as_posix(): sha256_file(path)
        for path in sorted(output.rglob("*"))
        if path.is_file() and path.name != "manifest.json"
    }
    manifest = {
        **settings,
        "completed_model_fits": complete,
        "failed_model_fits": len(records) - complete,
        "artifacts": artifacts,
        "evaluation_note": "Fold-3 validation scores are model-selection diagnostics, not an untouched holdout.",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return result_table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--feature-scope", choices=("combined", "original"), default="combined"
    )
    parser.add_argument("--selected-count", type=int, default=30)
    parser.add_argument("--permutation-repeats", type=int, default=5)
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
        feature_scope=args.feature_scope,
        selected_count=args.selected_count,
        repeats=args.permutation_repeats,
        skip_attention_delta=args.skip_attention_delta,
    )


if __name__ == "__main__":
    main()
