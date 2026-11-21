"""Walk-forward Gold return evaluation and executable strategy research runner."""

from __future__ import annotations

from quant.models.benchmark_metadata import native_benchmark_metadata

import argparse
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from quant.eda.datasets import load_dataset
from quant.features.gold import GOLD_CORE_FEATURES, GOLD_CROSS_ASSET_FEATURES
from quant.models.backtest import (
    BacktestConfig, simulate_strategy, technical_benchmark_signals, trade_log_return_attribution,
)
from quant.models.metrics import (
    block_bootstrap_mean_ci, block_bootstrap_mean_test, forecasting_metrics,
    holm_adjust, trading_metrics,
)
from quant.models.ridge import _ridge_fit_predict, predict_ridge_from_artifact
from quant.models.signals import forecast_to_signal


def _fit_predict(
    model_name: str,
    x: pd.DataFrame,
    y: np.ndarray,
    fit_indices: np.ndarray,
    tune_indices: np.ndarray,
    test_indices: np.ndarray,
    *,
    model_dir: Path,
    time_limit: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if model_name == "ridge":
        evaluation_indices = np.r_[tune_indices, test_indices]
        predictions, state = _ridge_fit_predict(
            x.iloc[fit_indices], y[fit_indices], x.iloc[evaluation_indices],
        )
        tune_prediction = predictions[:len(tune_indices)]
        test_prediction = predictions[len(tune_indices):]
        model_dir.mkdir(parents=True, exist_ok=False)
        (model_dir / "ridge_model.json").write_text(
            json.dumps(state, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
        )
        weights = np.asarray(state["coefficients_with_intercept"][1:], dtype=float)
        importance = dict(sorted(zip(x.columns, np.abs(weights)), key=lambda pair: pair[1], reverse=True)[:20])
        return tune_prediction, test_prediction, {
            "model": "ridge_alpha_10", "top_training_coefficients": importance,
            "model_path": str((model_dir / "ridge_model.json").relative_to(model_dir.parent)),
        }
    from autogluon.tabular import TabularPredictor

    model_dir.mkdir(parents=True, exist_ok=False)
    train_data = x.iloc[fit_indices].copy().apply(pd.to_numeric, errors="coerce")
    tuning_data = x.iloc[tune_indices].copy().apply(pd.to_numeric, errors="coerce")
    test_data = x.iloc[test_indices].copy().apply(pd.to_numeric, errors="coerce")
    for frame in (train_data, tuning_data, test_data):
        frame.replace([np.inf, -np.inf], np.nan, inplace=True)
    train_data["target"] = y[fit_indices]
    tuning_data["target"] = y[tune_indices]
    predictor = TabularPredictor(
        label="target", problem_type="regression", eval_metric="root_mean_squared_error",
        path=str(model_dir / "predictor"), verbosity=0,
        learner_kwargs={"random_state": 1729},
    )
    predictor.fit(train_data=train_data, tuning_data=tuning_data,
                  presets="medium_quality", time_limit=time_limit)
    tune_prediction = predictor.predict(tuning_data.drop(columns="target")).to_numpy(float)
    test_prediction = predictor.predict(test_data).to_numpy(float)
    details = {
        "model": "autogluon", "best_model": predictor.model_best,
        "model_path": str((model_dir / "predictor").relative_to(model_dir.parent)),
    }
    if model_dir.name == "exploratory_holdout":
        try:
            importance = predictor.feature_importance(
                data=tuning_data, model=predictor.model_best,
                subsample_size=min(200, len(tuning_data)), num_shuffle_sets=1,
                time_limit=min(15, time_limit),
            )
            details["top_tuning_feature_importance"] = {
                str(name): float(value)
                for name, value in importance["importance"].sort_values(ascending=False).head(20).items()
            }
            details["feature_importance_source"] = "inner_tuning_rows_only"
        except Exception as exc:  # AutoGluon supports only some model/feature combinations.
            details["feature_importance_status"] = f"unavailable: {type(exc).__name__}: {exc}"
    return tune_prediction, test_prediction, details


def _inner_split(
    train_end: int,
    horizon: int,
    tuning_fraction: float = 0.2,
    candidate_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    candidates = (np.arange(train_end, dtype=int) if candidate_indices is None
                  else np.asarray(candidate_indices, dtype=int))
    candidates = candidates[candidates < train_end]
    if len(candidates) < 51:
        raise ValueError("not enough complete feature rows before the training cutoff")
    tuning_count = max(20, int(np.ceil(len(candidates) * tuning_fraction)))
    tuning_count = min(tuning_count, len(candidates) - 50)
    tune_start = len(candidates) - tuning_count
    tuning_indices = candidates[tune_start:]
    first_tune = int(tuning_indices[0])
    fit_indices = candidates[candidates < first_tune - horizon]
    if len(fit_indices) < 50:
        raise ValueError("not enough training rows after horizon purge for a walk-forward fold")
    return fit_indices, tuning_indices


def _tune_threshold(
    predicted: np.ndarray,
    close: np.ndarray,
    dates: np.ndarray,
    *,
    horizon: int,
    cost_bps_per_side: float,
    financing_bps_per_observation: float,
    signal_mode: str,
    position_size: float,
    max_leverage: float,
    prediction_indices: np.ndarray | None = None,
) -> tuple[float, dict[float, float]]:
    """Select a threshold using only the inner tuning block and configured costs."""
    candidates = sorted({0.0, *(float(np.quantile(np.abs(np.expm1(predicted)), q))
                                 for q in (0.25, 0.5, 0.75, 0.9))})
    config = BacktestConfig(horizon, cost_bps_per_side, financing_bps_per_observation,
                            position_size, max_leverage)
    scores = {}
    for threshold in candidates:
        predicted_signal = forecast_to_signal(predicted, threshold=threshold, mode=signal_mode,
                                               position_size=position_size, max_leverage=max_leverage)
        if prediction_indices is None:
            signal = predicted_signal
        else:
            signal = np.zeros(len(close), dtype=float)
            offsets = np.asarray(prediction_indices, dtype=int)
            if len(offsets) != len(predicted_signal) or (offsets < 0).any() or (offsets >= len(close)).any():
                raise ValueError("tuning prediction indices must align within the supplied close window")
            signal[offsets] = predicted_signal
        curve, _ = simulate_strategy(signal, close, pd.Index(dates), config)
        equity = pd.to_numeric(curve.equity, errors="coerce").dropna()
        scores[threshold] = float(equity.iloc[-1] - 1.0) if len(equity) else -np.inf
    return max(scores, key=scores.get), scores


def _folds(
    development_end: int,
    horizon: int,
    count: int = 3,
    candidate_indices: np.ndarray | None = None,
) -> list[tuple[str, np.ndarray, int, int, int]]:
    first_test = max(int(development_end * 0.5), 120)
    starts = np.array_split(np.arange(first_test, development_end), count)
    result = []
    for number, block in enumerate(starts, 1):
        if len(block) == 0:
            continue
        start = int(block[0])
        train_end = start - horizon
        if train_end < 100:
            raise ValueError("walk-forward training window too short after horizon purge")
        test_indices = (block if candidate_indices is None else
                        np.asarray(candidate_indices, dtype=int)[
                            (np.asarray(candidate_indices) >= int(block[0]))
                            & (np.asarray(candidate_indices) <= int(block[-1]))
                        ])
        result.append((f"walk_forward_{number}", test_indices, train_end, int(block[0]), int(block[-1])))
    return result


def _expand_signals(
    row_indices: np.ndarray,
    row_signals: np.ndarray,
    start: int,
    end: int,
) -> np.ndarray:
    """Place sparse complete-case forecasts on their original observation rows."""
    indices = np.asarray(row_indices, dtype=int)
    values = np.asarray(row_signals, dtype=float)
    if indices.ndim != 1 or values.shape != indices.shape or end < start:
        raise ValueError("sparse signal rows and values must be aligned within a valid span")
    if ((indices < start) | (indices > end)).any():
        raise ValueError("signal row lies outside the requested observation span")
    result = np.zeros(end - start + 1, dtype=float)
    result[indices - start] = values
    return result


def _simulate_sparse_signals(
    row_indices: np.ndarray,
    row_signals: np.ndarray,
    start: int,
    end: int,
    closes: np.ndarray,
    dates: np.ndarray,
    config: BacktestConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate complete-case signals on original, uncompressed Gold rows."""
    row_indices = np.asarray(row_indices, dtype=int)
    if len(row_indices):
        start = min(start, int(row_indices.min()))
        end = max(end, int(row_indices.max()))
    if start < 0 or end >= len(closes) or end >= len(dates):
        raise ValueError("backtest span falls outside the original observations")
    signals = _expand_signals(row_indices, row_signals, start, end)
    return simulate_strategy(signals, closes[start:end + 1], pd.Index(dates[start:end + 1]), config)


def _feature_groups(x: pd.DataFrame) -> dict[str, list[str]]:
    gold_core = [c for c in GOLD_CORE_FEATURES if c in x.columns]
    silver_cross = [c for c in GOLD_CROSS_ASSET_FEATURES if "silver" in c and c in x.columns]
    market_cross = [c for c in GOLD_CROSS_ASSET_FEATURES if "silver" not in c and c in x.columns]
    silver_native = [c for c in x if c.startswith("silver_")]
    market_native = [c for c in x if c.startswith("market_")]
    groups = {
        "gold_only": gold_core,
        "gold_silver": list(dict.fromkeys([*gold_core, *silver_cross, *silver_native])),
        "gold_market": list(dict.fromkeys([*gold_core, *market_cross, *market_native])),
        "all_features": list(x.columns),
    }
    if any(not groups[name] for name in groups):
        raise ValueError("dataset is missing one or more Gold/Silver/market feature groups")
    return groups


def _serialize_records(path: Path, records: list[dict[str, Any]]) -> None:
    frame = pd.DataFrame(records)
    frame.to_csv(path, index=False, float_format="%.17g")


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (str, bytes, bool, int)) or value is None:
        return value
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def _source_digest(contract: dict[str, Any]) -> str | None:
    evidence = contract.get("provenance", {}).get("evidence", {})
    if isinstance(evidence, dict):
        direct = evidence.get("source_file_sha256")
        nested = evidence.get("evidence", {})
        if isinstance(direct, str):
            return direct
        if isinstance(nested, dict) and isinstance(nested.get("source_file_sha256"), str):
            return nested["source_file_sha256"]
    return None


def _package_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def run_gold_research(
    dataset_dir: str | Path,
    output_dir: str | Path,
    *,
    horizons: tuple[int, ...] = (1, 5, 20),
    train_fraction: float = 0.8,
    time_limit: int = 60,
    include_autogluon: bool = True,
    cost_bps_per_side: float = 5.0,
    financing_bps_per_observation: float = 0.0,
    signal_mode: str = "long_short",
    position_size: float = 1.0,
    max_leverage: float = 1.0,
    bootstrap_replicates: int = 1000,
) -> dict[str, Any]:
    """Run purged walk-forward and final exploratory-holdout evaluation."""
    if any(isinstance(h, bool) or not isinstance(h, int) or h < 1 for h in horizons):
        raise ValueError("horizons must be positive integer observation counts")
    if (not 0 < train_fraction < 1 or time_limit < 1 or bootstrap_replicates < 100
            or signal_mode not in {"long_short", "long_only", "short_only"}
            or not np.isfinite(position_size) or position_size < 0
            or not np.isfinite(max_leverage) or max_leverage < 0):
        raise ValueError("invalid train fraction, model time limit, or bootstrap count")
    dataset = Path(dataset_dir)
    x, dataset_target, metadata, contract = load_dataset(dataset, mode="exploratory_unverified")
    x = x.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    if not x.columns.str.startswith(("gold_", "silver_", "market_")).all():
        raise ValueError("expected Gold, Silver, and market feature columns")
    groups = _feature_groups(x)
    if len(x.columns) != 117:
        raise ValueError(f"expected the frozen 117-feature set; found {len(x.columns)}")
    closes = pd.to_numeric(metadata["origin_gold_close"], errors="coerce").to_numpy(float)
    if not np.isfinite(closes).all() or (closes <= 0).any():
        raise ValueError("origin Gold closes must be finite and positive")
    dates = metadata["observation_date"].astype(str).to_numpy()
    n = len(x)
    complete_feature_rows = x.notna().all(axis=1).to_numpy()
    eligible_rows = np.flatnonzero(complete_feature_rows)
    if not len(eligible_rows):
        raise ValueError("no observation has complete values for all model features")
    first_complete_row = int(eligible_rows[0])
    parsed_dates = pd.to_datetime(dates, errors="coerce")
    if parsed_dates.isna().any() or parsed_dates.duplicated().any() or not parsed_dates.is_monotonic_increasing:
        raise ValueError("dataset observation dates must be unique, valid, and chronological")
    declared_next = pd.to_numeric(metadata["target_gold_close"], errors="coerce").to_numpy(float)
    if not np.allclose(declared_next[:-1], closes[1:], rtol=1e-10, atol=1e-8):
        raise ValueError("dataset target closes are not aligned to the next Gold observation")
    persisted_target = pd.to_numeric(dataset_target, errors="coerce").to_numpy(float)
    if not np.allclose(persisted_target[:-1], np.log(closes[1:] / closes[:-1]),
                       rtol=1e-9, atol=1e-10):
        raise ValueError("frozen H=1 target does not match adjacent origin Gold closes")
    boundary = int(n * train_fraction)
    holdout_split = contract.get("development_split", {})
    split_file = dataset / holdout_split.get("path", "development_split.json")
    frozen_split = json.loads(split_file.read_text(encoding="utf-8"))
    stored_boundary = int(frozen_split["final_development_split"]["evaluation_row_indices"][0])
    if not np.isclose(stored_boundary, boundary, rtol=0, atol=1):
        raise ValueError("requested train fraction is incompatible with the frozen dataset split")
    boundary = stored_boundary

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    complete_case_features = x.iloc[eligible_rows].reset_index(drop=True).copy()
    complete_case_features.insert(0, "source_row_index", eligible_rows)
    complete_case_features.insert(1, "observation_date", dates[eligible_rows])
    complete_case_features.to_csv(output / "complete_case_features.csv", index=False,
                                  float_format="%.17g")
    all_predictions: list[dict[str, Any]] = []
    model_metadata: dict[str, Any] = {}
    run_summary: dict[str, Any] = {
        **native_benchmark_metadata(),
        "status": "EXPLORATORY_UNVERIFIED_SOURCE_TIMING",
        "research_classification": "MIXED_OR_INCONCLUSIVE",
        "dataset_path": str(dataset),

        "dataset_contract_version": contract.get("contract_version"),
        "dataset_source_sha256": _source_digest(contract),
        "dataset_research_classification": contract.get("research_classification"),
        "dataset_file_fingerprints": contract.get("files", {}),
        "source_rights_status": "not recorded in the dataset contract; verify source terms before external use",
        "source_code_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__), Path(__file__).with_name("backtest.py"),
                         Path(__file__).with_name("signals.py"), Path(__file__).with_name("metrics.py"),
                         Path(__file__).with_name("gold_dataset.py"))
        },
        "runtime_environment": {
            "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "autogluon_tabular": _package_version("autogluon.tabular") if include_autogluon else None,
        },
        "train_fraction": train_fraction,
        "autogluon_time_limit_seconds_per_fold": time_limit,
        "bootstrap_replicates": bootstrap_replicates,
        "dataset_rows": n,
        "complete_case_policy": "no feature imputation; train, tune, and predict only on rows where all 117 features are present; retain original row indices for labels and execution",
        "complete_case_first_row_index": first_complete_row,
        "complete_case_start_date": dates[first_complete_row],
        "complete_case_rows_total": int(len(eligible_rows)),
        "incomplete_rows_excluded_total": int(n - len(eligible_rows)),
        "complete_case_rows_before_holdout": int(np.sum(eligible_rows < boundary)),
        "complete_case_rows_in_holdout": int(np.sum((eligible_rows >= boundary) & (eligible_rows < n))),
        "feature_count": len(x.columns),
        "feature_group_sizes": {name: len(cols) for name, cols in groups.items()},
        "feature_group_definition": {
            "gold_only": "Gold price and risk features from GOLD_CORE_FEATURES",
            "gold_silver": "Gold core plus explicitly Silver-derived cross features and Silver native features",
            "gold_market": "Gold core plus DXY/SP500/VIX cross features and market native features",
            "all_features": "all 117 snapshot columns, including macro/COT and interaction features",
        },
        "horizons": list(horizons),
        "walk_forward_method": "3 expanding chronological validation folds on complete feature rows; horizon purged in original observation indices; inner tuning tail used for threshold selection",
        "holdout_status": "exploratory; prior model runs may have inspected the existing holdout",
        "decision_timing": "features use prior labeled observation; execution assumed at next observed Gold close; source availability and close clocks remain unverified",
        "strategy_configuration": {"signal_mode": signal_mode, "position_size": position_size,
                                  "max_leverage": max_leverage},
        "execution_assumptions": {
            "entry": "next observed Gold close after feature observation",
            "exit": "H observed Gold closes after entry",
            "spread_slippage_commission": f"combined configured cost of {cost_bps_per_side} bps per side; actual components unavailable",
            "financing": f"{financing_bps_per_observation} bps per held observation; actual swap schedule unavailable",
            "contract_specification": "returns are modeled per unit of portfolio equity; XAUUSD lot size, margin, and currency conversion are unavailable",
            "annualization": "252 observed Gold rows/year assumption; treated as descriptive",
        },
        "limitations": [
            "Warehouse observation labels do not authenticate source publication or bar-completion timestamps.",
            "Transaction cost inputs are explicit scenario assumptions, not broker quotes.",
            "This is a close-price return simulation and cannot establish live executable profitability.",
            "The prior model experiments may have used the existing final holdout; it is not claimed untouched.",
        ],
    }

    for horizon in horizons:
        target_prices = pd.Series(closes).shift(-horizon).to_numpy(float)
        target = np.log(target_prices / closes)
        valid_end = n - horizon
        if valid_end <= boundary:
            raise ValueError(f"no valid evaluation rows for horizon {horizon}")
        target_end_dates = np.r_[dates[horizon:], np.full(horizon, "")]
        folds = _folds(boundary, horizon, candidate_indices=eligible_rows)
        folds.append(("exploratory_holdout", eligible_rows[(eligible_rows >= boundary) & (eligible_rows < valid_end)],
                      boundary - horizon, boundary, valid_end - 1))
        fold_bounds: dict[str, tuple[int, int]] = {}
        if include_autogluon:
            model_groups = [("ridge", name, columns) for name, columns in groups.items()]
            model_groups.append(("autogluon", "all_features", groups["all_features"]))
        else:
            model_groups = [("ridge", name, columns) for name, columns in groups.items()]

        for fold_name, test_indices, train_end, evaluation_start, evaluation_end in folds:
            test_indices = test_indices[test_indices < valid_end]
            fold_bounds[fold_name] = (evaluation_start, evaluation_end)
            if len(test_indices) == 0:
                continue
            fit_indices, tune_indices = _inner_split(
                train_end, horizon, candidate_indices=eligible_rows,
            )
            for model_name, group_name, columns in model_groups:
                key = f"{model_name}:{group_name}:H{horizon}"
                fold_id = f"{fold_name}:H{horizon}"
                x_group = x.loc[:, columns]
                fold_dir = output / "models" / key.replace(":", "_") / fold_name
                tune_pred, test_pred, details = _fit_predict(
                    model_name, x_group, target, fit_indices, tune_indices, test_indices,
                    model_dir=fold_dir, time_limit=time_limit,
                )
                tuning_span_start = int(tune_indices[0])
                tuning_span_end = train_end - 1
                selected_threshold, threshold_scores = _tune_threshold(
                    tune_pred, closes[tuning_span_start:tuning_span_end + 1],
                    dates[tuning_span_start:tuning_span_end + 1], horizon=horizon,
                    cost_bps_per_side=cost_bps_per_side,
                    financing_bps_per_observation=financing_bps_per_observation,
                    signal_mode=signal_mode, position_size=position_size,
                    max_leverage=max_leverage,
                    prediction_indices=tune_indices - tuning_span_start,
                )
                thresholds = {"selected_threshold": selected_threshold}
                # Baseline forecasts are trained only on the fit prefix.
                mean_pred = np.full(len(test_indices), float(np.mean(target[fit_indices])))
                zero_pred = np.zeros(len(test_indices))
                if model_name == "ridge":
                    record_predictions = [(model_name, test_pred)]
                else:
                    record_predictions = [(model_name, test_pred)]
                # Baselines are emitted once per fold, alongside all feature ablations.
                predictions_for_fold: list[tuple[str, str, np.ndarray, float]] = [
                    (model_name, group_name, test_pred, thresholds["selected_threshold"]),
                ]
                if model_name == "ridge" and group_name == "all_features":
                    predictions_for_fold.extend([
                        ("zero_return", "all_features", zero_pred, 0.0),
                        ("persistence_price", "all_features", zero_pred.copy(), 0.0),
                        ("historical_mean_return", "all_features", mean_pred, 0.0),
                    ])
                for local_i, row_i in enumerate(test_indices):
                    for prediction_model, prediction_group, prediction, threshold in predictions_for_fold:
                        all_predictions.append({
                            "horizon": horizon, "fold": fold_name, "fold_id": fold_id,
                            "model": prediction_model, "feature_group": prediction_group,
                            "model_identifier": f"{prediction_model}:{prediction_group}:H{horizon}",
                            "row_index": int(row_i), "feature_observation_timestamp": metadata["feature_observation_date"].iloc[row_i],
                            "prediction_creation_time": metadata["feature_observation_date"].iloc[row_i],
                            "decision_time_status": "UNVERIFIED_OBSERVATION_LABEL; assumed after feature observation close",
                            "origin_gold_timestamp": dates[row_i],
                            "origin_gold_close": closes[row_i],
                            "target_end_timestamp": target_end_dates[row_i],
                            "actual_future_gold_close": target_prices[row_i],
                            "actual_log_return": target[row_i],
                            "actual_future_return": np.expm1(target[row_i]),
                            "predicted_log_return": prediction[local_i],
                            "predicted_future_return": np.expm1(prediction[local_i]),
                            "predicted_future_gold_close": closes[row_i] * np.exp(prediction[local_i]),
                            "threshold": threshold,
                            "dataset_version": contract.get("contract_version"),
                            "dataset_source_sha256": _source_digest(contract),
                            "feature_version": "gold_all_features_lagged_v2",
                            "timing_status": "UNVERIFIED_SOURCE_CLOCKS",
                        })
                model_metadata[key + "/" + fold_name] = {
                    **details, "fit_rows": len(fit_indices), "tuning_rows": len(tune_indices),
                    "purged_rows_before_tuning": int(tune_indices[0] - fit_indices[-1] - 1),
                    "purged_rows_before_evaluation": horizon,
                    "fit_observation_range": [dates[fit_indices[0]], dates[fit_indices[-1]]],
                    "tuning_observation_range": [dates[tune_indices[0]], dates[tune_indices[-1]]],
                    "evaluation_observation_range": [dates[test_indices[0]], dates[test_indices[-1]]],
                    "preprocessing_fit_rows": "fit block only",
                    "validation_threshold": thresholds["selected_threshold"],
                    "validation_threshold_scores_net_of_costs": threshold_scores,
                    "threshold_tuning_method": "maximize net compounded return on inner tuning backtest with configured costs",
                    "feature_count": len(columns),
                }

    predictions = pd.DataFrame(all_predictions)
    if predictions.empty:
        raise RuntimeError("no predictions were produced")
    predictions.to_csv(output / "predictions.csv", index=False, float_format="%.17g")
    (output / "model_metadata.json").write_text(
        json.dumps(model_metadata, indent=2, sort_keys=True, default=str, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    forecast_rows: list[dict[str, Any]] = []
    trading_rows: list[dict[str, Any]] = []
    all_trades: list[dict[str, Any]] = []
    equity_curves: dict[str, pd.DataFrame] = {}
    for horizon in horizons:
        ph = predictions[predictions.horizon == horizon]
        for (model_name, group_name, fold_name), part in ph.groupby(["model", "feature_group", "fold"], sort=False):
            scores = forecasting_metrics(part.actual_log_return.to_numpy(float), part.predicted_log_return.to_numpy(float))
            price_error = (part.predicted_future_gold_close.to_numpy(float)
                           - part.actual_future_gold_close.to_numpy(float))
            scores["price_mae"] = float(np.mean(np.abs(price_error)))
            scores["price_rmse"] = float(np.sqrt(np.mean(price_error**2)))
            forecast_rows.append({"horizon": horizon, "fold": fold_name, "model": model_name,
                                  "feature_group": group_name, **scores})
        for (model_name, group_name), part in ph.groupby(["model", "feature_group"], sort=False):
            # Report walk-forward folds and final holdout separately.
            for segment, segment_rows in part.groupby(part.fold.eq("exploratory_holdout").map({True: "exploratory_holdout", False: "walk_forward"})):
                segment_rows = segment_rows.sort_values("row_index")
                if segment_rows.empty:
                    continue
                index = segment_rows.row_index.to_numpy(int)
                signal = forecast_to_signal(segment_rows.predicted_log_return.to_numpy(float),
                                            threshold=0.0, mode=signal_mode,
                                            position_size=position_size, max_leverage=max_leverage)
                # Apply each fold's threshold selected on its own earlier tuning block.
                if model_name not in {"zero_return", "persistence_price", "historical_mean_return"}:
                    signal = np.where(
                        np.expm1(segment_rows.predicted_log_return.to_numpy(float)) > segment_rows.threshold.to_numpy(float),
                        1.0,
                        np.where(np.expm1(segment_rows.predicted_log_return.to_numpy(float)) < -segment_rows.threshold.to_numpy(float), -1.0, 0.0),
                    )
                    if signal_mode == "long_only":
                        signal = np.maximum(signal, 0.0)
                    elif signal_mode == "short_only":
                        signal = np.minimum(signal, 0.0)
                    signal *= min(position_size, max_leverage)
                if segment == "exploratory_holdout":
                    span_start, span_end = boundary, valid_end - 1
                else:
                    fold_names = segment_rows.fold.unique().tolist()
                    span_start = min(fold_bounds[name][0] for name in fold_names)
                    span_end = max(fold_bounds[name][1] for name in fold_names)
                config = BacktestConfig(horizon, cost_bps_per_side, financing_bps_per_observation,
                                        position_size, max_leverage)
                curve, trades = _simulate_sparse_signals(
                    index, signal, span_start, span_end, closes, dates, config,
                )
                metrics = trading_metrics(curve, trades, annualization_periods=252)
                daily = pd.to_numeric(curve.equity, errors="coerce").dropna().pct_change().dropna().to_numpy(float)
                if len(daily) >= 2:
                    metrics["net_return_block_bootstrap_ci"] = block_bootstrap_mean_ci(
                        daily, replicates=bootstrap_replicates,
                        seed=1729 + horizon + len(model_name) + len(group_name),
                    )
                trading_rows.append({"horizon": horizon, "segment": segment, "model": model_name,
                                     "feature_group": group_name, **metrics})
                curve["horizon"] = horizon
                curve["segment"] = segment
                curve["model"] = model_name
                curve["feature_group"] = group_name
                equity_curves[f"{horizon}_{segment}_{model_name}_{group_name}"] = curve
                if len(trades):
                    trades["horizon"] = horizon
                    trades["segment"] = segment
                    trades["model"] = model_name
                    trades["feature_group"] = group_name
                    all_trades.extend(trades.to_dict(orient="records"))

        # Keep per-fold trading outcomes visible in addition to pooled WFO results.
        for (model_name, group_name, fold_name), part in ph[ph.fold.str.startswith("walk_forward_")].groupby(
            ["model", "feature_group", "fold"], sort=False
        ):
            part = part.sort_values("row_index")
            idx = part.row_index.to_numpy(int)
            ret = np.expm1(part.predicted_log_return.to_numpy(float))
            threshold = part.threshold.to_numpy(float)
            signal = np.where(ret > threshold, 1.0, np.where(ret < -threshold, -1.0, 0.0))
            if model_name not in {"zero_return", "persistence_price", "historical_mean_return"}:
                if signal_mode == "long_only":
                    signal = np.maximum(signal, 0.0)
                elif signal_mode == "short_only":
                    signal = np.minimum(signal, 0.0)
                signal *= min(position_size, max_leverage)
            fold_start, fold_end = fold_bounds[fold_name]
            curve, trades = _simulate_sparse_signals(
                idx, signal, fold_start, fold_end, closes, dates,
                BacktestConfig(horizon, cost_bps_per_side, financing_bps_per_observation,
                               position_size, max_leverage),
            )
            trading_rows.append({"horizon": horizon, "segment": "walk_forward_fold", "fold": fold_name,
                                 "model": model_name, "feature_group": group_name,
                                 **trading_metrics(curve, trades, annualization_periods=252)})

    # Executable technical baselines use only previous closes and identical costs.
    for horizon in horizons:
        part = predictions[(predictions.horizon == horizon)
                           & (predictions.fold == "exploratory_holdout")
                           & (predictions.model == "zero_return")].sort_values("row_index")
        if len(part) < 2:
            continue
        hold_start, hold_end = boundary, n - horizon - 1
        technical_closes = closes[hold_start:hold_end + 1]
        technical_dates = dates[hold_start:hold_end + 1]
        for strategy, momentum in (("momentum", True), ("mean_reversion", False)):
            signal = technical_benchmark_signals(technical_closes, momentum=momentum)
            curve, trades = simulate_strategy(
                signal, technical_closes, pd.Index(technical_dates),
                BacktestConfig(horizon, cost_bps_per_side, financing_bps_per_observation,
                               position_size, max_leverage),
            )
            trading_rows.append({"horizon": horizon, "segment": "exploratory_holdout",
                                 "model": strategy, "feature_group": "technical_benchmark",
                                 **trading_metrics(curve, trades, annualization_periods=252)})
            curve["horizon"] = horizon
            curve["segment"] = "exploratory_holdout"
            curve["model"] = strategy
            curve["feature_group"] = "technical_benchmark"
            equity_curves[f"{horizon}_exploratory_holdout_{strategy}_technical_benchmark"] = curve
            if len(trades):
                trades["horizon"] = horizon
                trades["segment"] = "exploratory_holdout"
                trades["model"] = strategy
                trades["feature_group"] = "technical_benchmark"
                all_trades.extend(trades.to_dict(orient="records"))
        # Buy and hold uses the same next-observation close and round-trip costs.
        gross_ratio = closes[hold_end] / closes[hold_start]
        one_side_cost = cost_bps_per_side / 10_000.0
        financing_per_observation = financing_bps_per_observation / 10_000.0
        financing_multiplier = (1.0 - financing_per_observation) ** np.arange(hold_end - hold_start + 1)
        hold_curve = pd.DataFrame({
            "date": dates[hold_start:hold_end + 1],
            "equity": (closes[hold_start:hold_end + 1] / closes[hold_start]) * (1.0 - one_side_cost) * financing_multiplier,
            "position": 1.0, "cash_balance": 0.0,
            "position_notional": (closes[hold_start:hold_end + 1] / closes[hold_start]) * (1.0 - one_side_cost) * financing_multiplier,
        })
        hold_curve.loc[hold_curve.index[-1], "equity"] *= (1.0 - one_side_cost)
        hold_curve.loc[hold_curve.index[-1], "position_notional"] *= (1.0 - one_side_cost)
        hold_trade = pd.DataFrame([{
            "net_return_on_entry_equity": float(hold_curve.equity.iloc[-1] - 1.0),
            "holding_observations": hold_end - hold_start, "exposure": 1.0,
            "cost_bps_per_side": cost_bps_per_side,
            "financing_bps_per_observation": financing_bps_per_observation,
        }])
        hold_metrics = trading_metrics(hold_curve, hold_trade, annualization_periods=252)
        hold_metrics["gross_buy_hold_return"] = float(gross_ratio - 1.0)
        trading_rows.append({"horizon": horizon, "segment": "exploratory_holdout",
                             "model": "buy_and_hold_gold", "feature_group": "price_benchmark", **hold_metrics})
        hold_curve["horizon"] = horizon
        hold_curve["segment"] = "exploratory_holdout"
        hold_curve["model"] = "buy_and_hold_gold"
        hold_curve["feature_group"] = "price_benchmark"
        equity_curves[f"{horizon}_exploratory_holdout_buy_and_hold_gold_price_benchmark"] = hold_curve

    forecast_table = pd.DataFrame(forecast_rows)
    trading_table = pd.DataFrame(trading_rows)
    forecast_table.to_csv(output / "forecast_metrics.csv", index=False)
    trading_table.to_csv(output / "trading_metrics.csv", index=False)
    pd.DataFrame(all_trades).to_csv(output / "trades.csv", index=False, float_format="%.17g")
    if equity_curves:
        pd.concat(equity_curves.values(), ignore_index=True).to_csv(output / "equity_curves.csv", index=False)

    cost_sensitivity = []
    for horizon in horizons:
        for model_name, group in (("autogluon", "all_features"), ("ridge", "gold_only"),
                                  ("ridge", "gold_silver"), ("ridge", "gold_market"),
                                  ("ridge", "all_features")):
            chosen = predictions[(predictions.horizon == horizon)
                                 & predictions.fold.eq("exploratory_holdout")
                                 & predictions.model.eq(model_name)
                                 & predictions.feature_group.eq(group)].sort_values("row_index")
            if chosen.empty:
                continue
            idx = chosen.row_index.to_numpy(int)
            ret = np.expm1(chosen.predicted_log_return.to_numpy(float))
            threshold = chosen.threshold.to_numpy(float)
            signal = np.where(ret > threshold, 1.0, np.where(ret < -threshold, -1.0, 0.0))
            if signal_mode == "long_only":
                signal = np.maximum(signal, 0.0)
            elif signal_mode == "short_only":
                signal = np.minimum(signal, 0.0)
            signal *= min(position_size, max_leverage)
            hold_start, hold_end = boundary, n - horizon - 1
            for cost in (0.0, 5.0, 10.0, 20.0):
                curve, trades = _simulate_sparse_signals(
                    idx, signal, hold_start, hold_end, closes, dates,
                    BacktestConfig(horizon, cost, financing_bps_per_observation,
                                   position_size, max_leverage),
                )
                cost_sensitivity.append({"horizon": horizon, "model": model_name, "feature_group": group,
                                         "cost_bps_per_side": cost,
                                         **trading_metrics(curve, trades, annualization_periods=252)})
    pd.DataFrame(cost_sensitivity).to_csv(output / "cost_sensitivity.csv", index=False)

    threshold_sensitivity = []
    for horizon in horizons:
        candidates = predictions[(predictions.horizon == horizon)
                                 & predictions.fold.eq("exploratory_holdout")
                                 & ~predictions.model.isin(["zero_return", "persistence_price", "historical_mean_return"])]
        for (model_name, group_name), part in candidates.groupby(["model", "feature_group"]):
            part = part.sort_values("row_index")
            idx = part.row_index.to_numpy(int)
            arithmetic = np.expm1(part.predicted_log_return.to_numpy(float))
            for threshold in (0.0, 0.0025, 0.005, 0.01):
                signal = np.where(arithmetic > threshold, 1.0,
                                  np.where(arithmetic < -threshold, -1.0, 0.0))
                if signal_mode == "long_only":
                    signal = np.maximum(signal, 0.0)
                elif signal_mode == "short_only":
                    signal = np.minimum(signal, 0.0)
                signal *= min(position_size, max_leverage)
                hold_start, hold_end = boundary, n - horizon - 1
                curve, trades = _simulate_sparse_signals(
                    idx, signal, hold_start, hold_end, closes, dates,
                    BacktestConfig(horizon, cost_bps_per_side, financing_bps_per_observation,
                                   position_size, max_leverage),
                )
                threshold_sensitivity.append({
                    "horizon": horizon, "model": model_name, "feature_group": group_name,
                    "threshold_arithmetic_return": threshold,
                    **trading_metrics(curve, trades, annualization_periods=252),
                })
    pd.DataFrame(threshold_sensitivity).to_csv(output / "threshold_sensitivity.csv", index=False)

    period_rows = []
    eval_predictions = predictions[predictions.fold.eq("exploratory_holdout")].copy()
    eval_predictions["year"] = pd.to_datetime(eval_predictions.origin_gold_timestamp).dt.year
    for (h, model_name, group_name, year), part in eval_predictions.groupby(
        ["horizon", "model", "feature_group", "year"]
    ):
        if len(part) >= 2:
            period_rows.append({"horizon": h, "model": model_name, "feature_group": group_name,
                                "period": str(year), **forecasting_metrics(
                                    part.actual_log_return.to_numpy(float),
                                    part.predicted_log_return.to_numpy(float))})
    log_returns = np.r_[0.0, np.diff(np.log(closes))]
    trailing_vol = pd.Series(log_returns).rolling(20, min_periods=10).std().shift(1).to_numpy()
    training_vol_median = float(np.nanmedian(trailing_vol[:boundary]))
    eval_predictions["row_index"] = eval_predictions.row_index.astype(int)
    eval_predictions["volatility_regime"] = np.where(
        trailing_vol[eval_predictions.row_index.to_numpy(int)] > training_vol_median,
        "high_volatility", "low_volatility",
    )
    for (h, model_name, group_name, regime), part in eval_predictions.groupby(
        ["horizon", "model", "feature_group", "volatility_regime"]
    ):
        if len(part) >= 2:
            period_rows.append({"horizon": h, "model": model_name, "feature_group": group_name,
                                "period": regime, **forecasting_metrics(
                                    part.actual_log_return.to_numpy(float),
                                    part.predicted_log_return.to_numpy(float))})
    pd.DataFrame(period_rows).to_csv(output / "period_and_volatility_metrics.csv", index=False)

    regime_trading_rows = []
    date_index = pd.Index(dates)
    for curve in equity_curves.values():
        if curve.segment.iloc[0] != "exploratory_holdout":
            continue
        sample = curve.dropna(subset=["equity"]).sort_values("date").copy()
        if len(sample) < 2:
            continue
        row_positions = date_index.get_indexer(sample.date.astype(str))
        sample["regime"] = np.where(trailing_vol[row_positions] > training_vol_median,
                                    "high_volatility", "low_volatility")
        sample["daily_return"] = sample.equity.to_numpy(float) / np.r_[1.0, sample.equity.to_numpy(float)[:-1]] - 1.0
        for regime, rows in sample.groupby("regime"):
            values = rows.daily_return.to_numpy(float)
            drawdown = rows.equity.to_numpy(float) / np.maximum.accumulate(rows.equity.to_numpy(float)) - 1.0
            regime_trading_rows.append({
                "horizon": int(curve.horizon.iloc[0]), "model": curve.model.iloc[0],
                "feature_group": curve.feature_group.iloc[0], "volatility_regime": regime,
                "observations": len(rows), "net_compounded_return": float(np.prod(1.0 + values) - 1.0),
                "mean_observation_return": float(values.mean()),
                "maximum_drawdown_within_regime": float(drawdown.min()),
                "exposure_fraction": float((rows.position.fillna(0) != 0).mean()),
            })
    pd.DataFrame(regime_trading_rows).to_csv(output / "trading_by_volatility_regime.csv", index=False)

    annual_trading_rows = []
    for curve in equity_curves.values():
        if curve.segment.iloc[0] != "exploratory_holdout":
            continue
        sample = curve.dropna(subset=["equity"]).sort_values("date").copy()
        if len(sample) < 2:
            continue
        sample["year"] = pd.to_datetime(sample.date).dt.year
        sample["daily_return"] = sample.equity.to_numpy(float) / np.r_[1.0, sample.equity.to_numpy(float)[:-1]] - 1.0
        for year, rows in sample.groupby("year"):
            eq = rows.equity.to_numpy(float)
            annual_trading_rows.append({
                "horizon": int(curve.horizon.iloc[0]), "model": curve.model.iloc[0],
                "feature_group": curve.feature_group.iloc[0], "year": int(year),
                "observations": len(rows),
                "net_compounded_return": float(np.prod(1.0 + rows.daily_return.to_numpy(float)) - 1.0),
                "maximum_drawdown_within_year": float(np.min(eq / np.maximum.accumulate(eq) - 1.0)),
                "exposure_fraction": float((rows.position.fillna(0) != 0).mean()),
            })
    pd.DataFrame(annual_trading_rows).to_csv(output / "trading_by_calendar_year.csv", index=False)

    comparisons = []
    for horizon in horizons:
        benchmark = equity_curves.get(f"{horizon}_exploratory_holdout_buy_and_hold_gold_price_benchmark")
        if benchmark is None:
            continue
        benchmark_returns = benchmark.set_index("date")["equity"].astype(float)
        benchmark_returns = benchmark_returns / benchmark_returns.shift(1) - 1.0
        if len(benchmark_returns):
            benchmark_returns.iloc[0] = float(benchmark.equity.iloc[0] - 1.0)
        for candidate in equity_curves.values():
            if (candidate.horizon.iloc[0] != horizon or candidate.segment.iloc[0] != "exploratory_holdout"
                    or candidate.model.iloc[0] not in {"ridge", "autogluon", "momentum", "mean_reversion"}
                    or (candidate.model.iloc[0] == "ridge" and candidate.feature_group.iloc[0] != "all_features")):
                continue
            candidate_returns = candidate.set_index("date")["equity"].astype(float)
            candidate_returns = candidate_returns / candidate_returns.shift(1) - 1.0
            if len(candidate_returns):
                candidate_returns.iloc[0] = float(candidate.equity.iloc[0] - 1.0)
            paired = pd.concat([candidate_returns.rename("candidate"),
                                benchmark_returns.rename("benchmark")], axis=1).dropna()
            if len(paired) < 20:
                continue
            test = block_bootstrap_mean_test(
                (paired.candidate - paired.benchmark).to_numpy(float),
                replicates=bootstrap_replicates, seed=2718 + horizon + len(comparisons),
            )
            comparisons.append({"horizon": horizon, "model": candidate.model.iloc[0],
                                "feature_group": candidate.feature_group.iloc[0], **test})
    if comparisons:
        adjusted = holm_adjust([row["p_value_unadjusted"] for row in comparisons])
        for row, adjusted_p in zip(comparisons, adjusted):
            row["p_value_holm_adjusted"] = adjusted_p
    pd.DataFrame(comparisons).to_csv(output / "benchmark_inference.csv", index=False)

    if all_trades:
        trade_frame = pd.DataFrame(all_trades)
        attribution_rows = []
        for (horizon, segment, model_name, group_name), trades_part in trade_frame.groupby(
                ["horizon", "segment", "model", "feature_group"], sort=False):
            components = trade_log_return_attribution(trades_part, closes, pd.Index(dates))
            curve = equity_curves[f"{horizon}_{segment}_{model_name}_{group_name}"]
            valid_equity = pd.to_numeric(curve.equity, errors="coerce").dropna()
            portfolio_log = float(np.log(valid_equity.iloc[-1])) if len(valid_equity) and valid_equity.iloc[-1] > 0 else float("nan")
            attribution_rows.append({
                "horizon": horizon, "segment": segment, "model": model_name,
                "feature_group": group_name, "trades": len(trades_part),
                "mean_net_trade_return": float(trades_part.net_return_on_entry_equity.mean()),
                **components,
                "equity_curve_total_log_return": portfolio_log,
                "reconstruction_error": portfolio_log - components["reconstructed_total_log_return"],
            })
        attribution = pd.DataFrame(attribution_rows)
        attribution.to_csv(output / "long_short_attribution.csv", index=False)

    ablation_rows = []
    for horizon in horizons:
        for group_name in groups:
            forecast_row = forecast_table[(forecast_table.horizon == horizon)
                                          & forecast_table.fold.eq("exploratory_holdout")
                                          & forecast_table.model.eq("ridge")
                                          & forecast_table.feature_group.eq(group_name)]
            trade_row = trading_table[(trading_table.horizon == horizon)
                                      & trading_table.segment.eq("exploratory_holdout")
                                      & trading_table.model.eq("ridge")
                                      & trading_table.feature_group.eq(group_name)]
            if len(forecast_row) and len(trade_row):
                ablation_rows.append({"horizon": horizon, "feature_group": group_name,
                                      "feature_count": len(groups[group_name]),
                                      "return_rmse": float(forecast_row.return_rmse.iloc[0]),
                                      "price_rmse": float(forecast_row.price_rmse.iloc[0]),
                                      "net_cumulative_return": float(trade_row.net_cumulative_return.iloc[0]),
                                      "sharpe_ratio": _json_safe(trade_row.sharpe_ratio.iloc[0])})
    ablation_table = pd.DataFrame(ablation_rows)
    ablation_table.to_csv(output / "feature_group_comparison.csv", index=False)

    _write_return_visuals(output, equity_curves)

    run_summary["forecast_metrics"] = forecast_table.to_dict(orient="records")
    run_summary["trading_metrics"] = trading_table.to_dict(orient="records")
    run_summary["cost_sensitivity_rows"] = len(cost_sensitivity)
    run_summary["threshold_sensitivity_rows"] = len(threshold_sensitivity)
    run_summary["paired_benchmark_comparisons"] = comparisons
    holdout_forecasts = forecast_table[forecast_table.fold.eq("exploratory_holdout")]
    holdout_trading = trading_table[trading_table.segment.eq("exploratory_holdout")]
    question_answers = {}
    for horizon in horizons:
        ag = holdout_forecasts[(holdout_forecasts.horizon == horizon)
                               & holdout_forecasts.model.eq("autogluon")]
        zero = holdout_forecasts[(holdout_forecasts.horizon == horizon)
                                 & holdout_forecasts.model.eq("zero_return")]
        ag_trade = holdout_trading[(holdout_trading.horizon == horizon)
                                   & holdout_trading.model.eq("autogluon")]
        hold = holdout_trading[(holdout_trading.horizon == horizon)
                               & holdout_trading.model.eq("buy_and_hold_gold")]
        question_answers[str(horizon)] = {
            "autogluon_return_rmse": float(ag.return_rmse.iloc[0]) if len(ag) else None,
            "zero_return_rmse": float(zero.return_rmse.iloc[0]) if len(zero) else None,
            "autogluon_rmse_beats_zero_return": bool(ag.return_rmse.iloc[0] < zero.return_rmse.iloc[0]) if len(ag) and len(zero) else None,
            "autogluon_net_return_after_costs": float(ag_trade.net_cumulative_return.iloc[0]) if len(ag_trade) else None,
            "buy_and_hold_net_return_after_costs": float(hold.net_cumulative_return.iloc[0]) if len(hold) else None,
            "autogluon_risk_adjusted_score": _json_safe(ag_trade.sharpe_ratio.iloc[0]) if len(ag_trade) else None,
        }
    silver_effects = []
    for horizon in horizons:
        rows = ablation_table[ablation_table.horizon == horizon].set_index("feature_group")
        if {"gold_only", "gold_silver"}.issubset(rows.index):
            silver_effects.append({"horizon": horizon,
                                   "gold_silver_minus_gold_only_return_rmse": float(rows.loc["gold_silver", "return_rmse"] - rows.loc["gold_only", "return_rmse"])})
    fold_stability = {}
    for horizon in horizons:
        ag_folds = forecast_table[(forecast_table.horizon == horizon)
                                  & forecast_table.fold.str.startswith("walk_forward_")
                                  & forecast_table.model.eq("autogluon")]
        strategy_folds = trading_table[(trading_table.horizon == horizon)
                                       & trading_table.segment.eq("walk_forward_fold")
                                       & trading_table.model.eq("autogluon")]
        fold_stability[str(horizon)] = {
            "autogluon_return_rmse_by_fold": dict(zip(ag_folds.fold, ag_folds.return_rmse.astype(float))),
            "autogluon_positive_net_folds": int((strategy_folds.net_cumulative_return > 0).sum()),
            "autogluon_total_folds": int(len(strategy_folds)),
        }
    ag_sharpes = holdout_trading[holdout_trading.model.eq("autogluon")].dropna(subset=["sharpe_ratio"])
    most_useful_horizon = (int(ag_sharpes.loc[ag_sharpes.sharpe_ratio.idxmax(), "horizon"])
                           if len(ag_sharpes) else None)
    statistically_outperforms = any(
        item.get("p_value_holm_adjusted", 1.0) < 0.05 and item.get("mean_difference", 0.0) > 0
        for item in comparisons
    )
    run_summary["research_questions"] = {
        "forecasting_vs_simple_baselines": question_answers,
        "economic_value_after_costs": {str(h): row["autogluon_net_return_after_costs"]
                                        for h, row in question_answers.items()},
        "risk_adjusted_vs_buy_and_hold": {
            "paired_block_bootstrap_holm_adjusted_outperformance_detected": statistically_outperforms,
            "evidence": "No significant outperformance is detected after correction; see benchmark_inference.csv."
            if not statistically_outperforms else
            "At least one adjusted comparison is positive and significant; results remain exploratory due to timing uncertainty.",
        },
        "walk_forward_stability": fold_stability,
        "horizon_comparison": {"autogluon_highest_exploratory_holdout_sharpe_horizon": most_useful_horizon,
                               "horizon_scores": question_answers,
                               "interpretation": "Descriptive holdout ranking only; no horizon is validated for live trading."},
        "silver_incremental_value": silver_effects,
        "cost_and_threshold_sensitivity": "See cost_sensitivity.csv and threshold_sensitivity.csv.",
        "volatility_regime_performance": "See period_and_volatility_metrics.csv and trading_by_volatility_regime.csv.",
        "trading_by_calendar_year": "See trading_by_calendar_year.csv and monthly_returns.csv.",
        "conclusion": "BLOCKED_BY_DATA_OR_VALIDATION because point-in-time source clocks and executable XAUUSD trading costs are not verified.",
    }
    run_summary["prediction_rows"] = len(predictions)
    run_summary["model_runs"] = model_metadata
    classification = "BLOCKED_BY_DATA_OR_VALIDATION"
    run_summary["research_classification"] = classification
    (output / "research_report.json").write_text(
        json.dumps(_json_safe(run_summary), indent=2, sort_keys=True, default=str, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    _write_report(output, run_summary, forecast_table, trading_table, predictions, equity_curves)
    artifacts = {}
    for path in sorted(output.rglob("*")):
        if not path.is_file() or path.name == "manifest.json":
            continue
        artifacts[path.relative_to(output).as_posix()] = {
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    (output / "manifest.json").write_text(
        json.dumps({"status": run_summary["status"], "artifacts": artifacts},
                   indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return {"output_dir": output, "summary": run_summary}


def _write_report(
    output: Path,
    summary: dict[str, Any],
    forecast: pd.DataFrame,
    trading: pd.DataFrame,
    predictions: pd.DataFrame,
    curves: dict[str, pd.DataFrame],
) -> None:
    lines = [
        "# Gold return and trading research", "",
        f"Classification: **{summary['research_classification']}**", "",
        "Status: **exploratory; source timing unverified; not validated for trading**.", "",
        "## Forecasting results", "",
        forecast.to_markdown(index=False) if len(forecast) else "No forecasting rows.", "",
        "## Trading results", "",
        trading.to_markdown(index=False) if len(trading) else "No trading rows.", "",
        "## Assumptions and limitations", "",
        *[f"- {text}" for text in summary["limitations"]], "",
        "## Answers to the research questions", "",
        *[f"- **{question.replace('_', ' ').title()}:** {answer}"
          for question, answer in summary.get("research_questions", {}).items()], "",
        "## Generated figures", "",
        *[f"- [{name}]({name})" for name in (
            "equity_and_drawdown.png", "strategy_returns_rolling_sharpe.png",
            "monthly_return_heatmap.png", "trade_pnl_distribution.png",
            "forecast_scatter_h1.png", "forecast_scatter_h5.png", "forecast_scatter_h20.png",
            "cost_sensitivity.png", "threshold_sensitivity.png",
            "feature_group_ablation.png", "forecast_error_by_horizon.png",
        ) if (output / name).exists()], "",
        "Execution and cost assumptions are recorded in research_report.json. The holdout is exploratory, and no profitability claim is made.",
        "",
        "## Detailed output files", "",
        *[f"- [{name}]({name})" for name in (
            "predictions.csv", "forecast_metrics.csv", "trading_metrics.csv",
            "feature_group_comparison.csv", "cost_sensitivity.csv", "threshold_sensitivity.csv",
            "benchmark_inference.csv", "trading_by_calendar_year.csv",
            "trading_by_volatility_regime.csv", "long_short_attribution.csv", "trades.csv",
            "equity_curves.csv", "model_metadata.json", "manifest.json",
        ) if (output / name).exists()],
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for horizon in sorted(predictions.horizon.unique()):
        selected = predictions[(predictions.horizon == horizon)
                               & predictions.fold.eq("exploratory_holdout")
                               & predictions.model.eq("autogluon")]
        if selected.empty:
            selected = predictions[(predictions.horizon == horizon)
                                   & predictions.fold.eq("exploratory_holdout")
                                   & predictions.model.eq("ridge")
                                   & predictions.feature_group.eq("all_features")]
        if selected.empty:
            continue
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.scatter(selected.actual_log_return, selected.predicted_log_return, s=8, alpha=0.5)
        limits = [min(selected.actual_log_return.min(), selected.predicted_log_return.min()),
                  max(selected.actual_log_return.max(), selected.predicted_log_return.max())]
        ax.plot(limits, limits, color="black", linewidth=1)
        ax.set(title=f"H={horizon}: predicted vs actual log return (exploratory holdout)",
               xlabel="Actual log return", ylabel="Predicted log return")
        fig.tight_layout()
        fig.savefig(output / f"forecast_scatter_h{horizon}.png", dpi=150)
        plt.close(fig)


def _write_return_visuals(output: Path, curves: dict[str, pd.DataFrame]) -> None:
    """Create monthly returns, rolling Sharpe, and trade-P&L diagnostic plots."""
    preferred = [frame for frame in curves.values()
                 if frame.segment.iloc[0] == "exploratory_holdout"
                 and ((frame.model.iloc[0] in {"ridge", "autogluon"}
                       and frame.feature_group.iloc[0] == "all_features")
                      or frame.model.iloc[0] == "buy_and_hold_gold")]
    if not preferred:
        return
    monthly_records = []
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for frame in preferred:
        clean = frame.loc[:, ["date", "equity"]].copy()
        clean["date"] = pd.to_datetime(clean.date)
        clean = clean.dropna().sort_values("date").set_index("date")
        clean["return"] = clean.equity.pct_change(fill_method=None)
        monthly = clean["equity"].resample("ME").last().pct_change(fill_method=None)
        if len(monthly):
            monthly.iloc[0] = clean.equity.iloc[0] - 1.0
        label = f"{frame.model.iloc[0]} H{frame.horizon.iloc[0]}"
        for stamp, value in monthly.dropna().items():
            monthly_records.append({"strategy": label, "year": stamp.year,
                                    "month": stamp.month, "return": float(value)})
        daily = clean["return"].dropna()
        rolling_mean = daily.rolling(63, min_periods=20).mean()
        rolling_std = daily.rolling(63, min_periods=20).std(ddof=1)
        axes[0].plot(clean.index, clean.equity, label=label)
        axes[1].plot(daily.index, rolling_mean / rolling_std * np.sqrt(252), label=label)
    axes[0].set_ylabel("Equity (start=1)")
    axes[0].legend(ncol=2)
    axes[1].set_ylabel("63 observation rolling Sharpe")
    axes[1].legend(ncol=2)
    fig.tight_layout()
    fig.savefig(output / "strategy_returns_rolling_sharpe.png", dpi=150)
    plt.close(fig)

    monthly_frame = pd.DataFrame(monthly_records)
    if len(monthly_frame):
        monthly_frame.to_csv(output / "monthly_returns.csv", index=False)
        pivot = monthly_frame.pivot_table(index="year", columns="month", values="return", aggfunc="mean")
        fig, ax = plt.subplots(figsize=(11, max(3, len(pivot) * 0.5)))
        matrix = pivot.reindex(columns=range(1, 13)).to_numpy(float)
        image = ax.imshow(matrix, aspect="auto", cmap="RdYlGn", vmin=-0.15, vmax=0.15)
        ax.set_xticks(range(12), labels=["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
        ax.set_yticks(range(len(pivot.index)), labels=pivot.index.astype(str))
        ax.set_title("Monthly strategy returns (exploratory holdout)")
        fig.colorbar(image, ax=ax, label="Monthly return")
        fig.tight_layout()
        fig.savefig(output / "monthly_return_heatmap.png", dpi=150)
        plt.close(fig)
    trade_path = output / "trades.csv"
    if trade_path.exists():
        trades = pd.read_csv(trade_path)
        if "net_return_on_entry_equity" in trades and len(trades):
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.hist(trades.net_return_on_entry_equity, bins=40, color="#587ca3", alpha=0.85)
            ax.axvline(0, color="black", linewidth=1)
            ax.set(title="Trade P&L distribution after configured costs",
                   xlabel="Net return on entry equity", ylabel="Trades")
            fig.tight_layout()
            fig.savefig(output / "trade_pnl_distribution.png", dpi=150)
            plt.close(fig)
    for filename, value_column, x_column, title, output_name in (
        ("cost_sensitivity.csv", "net_cumulative_return", "cost_bps_per_side",
         "Transaction-cost sensitivity", "cost_sensitivity.png"),
        ("threshold_sensitivity.csv", "net_cumulative_return", "threshold_arithmetic_return",
         "Signal-threshold sensitivity", "threshold_sensitivity.png"),
    ):
        source = output / filename
        if source.exists():
            frame = pd.read_csv(source)
            if len(frame):
                fig, ax = plt.subplots(figsize=(9, 4))
                for (model, group, horizon), rows in frame.groupby(["model", "feature_group", "horizon"]):
                    ax.plot(rows[x_column], rows[value_column], marker="o",
                            label=f"{model} {group} H{horizon}")
                ax.axhline(0, color="black", linewidth=0.8)
                ax.set(title=title, xlabel=x_column.replace("_", " "), ylabel="Net cumulative return")
                ax.legend(fontsize=7, ncol=2)
                fig.tight_layout()
                fig.savefig(output / output_name, dpi=150)
                plt.close(fig)

    ablation_path = output / "feature_group_comparison.csv"
    if ablation_path.exists():
        ablation = pd.read_csv(ablation_path)
        if len(ablation):
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            for horizon, rows in ablation.groupby("horizon"):
                axes[0].plot(rows.feature_group, rows.return_rmse, marker="o", label=f"H{horizon}")
                axes[1].plot(rows.feature_group, rows.net_cumulative_return, marker="o", label=f"H{horizon}")
            axes[0].set_ylabel("Return RMSE")
            axes[1].set_ylabel("Net cumulative return")
            axes[1].axhline(0, color="black", linewidth=0.8)
            for ax in axes:
                ax.tick_params(axis="x", rotation=35)
                ax.legend()
            fig.suptitle("Ridge feature-group ablation (exploratory holdout)")
            fig.tight_layout()
            fig.savefig(output / "feature_group_ablation.png", dpi=150)
            plt.close(fig)

    metrics_path = output / "forecast_metrics.csv"
    if metrics_path.exists():
        metrics = pd.read_csv(metrics_path)
        metrics = metrics[metrics.fold.eq("exploratory_holdout")]
        if len(metrics):
            fig, axes = plt.subplots(1, 2, figsize=(11, 4))
            for (model, group), rows in metrics.groupby(["model", "feature_group"]):
                label = f"{model}:{group}"
                axes[0].plot(rows.horizon, rows.return_mae, marker="o", label=label)
                axes[1].plot(rows.horizon, rows.directional_accuracy, marker="o", label=label)
            axes[0].set_ylabel("Return MAE")
            axes[1].set_ylabel("Directional accuracy")
            for ax in axes:
                ax.set_xlabel("Forecast horizon (Gold observations)")
                ax.legend(fontsize=6, ncol=2)
            fig.tight_layout()
            fig.savefig(output / "forecast_error_by_horizon.png", dpi=150)
            plt.close(fig)
    if curves:
        frame = pd.concat(curves.values(), ignore_index=True)
        chosen = frame[(frame.segment == "exploratory_holdout")
                       & frame.model.isin(["ridge", "autogluon"])
                       & frame.feature_group.eq("all_features")]
        if len(chosen):
            fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
            for (horizon, model), group in chosen.groupby(["horizon", "model"]):
                group = group.sort_values("date")
                axes[0].plot(group.date, group.equity, label=f"{model} H{horizon}")
                eq = group.equity.to_numpy(float)
                valid = np.isfinite(eq)
                peak = np.maximum.accumulate(np.where(valid, eq, np.nan))
                axes[1].plot(group.date, eq / peak - 1, label=f"{model} H{horizon}")
            axes[0].set_ylabel("Equity (start=1)")
            axes[0].legend(ncol=2)
            axes[1].set_ylabel("Drawdown")
            axes[1].legend(ncol=2)
            fig.tight_layout()
            fig.savefig(output / "equity_and_drawdown.png", dpi=150)
            plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 5, 20])
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--time-limit", type=int, default=60)
    parser.add_argument("--skip-autogluon", action="store_true")
    parser.add_argument("--cost-bps-per-side", type=float, default=5.0)
    parser.add_argument("--financing-bps-per-observation", type=float, default=0.0)
    parser.add_argument("--signal-mode", choices=("long_short", "long_only", "short_only"), default="long_short")
    parser.add_argument("--position-size", type=float, default=1.0)
    parser.add_argument("--max-leverage", type=float, default=1.0)
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    args = parser.parse_args(argv)
    result = run_gold_research(
        args.dataset, args.output, horizons=tuple(args.horizons),

        train_fraction=args.train_fraction, time_limit=args.time_limit,
        include_autogluon=not args.skip_autogluon,
        cost_bps_per_side=args.cost_bps_per_side,
        financing_bps_per_observation=args.financing_bps_per_observation,
        signal_mode=args.signal_mode, position_size=args.position_size,
        max_leverage=args.max_leverage,
        bootstrap_replicates=args.bootstrap_replicates,
    )
    print(json.dumps({"output_dir": str(result["output_dir"]),
                      "research_classification": result["summary"]["research_classification"],
                      "prediction_rows": result["summary"]["prediction_rows"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
