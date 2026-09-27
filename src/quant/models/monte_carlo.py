"""Monte Carlo and binomial return-forecasting helpers."""

import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from .common import make_feature_dataset, return_metrics


def monte_carlo_cross_validate(series, n_splits=5, n_paths=2000, seed=42):
	"""Forecast prices by bootstrapping returns observed before each test bar."""
	values = series.to_numpy(dtype=float)
	if (values <= 0).any(): raise ValueError("Monte Carlo log-return modeling requires strictly positive prices")
	if n_paths < 100: raise ValueError("n_paths must be at least 100")
	returns = np.diff(np.log(values)); random = np.random.default_rng(seed); predictions = []
	for fold, (train_indices, test_indices) in enumerate(TimeSeriesSplit(n_splits=n_splits).split(returns), start=1):
		observed_returns = list(returns[train_indices]); fold_predictions = []
		for test_index in test_indices:
			sampled_returns = random.choice(observed_returns, size=n_paths, replace=True); fold_predictions.append(float(values[test_index] * np.exp(np.median(sampled_returns)))); observed_returns.append(returns[test_index])
		predicted_prices = np.asarray(fold_predictions); actual_prices = values[test_indices + 1]; predicted_returns = np.log(predicted_prices / values[test_indices])
		predictions.append(pd.DataFrame({"fold": fold, "actual": actual_prices, "prediction": predicted_prices, "actual_return": returns[test_indices], "predicted_return": predicted_returns, "loss": np.abs(actual_prices - predicted_prices)}, index=series.index[test_indices + 1]))
	return pd.concat(predictions).rename_axis("timestamp")


def _nearest_feature_returns(X, targets, observed_indices, test_index, n_neighbors):
	train_X = X[observed_indices]; mean = train_X.mean(axis=0); scale = train_X.std(axis=0); scale[scale == 0] = 1.0
	distance = (((train_X - mean) / scale - (X[test_index] - mean) / scale) ** 2).sum(axis=1)
	nearest = np.argsort(distance)[:min(n_neighbors, len(observed_indices))]
	return targets[np.asarray(observed_indices)[nearest]]


def monte_carlo_feature_cross_validate(history, n_splits=5, n_paths=1000, n_neighbors=50, seed=42, window=20):
	"""Bootstrap returns from historical rows nearest to current OHLCV features."""
	X, targets, previous_prices, actual_prices, indices = make_feature_dataset(history, window); random = np.random.default_rng(seed); predictions = []
	for fold, (train_indices, test_indices) in enumerate(TimeSeriesSplit(n_splits=n_splits).split(X), start=1):
		observed_indices = list(train_indices); fold_predictions = []
		for test_index in test_indices:
			sampled = random.choice(_nearest_feature_returns(X, targets, observed_indices, test_index, n_neighbors), size=n_paths, replace=True); fold_predictions.append(float(previous_prices[test_index] * np.exp(np.median(sampled)))); observed_indices.append(test_index)
		fold_predictions = np.asarray(fold_predictions); predicted_returns = np.log(fold_predictions / previous_prices[test_indices])
		predictions.append(pd.DataFrame({"fold": fold, "actual": actual_prices[test_indices], "prediction": fold_predictions, "actual_return": targets[test_indices], "predicted_return": predicted_returns, "loss": np.abs(actual_prices[test_indices] - fold_predictions)}, index=indices[test_indices]))
	return pd.concat(predictions).rename_axis("timestamp")


def binomial_monte_carlo_cross_validate(history, n_splits=5, n_paths=1000, n_neighbors=50, window=20, seed=42):
	"""Forecast with a feature-conditioned up/down binomial return model."""
	X, targets, previous_prices, actual_prices, indices = make_feature_dataset(history, window); random = np.random.default_rng(seed); predictions = []
	for fold, (train_indices, test_indices) in enumerate(TimeSeriesSplit(n_splits=n_splits).split(X), start=1):
		observed_indices = list(train_indices); fold_predictions = []
		for test_index in test_indices:
			neighbor_returns = _nearest_feature_returns(X, targets, observed_indices, test_index, n_neighbors); positive = neighbor_returns[neighbor_returns > 0]; negative = neighbor_returns[neighbor_returns < 0]
			probability_up = len(positive) / len(neighbor_returns); up_return = float(positive.mean()) if len(positive) else 0.0; down_return = float(negative.mean()) if len(negative) else 0.0
			simulated_returns = np.where(random.binomial(1, probability_up, size=n_paths), up_return, down_return); fold_predictions.append(float(previous_prices[test_index] * np.exp(np.median(simulated_returns)))); observed_indices.append(test_index)
		fold_predictions = np.asarray(fold_predictions); predicted_returns = np.log(fold_predictions / previous_prices[test_indices])
		predictions.append(pd.DataFrame({"fold": fold, "actual": actual_prices[test_indices], "prediction": fold_predictions, "actual_return": targets[test_indices], "predicted_return": predicted_returns, "loss": np.abs(actual_prices[test_indices] - fold_predictions)}, index=indices[test_indices]))
	return pd.concat(predictions).rename_axis("timestamp")


def tune_monte_carlo_hyperparameters(history, n_trials=20, n_splits=3, direction="mae", n_paths=1000):
	"""Tune nearest-feature count and feature window chronologically."""
	return _tune_feature_model(monte_carlo_feature_cross_validate, history, n_trials, n_splits, direction, n_paths)


def tune_binomial_hyperparameters(history, n_trials=20, n_splits=3, direction="mae", n_paths=1000):
	"""Tune nearest-feature count and window for binomial Monte Carlo."""
	return _tune_feature_model(binomial_monte_carlo_cross_validate, history, n_trials, n_splits, direction, n_paths)


def _tune_feature_model(function, history, n_trials, n_splits, direction, n_paths):
	if direction not in {"mae", "hit_ratio"}: raise ValueError("direction must be 'mae' or 'hit_ratio'")
	study = optuna.create_study(direction="minimize" if direction == "mae" else "maximize")
	def objective(trial):
		predictions = function(history, n_splits=n_splits, n_paths=n_paths, n_neighbors=trial.suggest_int("n_neighbors", 10, 200, step=10), window=trial.suggest_int("window", 10, 40, step=5))
		return float(predictions["loss"].mean()) if direction == "mae" else return_metrics(predictions)["hit_ratio"]
	study.optimize(objective, n_trials=n_trials); return study

__all__ = [
	"binomial_monte_carlo_cross_validate",
	"monte_carlo_cross_validate",
	"monte_carlo_feature_cross_validate",
	"tune_binomial_hyperparameters",
	"tune_monte_carlo_hyperparameters",
]