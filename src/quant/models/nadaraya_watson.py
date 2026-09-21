"""Nadaraya-Watson forecasting model and validation helpers."""

import numpy as np
import optuna
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import TimeSeriesSplit

from .common import engineer_ohlcv_features, make_lagged_dataset, return_metrics


class NadarayaWatsonRegressor(BaseEstimator, RegressorMixin):
	"""Gaussian-kernel Nadaraya-Watson regression estimator."""

	def __init__(self, bandwidth: float = 1.0):
		self.bandwidth = bandwidth

	def fit(self, X: np.ndarray, y: np.ndarray) -> "NadarayaWatsonRegressor":
		X = np.asarray(X, dtype=float)
		y = np.asarray(y, dtype=float)
		if X.ndim == 1:
			X = X.reshape(-1, 1)
		if X.ndim != 2:
			raise ValueError("X must be a two-dimensional array")
		if y.ndim != 1 or len(X) != len(y):
			raise ValueError("X and y must contain the same number of samples")
		if len(X) == 0:
			raise ValueError("Cannot fit on an empty dataset")
		if not np.isfinite(X).all() or not np.isfinite(y).all():
			raise ValueError("X and y must contain only finite values")
		if self.bandwidth <= 0:
			raise ValueError("bandwidth must be greater than zero")
		self.X_mean_ = X.mean(axis=0)
		self.X_scale_ = X.std(axis=0)
		self.X_scale_[self.X_scale_ == 0] = 1.0
		self.X_raw_ = X.copy()
		self.X_ = (X - self.X_mean_) / self.X_scale_
		self.y_ = y
		return self

	def partial_fit(self, X: np.ndarray, y: np.ndarray) -> "NadarayaWatsonRegressor":
		X = np.asarray(X, dtype=float)
		y = np.asarray(y, dtype=float)
		if X.ndim == 1:
			X = X.reshape(1, -1)
		if y.ndim == 0:
			y = y.reshape(1)
		if not hasattr(self, "X_raw_"):
			return self.fit(X, y)
		return self.fit(np.vstack((self.X_raw_, X)), np.concatenate((self.y_, y)))

	def predict(self, X: np.ndarray) -> np.ndarray:
		if not hasattr(self, "X_"):
			raise RuntimeError("The model must be fitted before prediction")
		X = np.asarray(X, dtype=float)
		if X.ndim == 1:
			X = X.reshape(-1, self.X_.shape[1])
		if X.ndim != 2 or X.shape[1] != self.X_.shape[1]:
			raise ValueError("X has an unexpected number of features")
		if not np.isfinite(X).all():
			raise ValueError("X must contain only finite values")
		X = (X - self.X_mean_) / self.X_scale_
		squared_distance = ((X[:, None, :] - self.X_[None, :, :]) ** 2).sum(axis=2)
		scaled_distance = squared_distance / (2.0 * self.bandwidth**2)
		weights = np.exp(-(scaled_distance - scaled_distance.min(axis=1, keepdims=True)))
		normalizer = weights.sum(axis=1)
		return (weights @ self.y_) / np.maximum(normalizer, np.finfo(float).eps)


def time_series_cross_validate(series, n_lags=40, bandwidth=3.0, n_splits=5, target="log_return", recursive=True, online=True):
	"""Evaluate chronological folds while returning predictions in price units."""
	values = np.asarray(series, dtype=float)
	if target not in {"level", "log_return"}:
		raise ValueError("target must be 'level' or 'log_return'")
	if target == "log_return":
		if (values <= 0).any():
			raise ValueError("log_return target requires strictly positive prices")
		returns = np.diff(np.log(values))
		return_series = pd.Series(returns, index=series.index[1:]) if isinstance(series, pd.Series) else returns
		X, y, index = make_lagged_dataset(return_series, n_lags=n_lags)
		previous_prices, actual_prices = values[n_lags:-1], values[n_lags + 1:]
	else:
		X, y, index = make_lagged_dataset(series, n_lags=n_lags)
	predictions = []
	for fold, (train_indices, test_indices) in enumerate(TimeSeriesSplit(n_splits=n_splits).split(X), start=1):
		model = NadarayaWatsonRegressor(bandwidth=bandwidth).fit(X[train_indices], y[train_indices])
		if target == "log_return" and online:
			history = list(y[train_indices]); predicted_returns = []
			for test_index in test_indices:
				features = np.asarray(history[-n_lags:]).reshape(1, -1)
				predicted_returns.append(model.predict(features)[0])
				model.partial_fit(features, np.asarray([y[test_index]])); history.append(y[test_index])
			predicted_returns = np.asarray(predicted_returns)
			predicted_values = previous_prices[test_indices] * np.exp(predicted_returns); observed_values = actual_prices[test_indices]
		elif target == "log_return" and recursive:
			history = list(y[train_indices]); predicted_returns = []
			for _ in test_indices:
				features = np.asarray(history[-n_lags:]).reshape(1, -1); predicted_return = model.predict(features)[0]
				predicted_returns.append(predicted_return); history.append(predicted_return)
			price = previous_prices[test_indices[0]]; predicted_prices = []
			for predicted_return in predicted_returns:
				price *= np.exp(predicted_return); predicted_prices.append(price)
			predicted_returns = np.asarray(predicted_returns); predicted_values = np.asarray(predicted_prices); observed_values = actual_prices[test_indices]
		elif target == "log_return":
			predicted_returns = model.predict(X[test_indices]); predicted_values = previous_prices[test_indices] * np.exp(predicted_returns); observed_values = actual_prices[test_indices]
		else:
			predicted_returns = np.full(len(test_indices), np.nan); predicted_values = model.predict(X[test_indices]); observed_values = y[test_indices]
		actual_returns = y[test_indices] if target == "log_return" else np.full(len(test_indices), np.nan)
		predictions.append(pd.DataFrame({"fold": fold, "actual": observed_values, "prediction": predicted_values, "actual_return": actual_returns, "predicted_return": predicted_returns, "loss": np.abs(observed_values - predicted_values)}, index=index[test_indices]))
	return pd.concat(predictions).rename_axis("timestamp")


def ohlcv_cross_validate(history, bandwidth=3.0, n_splits=5, window=20, online=True):
	"""Validate causal OHLCV features against the next-bar log return."""
	features = engineer_ohlcv_features(history, window=window); close = history["close"].astype(float)
	dataset = features.join((np.log(close).shift(-1) - np.log(close)).rename("actual_return"), how="inner")
	dataset["previous_price"] = close.reindex(dataset.index); dataset["actual_price"] = close.shift(-1).reindex(dataset.index); dataset = dataset.dropna()
	X = dataset[features.columns].to_numpy(); y = dataset["actual_return"].to_numpy(); predictions = []
	for fold, (train_indices, test_indices) in enumerate(TimeSeriesSplit(n_splits=n_splits).split(X), start=1):
		model = NadarayaWatsonRegressor(bandwidth=bandwidth).fit(X[train_indices], y[train_indices]); predicted_returns = model.predict(X[test_indices])
		if online:
			for position, test_index in enumerate(test_indices):
				model.partial_fit(X[test_index], np.asarray([y[test_index]]))
				if position + 1 < len(test_indices): predicted_returns[position + 1] = model.predict(X[test_indices[position + 1]])[0]
		predicted_prices = dataset["previous_price"].to_numpy()[test_indices] * np.exp(predicted_returns); actual_prices = dataset["actual_price"].to_numpy()[test_indices]
		predictions.append(pd.DataFrame({"fold": fold, "actual": actual_prices, "prediction": predicted_prices, "actual_return": y[test_indices], "predicted_return": predicted_returns, "loss": np.abs(actual_prices - predicted_prices)}, index=dataset.index[test_indices]))
	return pd.concat(predictions).rename_axis("timestamp")


def tune_kernel_hyperparameters(series, n_trials=30, n_splits=3, direction="mae"):
	"""Tune kernel lag and bandwidth on chronological validation folds."""
	if direction not in {"mae", "hit_ratio"}: raise ValueError("direction must be 'mae' or 'hit_ratio'")
	study = optuna.create_study(direction="minimize" if direction == "mae" else "maximize")
	def objective(trial):
		predictions = time_series_cross_validate(series, n_lags=trial.suggest_int("n_lags", 5, min(80, max(5, len(series) // 8))), bandwidth=trial.suggest_float("bandwidth", .25, 5.0, log=True), n_splits=n_splits)
		return float(predictions["loss"].mean()) if direction == "mae" else return_metrics(predictions)["hit_ratio"]
	study.optimize(objective, n_trials=n_trials); return study


def tune_ohlcv_hyperparameters(history, n_trials=20, n_splits=3, direction="mae"):
	"""Tune bandwidth and feature window for the OHLCV kernel model."""
	if direction not in {"mae", "hit_ratio"}: raise ValueError("direction must be 'mae' or 'hit_ratio'")
	study = optuna.create_study(direction="minimize" if direction == "mae" else "maximize")
	def objective(trial):
		predictions = ohlcv_cross_validate(history, bandwidth=trial.suggest_float("bandwidth", .25, 5.0, log=True), n_splits=n_splits, window=trial.suggest_int("window", 10, 40, step=5))
		return float(predictions["loss"].mean()) if direction == "mae" else return_metrics(predictions)["hit_ratio"]
	study.optimize(objective, n_trials=n_trials); return study


def forecast_ohlcv(symbol="XAUUSD", timeframe="1D", exchange="OANDA", start="2010-01-01", end="2026-09-16", n_bars=2000, n_lags=40, bandwidth=3.0, n_splits=5, online=True, recursive=True, use_features=True):
	"""Load OHLCV data and run chronological Nadaraya-Watson validation."""
	from quant.data.load import load_ohlcv

	history = load_ohlcv(symbol=symbol, timeframe=timeframe, exchange=exchange, start=start, end=end, n_bars=n_bars)
	if use_features:
		return ohlcv_cross_validate(history, bandwidth=bandwidth, n_splits=n_splits, online=online)
	return time_series_cross_validate(history["close"].dropna(), n_lags=n_lags, bandwidth=bandwidth, n_splits=n_splits, online=online, recursive=recursive)

__all__ = [
	"NadarayaWatsonRegressor",
	"forecast_ohlcv",
	"ohlcv_cross_validate",
	"time_series_cross_validate",
	"tune_kernel_hyperparameters",
	"tune_ohlcv_hyperparameters",
]