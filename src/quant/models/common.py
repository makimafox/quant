"""Shared data preparation and evaluation helpers for forecasting models."""

import numpy as np
import pandas as pd


def make_lagged_dataset(
	series: pd.Series | np.ndarray,
	n_lags: int = 20,
) -> tuple[np.ndarray, np.ndarray, pd.Index]:
	"""Build lag features where each row only uses values before its target."""
	values = np.asarray(series, dtype=float)
	if values.ndim != 1:
		raise ValueError("series must be one-dimensional")
	if n_lags < 1 or n_lags >= len(values):
		raise ValueError("n_lags must be between 1 and len(series) - 1")
	if not np.isfinite(values).all():
		raise ValueError("series must contain only finite values")

	features = np.array([values[index - n_lags : index] for index in range(n_lags, len(values))])
	targets = values[n_lags:]
	index = series.index[n_lags:] if isinstance(series, pd.Series) else pd.RangeIndex(n_lags, len(values))
	return features, targets, index


def split_time_series(
	series: pd.Series | np.ndarray,
	train_size: float = 0.7,
	eval_size: float = 0.15,
) -> tuple[pd.Series | np.ndarray, pd.Series | np.ndarray, pd.Series | np.ndarray]:
	"""Split ordered observations into train, evaluation, and test partitions."""
	if not 0 < train_size < 1 or not 0 < eval_size < 1:
		raise ValueError("train_size and eval_size must be between 0 and 1")
	if train_size + eval_size >= 1:
		raise ValueError("train_size + eval_size must be less than 1")

	length = len(series)
	train_end = int(length * train_size)
	eval_end = train_end + int(length * eval_size)
	if train_end < 1 or eval_end >= length:
		raise ValueError("series is too short for the requested split sizes")

	if isinstance(series, pd.Series):
		return series.iloc[:train_end], series.iloc[train_end:eval_end], series.iloc[eval_end:]
	values = np.asarray(series)
	return values[:train_end], values[train_end:eval_end], values[eval_end:]


def engineer_ohlcv_features(history: pd.DataFrame, window: int = 20) -> pd.DataFrame:
	"""Create causal OHLCV features known at the close of each bar."""
	required = {"open", "high", "low", "close", "volume"}
	missing = required.difference(history.columns)
	if missing:
		raise ValueError(f"history is missing columns: {sorted(missing)}")
	if window < 2:
		raise ValueError("window must be at least 2")

	close = history["close"].astype(float)
	log_close = np.log(close.where(close > 0))
	features = pd.DataFrame(index=history.index)
	features["return_1"] = log_close.diff()
	features["return_5"] = log_close.diff(5)
	features["volatility"] = features["return_1"].rolling(window).std()
	features["trend"] = close / close.rolling(window).mean() - 1.0
	features["momentum"] = close / close.shift(window) - 1.0
	emA = close.ewm(span=window, adjust=False).mean()
	rolling_mean = close.rolling(window).mean()
	rolling_std = close.rolling(window).std()
	features["ema_ratio"] = close / emA - 1.0
	features["bollinger_position"] = (close - rolling_mean) / (2.0 * rolling_std)
	features["range"] = (history["high"] - history["low"]) / close
	features["body"] = (history["close"] - history["open"]) / history["open"]
	features["atr_ratio"] = (history["high"] - history["low"]).rolling(window).mean() / close
	volume_average = history["volume"].rolling(window).mean()
	features["volume_ratio"] = history["volume"] / volume_average
	features["volume_change"] = np.log(history["volume"].replace(0, np.nan)).diff()
	features["rsi"] = _relative_strength_index(features["return_1"], window)
	return features.replace([np.inf, -np.inf], np.nan).dropna()


def _relative_strength_index(returns: pd.Series, window: int) -> pd.Series:
	gains = returns.clip(lower=0).rolling(window).mean()
	losses = (-returns.clip(upper=0)).rolling(window).mean()
	return 100.0 - 100.0 / (1.0 + gains / losses.replace(0, np.nan))


def make_feature_dataset(
	history: pd.DataFrame,
	window: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.Index]:
	"""Build one causal OHLCV feature/target dataset for model families."""
	features = engineer_ohlcv_features(history, window=window)
	close = history["close"].astype(float)
	dataset = features.join(
		pd.DataFrame(
			{
				"target_return": np.log(close).shift(-1),
				"previous_price": close,
				"actual_price": close.shift(-1),
			},
		),
		how="inner",
	).dropna()
	return (
		dataset[features.columns].to_numpy(),
		dataset["target_return"].to_numpy() - np.log(dataset["previous_price"].to_numpy()),
		dataset["previous_price"].to_numpy(),
		dataset["actual_price"].to_numpy(),
		dataset.index,
	)


def return_metrics(predictions: pd.DataFrame) -> dict[str, float]:
	"""Calculate direction accuracy and R-squared on predicted returns."""
	actual = predictions["actual_return"].dropna()
	predicted = predictions.loc[actual.index, "predicted_return"]
	if actual.empty:
		raise ValueError("return metrics require log_return predictions")

	residual_sum = ((actual - predicted) ** 2).sum()
	total_sum = ((actual - actual.mean()) ** 2).sum()
	return {
		"hit_ratio": float((np.sign(actual) == np.sign(predicted)).mean()),
		"r2": float(1.0 - residual_sum / total_sum) if total_sum else float("nan"),
		"mae": float(np.abs(actual - predicted).mean()),
	}