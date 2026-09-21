"""Finite-difference trend forecasting helpers."""

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from .common import make_feature_dataset


def finite_difference_cross_validate(history, n_splits=5, acceleration=0.5, window=20):
	"""Forecast the next return from the latest finite-difference trend."""
	X, targets, previous_prices, actual_prices, indices = make_feature_dataset(history, window)
	returns = np.log(history["close"].astype(float)).diff().reindex(indices).to_numpy(); previous_returns = np.roll(returns, 1); previous_returns[0] = np.nan
	predicted_returns = returns + acceleration * (returns - previous_returns); valid = np.isfinite(predicted_returns) & np.isfinite(targets)
	previous_prices, actual_prices, indices, targets, predicted_returns = previous_prices[valid], actual_prices[valid], indices[valid], targets[valid], predicted_returns[valid]
	predictions = []
	for fold, (_, test_indices) in enumerate(TimeSeriesSplit(n_splits=n_splits).split(previous_prices), start=1):
		predicted_prices = previous_prices[test_indices] * np.exp(predicted_returns[test_indices])
		predictions.append(pd.DataFrame({"fold": fold, "actual": actual_prices[test_indices], "prediction": predicted_prices, "actual_return": targets[test_indices], "predicted_return": predicted_returns[test_indices], "loss": np.abs(actual_prices[test_indices] - predicted_prices)}, index=indices[test_indices]))
	return pd.concat(predictions).rename_axis("timestamp")

__all__ = ["finite_difference_cross_validate"]