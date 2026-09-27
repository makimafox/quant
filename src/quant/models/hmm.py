"""Gaussian hidden-Markov-model forecasting helpers."""

import numpy as np
import optuna
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.model_selection import TimeSeriesSplit

from .common import make_feature_dataset, return_metrics


def hmm_cross_validate(series, n_regimes=2, n_splits=5, n_iter=100, min_covar=1e-6, strict_convergence=False):
	"""Evaluate an online Gaussian HMM as a return-based regime model."""
	values = series.to_numpy(dtype=float)
	if (values <= 0).any(): raise ValueError("HMM log-return modeling requires strictly positive prices")
	returns = np.diff(np.log(values)); prices_before = values[:-1]; prices_after = values[1:]; indices = series.index[1:]; predictions = []
	for fold, (train_indices, test_indices) in enumerate(TimeSeriesSplit(n_splits=n_splits).split(returns), start=1):
		observed_returns = list(returns[train_indices]); predicted_returns = []
		for test_index in test_indices:
			model = GaussianHMM(n_components=n_regimes, covariance_type="full", n_iter=n_iter, min_covar=min_covar, random_state=42)
			model.fit(np.asarray(observed_returns).reshape(-1, 1))
			if strict_convergence and not model.monitor_.converged: raise RuntimeError(f"HMM failed to converge in fold {fold} at test index {test_index}")
			state_probabilities = model.predict_proba(np.asarray(observed_returns).reshape(-1, 1))[-1]
			predicted_returns.append(float((state_probabilities @ model.transmat_) @ model.means_.ravel())); observed_returns.append(returns[test_index])
		predicted_returns = np.asarray(predicted_returns); predicted_prices = prices_before[test_indices] * np.exp(predicted_returns)
		predictions.append(pd.DataFrame({"fold": fold, "actual": prices_after[test_indices], "prediction": predicted_prices, "actual_return": returns[test_indices], "predicted_return": predicted_returns, "loss": np.abs(prices_after[test_indices] - predicted_prices)}, index=indices[test_indices]))
	return pd.concat(predictions).rename_axis("timestamp")


def hmm_feature_cross_validate(history, n_regimes=2, n_splits=5, n_iter=100, window=20, min_covar=1e-6, strict_convergence=False):
	"""Evaluate an HMM using shared OHLCV features and next return target."""
	X, targets, previous_prices, actual_prices, indices = make_feature_dataset(history, window); predictions = []
	for fold, (train_indices, test_indices) in enumerate(TimeSeriesSplit(n_splits=n_splits).split(X), start=1):
		observed_X = list(X[train_indices]); observed_y = list(targets[train_indices]); fold_returns = []
		for test_index in test_indices:
			model = GaussianHMM(n_components=n_regimes, covariance_type="full", n_iter=n_iter, min_covar=min_covar, random_state=42); model.fit(np.asarray(observed_X))
			if strict_convergence and not model.monitor_.converged: raise RuntimeError(f"HMM feature model failed to converge in fold {fold}")
			states = model.predict(np.asarray(observed_X)); observed_array = np.asarray(observed_y)
			regime_returns = np.array([np.mean(observed_array[states == state]) if np.any(states == state) else np.mean(observed_y) for state in range(n_regimes)])
			probabilities = model.predict_proba(np.asarray(observed_X))[-1] @ model.transmat_; fold_returns.append(float(probabilities @ regime_returns)); observed_X.append(X[test_index]); observed_y.append(targets[test_index])
		fold_returns = np.asarray(fold_returns); predicted_prices = previous_prices[test_indices] * np.exp(fold_returns)
		predictions.append(pd.DataFrame({"fold": fold, "actual": actual_prices[test_indices], "prediction": predicted_prices, "actual_return": targets[test_indices], "predicted_return": fold_returns, "loss": np.abs(actual_prices[test_indices] - predicted_prices)}, index=indices[test_indices]))
	return pd.concat(predictions).rename_axis("timestamp")


def tune_hmm_hyperparameters(series, n_trials=10, n_splits=3, direction="mae"):
	"""Tune HMM regime count and training iterations chronologically."""
	if direction not in {"mae", "hit_ratio"}: raise ValueError("direction must be 'mae' or 'hit_ratio'")
	study = optuna.create_study(direction="minimize" if direction == "mae" else "maximize")
	def objective(trial):
		try: predictions = hmm_cross_validate(series, n_regimes=trial.suggest_int("n_regimes", 2, 4), n_splits=n_splits, n_iter=trial.suggest_int("n_iter", 50, 200, step=50), min_covar=trial.suggest_float("min_covar", 1e-7, 1e-4, log=True), strict_convergence=True)
		except (RuntimeError, ValueError, FloatingPointError) as error: raise optuna.TrialPruned(str(error)) from error
		return float(predictions["loss"].mean()) if direction == "mae" else return_metrics(predictions)["hit_ratio"]
	study.optimize(objective, n_trials=n_trials); return study


def tune_hmm_feature_hyperparameters(history, n_trials=10, n_splits=3, direction="mae"):
	"""Tune HMM regime count, iterations, covariance floor, and feature window."""
	if direction not in {"mae", "hit_ratio"}: raise ValueError("direction must be 'mae' or 'hit_ratio'")
	study = optuna.create_study(direction="minimize" if direction == "mae" else "maximize")
	def objective(trial):
		params = {"n_regimes": trial.suggest_int("n_regimes", 2, 4), "n_iter": trial.suggest_int("n_iter", 50, 200, step=50), "min_covar": trial.suggest_float("min_covar", 1e-7, 1e-4, log=True), "window": trial.suggest_int("window", 10, 40, step=5)}
		try: predictions = hmm_feature_cross_validate(history, n_splits=n_splits, strict_convergence=True, **params)
		except (RuntimeError, ValueError, FloatingPointError) as error: raise optuna.TrialPruned(str(error)) from error
		return float(predictions["loss"].mean()) if direction == "mae" else return_metrics(predictions)["hit_ratio"]
	study.optimize(objective, n_trials=n_trials); return study

__all__ = [
	"hmm_cross_validate",
	"hmm_feature_cross_validate",
	"tune_hmm_feature_hyperparameters",
	"tune_hmm_hyperparameters",
]