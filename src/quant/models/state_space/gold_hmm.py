"""HMM-only conditional Gold return forecaster using filtered state probabilities."""

from __future__ import annotations

import numpy as np
from hmmlearn.hmm import GaussianHMM


class HMMReturnForecaster:
    """Fit a Gaussian HMM to feature windows and calibrate a mean per state.

    Windows are independent sequences. Each forecast uses the state posterior
    at the last observation of its own window; no later observation is used.
    State-dependent target means use only training targets.
    """

    def __init__(
        self,
        n_states: int = 2,
        n_iter: int = 80,
        seed: int = 1729,
        covars_prior: float = 0.01,
    ):
        if n_states < 1 or n_iter < 1:
            raise ValueError("n_states and n_iter must be positive")
        if not np.isfinite(covars_prior) or covars_prior < 0:
            raise ValueError("covars_prior must be finite and nonnegative")
        self.n_states, self.n_iter, self.seed = n_states, n_iter, seed
        self.covars_prior = float(covars_prior)
        self.hmm = GaussianHMM(
            n_components=n_states,
            covariance_type="diag",
            n_iter=n_iter,
            min_covar=0.001,
            random_state=seed,
            implementation="log",
            covars_prior=self.covars_prior,
        )

    @staticmethod
    def _input(windows):
        x = np.asarray(windows, dtype=float)
        if (
            x.ndim != 3
            or not len(x)
            or not x.shape[1]
            or not x.shape[2]
            or not np.isfinite(x).all()
        ):
            raise ValueError(
                "windows must be finite nonempty [samples, time, features]"
            )
        return x

    def state_probabilities(self, windows):
        x = self._input(windows)
        if not hasattr(self, "n_features_") or x.shape[2] != self.n_features_:
            raise ValueError("model must be fitted and feature count must match")
        length = x.shape[1]
        # The posterior at the final time of each separate sequence has no future
        # observations to smooth over and therefore equals the filtered state.
        _, posterior = self.hmm.score_samples(
            x.reshape(-1, x.shape[-1]), lengths=[length] * len(x)
        )
        probabilities = posterior.reshape(len(x), length, self.n_states)[:, -1, :]
        if not np.isfinite(probabilities).all():
            raise ValueError("non-finite state probabilities")
        return probabilities

    def fit(self, windows, targets):
        x = self._input(windows)
        y = np.asarray(targets, dtype=float)
        if y.shape != (len(x),) or not np.isfinite(y).all():
            raise ValueError("targets must be finite and aligned with windows")
        self.n_features_ = x.shape[2]
        self.hmm.fit(x.reshape(-1, x.shape[-1]), lengths=[x.shape[1]] * len(x))
        weights = self.state_probabilities(x)
        counts = weights.sum(axis=0)
        if np.any(counts <= 1e-12):
            raise ValueError("HMM state has no effective training samples")
        self.state_means_ = weights.T @ y / counts
        return self

    def predict(self, windows):
        if not hasattr(self, "state_means_"):
            raise ValueError("model must be fitted before prediction")
        return self.state_probabilities(windows) @ self.state_means_
