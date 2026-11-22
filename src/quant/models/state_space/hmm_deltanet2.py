"""Causal HMM regime features with a neural Gated DeltaNet-2."""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp
import torch
from torch import nn

from quant.models.neural.gated_deltanet2 import GatedDeltaNet2
from quant.models.state_space.gold_hmm import HMMReturnForecaster


def filtered_regime_paths(hmm: HMMReturnForecaster, windows: np.ndarray) -> np.ndarray:
    """Return one filtered HMM state distribution per prefix of each window.

    Each observation's emission depends only on that observation; the forward
    recursion never uses observations later than the current sequence position.
    """
    x = hmm._input(windows)
    if not hasattr(hmm, "n_features_") or x.shape[-1] != hmm.n_features_:
        raise ValueError("HMM must be fitted and feature count must match")
    n, length, features = x.shape
    emission = hmm.hmm._compute_log_likelihood(x.reshape(-1, features)).reshape(
        n, length, hmm.n_states
    )
    with np.errstate(divide="ignore"):
        log_start = np.log(hmm.hmm.startprob_)
        log_transition = np.log(hmm.hmm.transmat_)
    alpha = emission[:, 0, :] + log_start
    alpha -= logsumexp(alpha, axis=1, keepdims=True)
    output = np.empty((n, length, hmm.n_states), dtype=float)
    output[:, 0] = np.exp(alpha)
    for t in range(1, length):
        alpha = emission[:, t, :] + logsumexp(
            alpha[:, :, None] + log_transition[None, :, :], axis=1
        )
        alpha -= logsumexp(alpha, axis=1, keepdims=True)
        output[:, t] = np.exp(alpha)
    if not np.isfinite(output).all():
        raise ValueError("non-finite filtered HMM probabilities")
    return output


class HMMDeltaNet2(nn.Module):
    """Feed raw features and training-fitted HMM regime probabilities to DeltaNet-2."""

    def __init__(
        self,
        input_dim: int = 117,
        n_states: int = 2,
        hidden_dim: int = 32,
        key_dim: int = 16,
        value_dim: int = 16,
    ):
        super().__init__()
        if input_dim < 1 or n_states < 1:
            raise ValueError("input dimensions and state count must be positive")
        self.input_dim, self.n_states = input_dim, n_states
        self.deltanet2 = GatedDeltaNet2(
            input_dim + n_states, hidden_dim, key_dim, value_dim
        )

    def forward(self, features: torch.Tensor, probabilities: torch.Tensor, state=None):
        if (
            features.ndim != 3
            or probabilities.ndim != 3
            or features.shape[:2] != probabilities.shape[:2]
            or features.shape[-1] != self.input_dim
            or probabilities.shape[-1] != self.n_states
        ):
            raise ValueError(
                "feature and regime paths must have aligned batch and sequence dimensions"
            )
        return self.deltanet2(torch.cat((features, probabilities), dim=-1), state)
