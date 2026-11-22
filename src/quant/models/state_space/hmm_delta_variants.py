"""Causally filtered HMM regime inputs for three neural delta-rule variants."""

from __future__ import annotations

import torch
from torch import nn

from quant.models.neural.delta_variants import DeltaVariant


class HMMDeltaVariant(nn.Module):
    """Concatenate registered features and causal regime paths before the mixer."""

    def __init__(
        self,
        variant: str,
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
        self.delta = DeltaVariant(
            input_dim + n_states, variant, hidden_dim, key_dim, value_dim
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
        return self.delta(torch.cat((features, probabilities), dim=-1), state)
