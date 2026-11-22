"""Combined linear and neural Gated DeltaNet-2 forecasting model."""

from __future__ import annotations

import torch
from torch import nn

from quant.models.neural.gated_deltanet2 import GatedDeltaNet2


class LinearDeltaNet2(nn.Module):
    """Sum a linear forecast over the full window and a DeltaNet-2 forecast.

    The linear branch is trained jointly with the neural branch by gradient
    descent. It is not the separately evaluated online linear-delta baseline.
    """

    def __init__(
        self,
        input_dim: int = 117,
        lookback: int = 8,
        hidden_dim: int = 32,
        key_dim: int = 16,
        value_dim: int = 16,
    ):
        super().__init__()
        if input_dim < 1 or lookback < 1:
            raise ValueError("input dimensions and lookback must be positive")
        self.input_dim = input_dim
        self.lookback = lookback
        self.linear = nn.Linear(input_dim * lookback, 1)
        self.deltanet2 = GatedDeltaNet2(input_dim, hidden_dim, key_dim, value_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1:] != (self.lookback, self.input_dim):
            raise ValueError("input must match configured lookback and feature count")
        neural, _ = self.deltanet2(x)
        return self.linear(x.flatten(start_dim=1)).squeeze(-1) + neural[:, -1]
