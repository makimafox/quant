"""Kernel-feature augmented Gated DeltaNet-2 for Gold forecasting."""

from __future__ import annotations

import math

import torch
from torch import nn

from quant.models.neural.gated_deltanet2 import GatedDeltaNet2


class KernelDeltaNet2(nn.Module):
    """Feed raw inputs and fixed random Fourier features to a neural DeltaNet-2.

    The fixed basis approximates an RBF kernel on standardized per-observation
    features. Raw inputs are retained, so the model receives all benchmark
    features as well as their nonlinear projection.
    """

    def __init__(
        self,
        input_dim: int = 117,
        rff_features: int = 64,
        bandwidth: float = 1.0,
        hidden_dim: int = 32,
        key_dim: int = 16,
        value_dim: int = 16,
        seed: int = 1729,
    ):
        super().__init__()
        if (
            input_dim < 1
            or rff_features < 1
            or not math.isfinite(bandwidth)
            or bandwidth <= 0
        ):
            raise ValueError("input dimensions and bandwidth must be positive")
        generator = torch.Generator(device="cpu").manual_seed(seed)
        self.register_buffer(
            "projection",
            torch.randn(input_dim, rff_features, generator=generator)
            / (math.sqrt(input_dim) * bandwidth),
        )
        self.register_buffer(
            "phase", torch.rand(rff_features, generator=generator) * (2 * math.pi)
        )
        self.rff_features = rff_features
        self.deltanet2 = GatedDeltaNet2(
            input_dim + rff_features, hidden_dim, key_dim, value_dim
        )

    def forward(self, x: torch.Tensor, state=None):
        if x.ndim != 3 or x.shape[-1] != self.projection.shape[0]:
            raise ValueError("expected [batch, sequence, registered feature count]")
        rff = math.sqrt(2 / self.rff_features) * torch.cos(
            x @ self.projection + self.phase
        )
        return self.deltanet2(torch.cat((x, rff), dim=-1), state)
