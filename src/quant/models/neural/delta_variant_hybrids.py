"""Linear and kernel feature combinations with neural delta-rule variants."""

from __future__ import annotations

import math

import torch
from torch import nn

from quant.models.neural.delta_variants import DeltaVariant


class DeltaVariantHybrid(nn.Module):
    """Combine a neural delta variant with kernel inputs or a linear head.

    Kernel inputs concatenate all raw registered features with fixed random
    Fourier features. The linear branch acts on the full original window.
    """

    def __init__(
        self,
        variant: str,
        hybrid: str,
        input_dim: int = 117,
        lookback: int = 8,
        hidden_dim: int = 32,
        rff_features: int = 64,
        bandwidth: float = 1.0,
        seed: int = 1729,
    ):
        super().__init__()
        if variant not in ("delta_rule", "gdn", "kda") or hybrid not in (
            "kernel",
            "linear",
        ):
            raise ValueError("unsupported variant or hybrid")
        if (
            input_dim < 1
            or lookback < 1
            or rff_features < 1
            or not math.isfinite(bandwidth)
            or bandwidth <= 0
        ):
            raise ValueError("invalid dimensions or bandwidth")
        self.hybrid, self.input_dim, self.lookback, self.rff_features = (
            hybrid,
            input_dim,
            lookback,
            rff_features,
        )
        if hybrid == "kernel":
            generator = torch.Generator(device="cpu").manual_seed(seed)
            self.register_buffer(
                "projection",
                torch.randn(input_dim, rff_features, generator=generator)
                / (math.sqrt(input_dim) * bandwidth),
            )
            self.register_buffer(
                "phase", torch.rand(rff_features, generator=generator) * (2 * math.pi)
            )
            width = input_dim + rff_features
        else:
            self.linear = nn.Linear(input_dim * lookback, 1)
            width = input_dim
        self.delta = DeltaVariant(
            width, variant, hidden_dim, hidden_dim // 2, hidden_dim // 2
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1:] != (self.lookback, self.input_dim):
            raise ValueError("input must match configured lookback and feature count")
        if self.hybrid == "kernel":
            features = math.sqrt(2 / self.rff_features) * torch.cos(
                x @ self.projection + self.phase
            )
            neural, _ = self.delta(torch.cat((x, features), dim=-1))
            return neural[:, -1]
        neural, _ = self.delta(x)
        return neural[:, -1] + self.linear(x.flatten(start_dim=1)).squeeze(-1)
