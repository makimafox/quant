"""Causal attention followed by kernel, linear, or HMM-conditioned delta models."""

from __future__ import annotations

import math

import torch
from torch import nn

from quant.models.neural.delta_variants import DeltaVariant
from quant.models.neural.full_attention_delta import CausalAttentionBlock
from quant.models.neural.gated_deltanet2 import GatedDeltaNet2


class AttentionClassicalDeltaHybrid(nn.Module):
    """Attention encoder plus one classical feature/regime path and a delta mixer.

    ``kernel`` adds fixed RBF random Fourier features to the encoded rows;
    ``linear`` adds a learned full-window regression head; ``hmm`` adds
    training-fitted, causally filtered regime probabilities before attention.
    """

    VARIANTS = ("deltanet2", "delta_rule", "gdn", "kda")
    MODES = ("kernel", "linear", "hmm")

    def __init__(
        self,
        input_dim: int,
        variant: str,
        mode: str,
        *,
        hidden_dim: int = 32,
        heads: int = 4,
        max_sequence_length: int = 8,
        rff_features: int = 64,
        bandwidth: float = 1.0,
        n_states: int = 2,
        seed: int = 1729,
    ):
        super().__init__()
        if variant not in self.VARIANTS or mode not in self.MODES:
            raise ValueError("unsupported delta variant or hybrid mode")
        if min(input_dim, hidden_dim, max_sequence_length, rff_features, n_states) < 1:
            raise ValueError("model dimensions must be positive")
        if not math.isfinite(bandwidth) or bandwidth <= 0:
            raise ValueError("kernel bandwidth must be finite and positive")
        self.variant, self.mode, self.hidden_dim = variant, mode, hidden_dim
        self.max_sequence_length, self.n_states = max_sequence_length, n_states
        self.input_proj = nn.Linear(
            input_dim + (n_states if mode == "hmm" else 0), hidden_dim
        )
        self.encoder = CausalAttentionBlock(hidden_dim, heads, max_sequence_length)
        if mode == "kernel":
            generator = torch.Generator(device="cpu").manual_seed(seed)
            self.register_buffer(
                "projection",
                torch.randn(hidden_dim, rff_features, generator=generator)
                / (math.sqrt(hidden_dim) * bandwidth),
            )
            self.register_buffer(
                "phase", torch.rand(rff_features, generator=generator) * (2 * math.pi)
            )
            self.rff_features = rff_features
            delta_input_dim = hidden_dim + rff_features
        else:
            delta_input_dim = hidden_dim
        if variant == "deltanet2":
            self.delta = GatedDeltaNet2(
                delta_input_dim, hidden_dim, hidden_dim // 2, hidden_dim // 2
            )
        else:
            self.delta = DeltaVariant(
                delta_input_dim, variant, hidden_dim, hidden_dim // 2, hidden_dim // 2
            )
        if mode == "linear":
            self.linear_head = nn.Linear(hidden_dim * max_sequence_length, 1)

    def forward(self, features: torch.Tensor, regimes: torch.Tensor | None = None):
        if (
            features.ndim != 3
            or features.shape[1] < 1
            or features.shape[1] > self.max_sequence_length
        ):
            raise ValueError(
                "features must be [batch, sequence, feature] within configured length"
            )
        if self.mode == "hmm":
            if (
                regimes is None
                or regimes.ndim != 3
                or regimes.shape[:2] != features.shape[:2]
                or regimes.shape[-1] != self.n_states
            ):
                raise ValueError(
                    "HMM mode requires aligned filtered regime probabilities"
                )
            encoded_input = torch.cat((features, regimes), dim=-1)
        else:
            if regimes is not None:
                raise ValueError("regimes are only accepted in HMM mode")
            encoded_input = features
        encoded = self.encoder(self.input_proj(encoded_input))
        if self.mode == "kernel":
            rff = math.sqrt(2 / self.rff_features) * torch.cos(
                encoded @ self.projection + self.phase
            )
            delta_input = torch.cat((encoded, rff), dim=-1)
        else:
            delta_input = encoded
        result = self.delta(delta_input)
        sequence_output = result[0] if isinstance(result, tuple) else result
        forecast = sequence_output[:, -1]
        if self.mode == "linear":
            forecast = forecast + self.linear_head(
                encoded.flatten(start_dim=1)
            ).squeeze(-1)
        return forecast, result[1] if isinstance(result, tuple) else None
