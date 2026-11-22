"""Causal full self-attention encoders for DeltaNet-family forecasters."""

from __future__ import annotations

import torch
from torch import nn

from quant.models.neural.delta_variants import DeltaVariant
from quant.models.neural.gated_deltanet2 import GatedDeltaNet2


class CausalAttentionBlock(nn.Module):
    """Full self-attention over a window with a causal mask."""

    def __init__(
        self,
        hidden_dim: int,
        heads: int,
        max_sequence_length: int,
        feedforward_multiplier: int = 2,
    ):
        super().__init__()
        if hidden_dim < 1 or heads < 1 or hidden_dim % heads:
            raise ValueError("hidden_dim must be positive and divisible by heads")
        if max_sequence_length < 1 or feedforward_multiplier < 1:
            raise ValueError(
                "sequence length and feedforward multiplier must be positive"
            )
        self.position = nn.Parameter(torch.empty(1, max_sequence_length, hidden_dim))
        nn.init.normal_(self.position, std=0.02)
        self.norm_attention = nn.LayerNorm(hidden_dim)
        self.attention = nn.MultiheadAttention(
            hidden_dim, heads, batch_first=True, dropout=0.0
        )
        self.norm_feedforward = nn.LayerNorm(hidden_dim)
        self.feedforward = nn.Sequential(
            nn.Linear(hidden_dim, feedforward_multiplier * hidden_dim),
            nn.GELU(),
            nn.Linear(feedforward_multiplier * hidden_dim, hidden_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] < 1 or x.shape[1] > self.position.shape[1]:
            raise ValueError(
                "input must be [batch, sequence, feature] within configured length"
            )
        x = x + self.position[:, : x.shape[1]]
        length = x.shape[1]
        # True entries block attention, so token t cannot read any token > t.
        causal_mask = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=x.device), diagonal=1
        )
        normalized = self.norm_attention(x)
        attended, _ = self.attention(
            normalized,
            normalized,
            normalized,
            attn_mask=causal_mask,
            need_weights=False,
        )
        x = x + attended
        return x + self.feedforward(self.norm_feedforward(x))


class FullAttentionDeltaHybrid(nn.Module):
    """Causal full-attention encoder followed by a recurrent DeltaNet mixer."""

    VARIANTS = ("deltanet2", "delta_rule", "gdn", "kda")

    def __init__(
        self,
        input_dim: int,
        variant: str,
        hidden_dim: int = 32,
        heads: int = 4,
        max_sequence_length: int = 8,
        key_dim: int | None = None,
        value_dim: int | None = None,
    ):
        super().__init__()
        if variant not in self.VARIANTS:
            raise ValueError(f"variant must be one of {self.VARIANTS}")
        key_dim = key_dim or hidden_dim // 2
        value_dim = value_dim or hidden_dim // 2
        if min(input_dim, hidden_dim, key_dim, value_dim) < 1:
            raise ValueError("model dimensions must be positive")
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.encoder = CausalAttentionBlock(hidden_dim, heads, max_sequence_length)
        if variant == "deltanet2":
            self.delta = GatedDeltaNet2(hidden_dim, hidden_dim, key_dim, value_dim)
        else:
            self.delta = DeltaVariant(
                hidden_dim, variant, hidden_dim, key_dim, value_dim
            )
        self.variant = variant

    def forward(self, x: torch.Tensor):
        if x.ndim != 3:
            raise ValueError("input must have [batch, sequence, feature] shape")
        encoded = self.encoder(self.input_proj(x))
        output = self.delta(encoded)
        if isinstance(output, tuple):
            return output[0], output[1]
        return output
