"""Reference delta-rule, GDN and KDA sequence mixers for matched comparison.

Recurrent equations 5–7 of https://arxiv.org/abs/2605.22791. The surrounding
single-head forecasting block mirrors the local Gated DeltaNet-2 adaptation;
these are not full official language-model implementations or fused kernels.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from quant.models.neural.gated_deltanet2 import GatedDeltaNet2


class DeltaVariant(GatedDeltaNet2):
    """Neural delta rule with none, scalar, or channel-wise decay."""

    def __init__(
        self,
        input_dim: int,
        variant: str,
        hidden_dim: int = 32,
        key_dim: int = 16,
        value_dim: int = 16,
        conv_size: int = 4,
    ):
        if variant not in ("delta_rule", "gdn", "kda"):
            raise ValueError("variant must be delta_rule, gdn, or kda")
        super().__init__(input_dim, hidden_dim, key_dim, value_dim, conv_size)
        self.variant = variant
        del self.erase, self.write
        self.beta = nn.Linear(hidden_dim, 1)
        if variant == "delta_rule":
            del self.forget, self.log_decay_rate, self.decay_bias
        elif variant == "gdn":
            self.forget = nn.Linear(hidden_dim, 1)
            self.log_decay_rate = nn.Parameter(torch.zeros(1))
            self.decay_bias = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, state=None):
        if x.ndim != 3 or x.shape[1] == 0:
            raise ValueError(
                "input must have non-empty [batch, sequence, feature] shape"
            )
        h = self.input_proj(x)
        projections = (self.q_proj(h), self.k_proj(h), self.v_proj(h))
        if state is None:
            memory = x.new_zeros((x.shape[0], self.key_dim, self.value_dim))
            history = tuple(
                p.new_zeros((x.shape[0], self.conv_size - 1, p.shape[-1]))
                for p in projections
            )
        else:
            memory, history = state
        values, new_history = [], []
        for projected, previous, conv in zip(
            projections, history, (self.q_conv, self.k_conv, self.v_conv)
        ):
            joined = torch.cat((previous, projected), dim=1)
            values.append(F.silu(conv(joined.transpose(1, 2)).transpose(1, 2)))
            new_history.append(
                joined[:, -(self.conv_size - 1) :]
                if self.conv_size > 1
                else joined[:, :0]
            )
        q, k, v = values
        q = F.normalize(q, dim=-1, eps=1e-6)
        k = F.normalize(k, dim=-1, eps=1e-6)
        beta = self.beta(h).sigmoid()
        if self.variant == "delta_rule":
            decay = torch.ones_like(beta)
        else:
            decay = torch.exp(
                -self.log_decay_rate.exp()
                * F.softplus(self.forget(h) + self.decay_bias)
            )
        outputs = []
        for t in range(x.shape[1]):
            memory = memory * decay[:, t, :, None]
            old = torch.einsum("bkv,bk->bv", memory, k[:, t])
            correction = beta[:, t] * (v[:, t] - old)
            memory = memory + k[:, t, :, None] * correction[:, None, :]
            outputs.append(torch.einsum("bkv,bk->bv", memory, q[:, t]))
        mixed = torch.stack(outputs, dim=1)
        mixed = self.output_proj(self.norm(mixed) * F.silu(self.output_gate(h)))
        return self.head(h + mixed).squeeze(-1), (memory, tuple(new_history))
