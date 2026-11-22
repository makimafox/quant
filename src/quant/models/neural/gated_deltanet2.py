"""Reference recurrent Gated DeltaNet-2 token mixer for forecasting.

Implements the recurrent equations (8)-(12) and token mixer in section 3.5
of https://arxiv.org/abs/2605.22791, without fused or chunkwise kernels.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class GatedDeltaNet2(nn.Module):
    """Single-head causal token mixer with a scalar regression head.

    State contains the matrix memory and the previous projected q/k/v inputs
    required to continue the depthwise causal convolutions across chunks.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 32,
        key_dim: int = 16,
        value_dim: int = 16,
        conv_size: int = 4,
        scalar_erase: bool = False,
        scalar_write: bool = False,
    ):
        super().__init__()
        if min(input_dim, hidden_dim, key_dim, value_dim, conv_size) < 1:
            raise ValueError("model dimensions must be positive")
        self.key_dim, self.value_dim, self.conv_size = key_dim, value_dim, conv_size
        self.scalar_erase, self.scalar_write = scalar_erase, scalar_write
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.q_proj = nn.Linear(hidden_dim, key_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, key_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, value_dim, bias=False)
        self.q_conv = nn.Conv1d(key_dim, key_dim, conv_size, groups=key_dim)
        self.k_conv = nn.Conv1d(key_dim, key_dim, conv_size, groups=key_dim)
        self.v_conv = nn.Conv1d(value_dim, value_dim, conv_size, groups=value_dim)
        self.erase = nn.Linear(hidden_dim, key_dim)
        self.write = nn.Linear(hidden_dim, value_dim)
        self.forget = nn.Linear(hidden_dim, key_dim)
        self.log_decay_rate = nn.Parameter(torch.zeros(key_dim))
        self.decay_bias = nn.Parameter(torch.zeros(key_dim))
        self.output_gate = nn.Linear(hidden_dim, value_dim)
        self.output_proj = nn.Linear(value_dim, hidden_dim, bias=False)
        self.norm = nn.RMSNorm(value_dim)
        self.head = nn.Linear(hidden_dim, 1)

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
        erase, write = self.erase(h).sigmoid(), self.write(h).sigmoid()
        if self.scalar_erase:
            erase = erase.mean(dim=-1, keepdim=True).expand_as(erase)
        if self.scalar_write:
            write = write.mean(dim=-1, keepdim=True).expand_as(write)
        decay = torch.exp(
            -self.log_decay_rate.exp() * F.softplus(self.forget(h) + self.decay_bias)
        )
        outputs = []
        for t in range(x.shape[1]):
            memory = memory * decay[:, t, :, None]
            old = torch.einsum("bkv,bk->bv", memory, erase[:, t] * k[:, t])
            memory = (
                memory + k[:, t, :, None] * (write[:, t] * v[:, t] - old)[:, None, :]
            )
            outputs.append(torch.einsum("bkv,bk->bv", memory, q[:, t]))
        mixed = torch.stack(outputs, dim=1)
        mixed = self.output_proj(self.norm(mixed) * F.silu(self.output_gate(h)))
        return self.head(h + mixed).squeeze(-1), (memory, tuple(new_history))
