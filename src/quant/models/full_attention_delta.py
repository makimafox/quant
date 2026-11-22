"""Compatibility imports for causal full-attention delta models."""

from quant.models.neural.full_attention_delta import (
    CausalAttentionBlock,
    FullAttentionDeltaHybrid,
)

__all__ = ["CausalAttentionBlock", "FullAttentionDeltaHybrid"]
