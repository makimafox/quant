"""Explicit row-order target contracts for unverified exploratory research.

Observation labels are ordering identifiers, not authenticated market clocks.
The forward outcome at origin t consumes returns t+1 through t+h; no target is
available until its ending observation has actually become available.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np
import pandas as pd


TARGET_CONTRACT_VERSION = "1.0.0"
SUPPORTED_HORIZONS = (1, 5, 20)


@dataclass(frozen=True)
class TargetContract:
    target_id: str
    version: str
    horizon: int
    formula: str
    units: str
    decision_time: str
    target_start: str
    target_end: str
    label_available_at: str
    overlap_policy: str
    missingness: str
    interpretation: str
    classification: str = "UNVERIFIED_EXPLORATORY_REAL"

    def to_dict(self) -> dict:
        return asdict(self)


def target_contracts(
    horizons: Sequence[int] = SUPPORTED_HORIZONS,
) -> list[TargetContract]:
    hs = tuple(horizons)
    if (
        not hs
        or len(set(hs)) != len(hs)
        or any(isinstance(h, bool) or h not in SUPPORTED_HORIZONS for h in hs)
    ):
        raise ValueError("horizons must be unique members of 1, 5, 20")
    contracts = []
    for h in hs:
        common = dict(
            version=TARGET_CONTRACT_VERSION,
            horizon=h,
            decision_time="After origin close is assumed complete; actual clock and known_at are unverified.",
            target_start="Origin close at observation t; first return increment ends at t+1.",
            target_end=f"Close at observation t+{h}.",
            label_available_at=f"No earlier than completed and available close at t+{h}; actual clock unverified.",
            overlap_policy="Adjacent h-row outcomes share h-1 increments; purge overlapping closed label intervals.",
            missingness="Preserve missing trailing h targets; do not fill.",
        )
        contracts.append(
            TargetContract(
                target_id=f"forward_log_return_h{h}",
                formula=f"log(close[t+{h}]/close[t])",
                units="log return",
                interpretation="Future close-to-close log return; execution is not modeled.",
                **common,
            )
        )
        contracts.append(
            TargetContract(
                target_id=f"forward_realized_volatility_h{h}",
                formula=f"sqrt(sum(log(close[i]/close[i-1])**2 for i=t+1..t+{h}))",
                units="root sum squared log returns",
                interpretation="Future realized return magnitude proxy; not annualized.",
                **common,
            )
        )
        contracts.append(
            TargetContract(
                target_id=f"forward_realized_variance_h{h}",
                formula=f"sum(log(close[i]/close[i-1])**2 for i=t+1..t+{h})",
                units="squared log returns",
                interpretation="Future cumulative realized variance; unannualized and suitable as QLIKE target.",
                **common,
            )
        )
    return contracts


def build_targets(
    close: pd.Series, horizons: Sequence[int] = SUPPORTED_HORIZONS
) -> pd.DataFrame:
    """Construct targets and their row-label endpoints without fitting parameters."""
    contracts = target_contracts(horizons)
    if not isinstance(close, pd.Series) or close.empty:
        raise ValueError("close must be a nonempty pandas Series")
    if not close.index.is_unique or not close.index.is_monotonic_increasing:
        raise ValueError("observation labels must be unique and strictly chronological")
    values = pd.to_numeric(close, errors="coerce").astype(float)
    if not np.isfinite(values.to_numpy()).all() or (values <= 0).any():
        raise ValueError("close values must be finite and positive")
    hs = sorted({c.horizon for c in contracts})
    if len(values) <= max(hs):
        raise ValueError("insufficient observations for requested target horizons")
    log_close = np.log(values)
    increments = log_close.diff()
    labels = pd.Series(values.index, index=values.index)
    out = pd.DataFrame(index=values.index)
    for h in hs:
        out[f"forward_log_return_h{h}"] = log_close.shift(-h) - log_close
        forward_variance = increments.pow(2).rolling(h, min_periods=h).sum().shift(-h)
        out[f"forward_realized_variance_h{h}"] = forward_variance
        out[f"forward_realized_volatility_h{h}"] = forward_variance.pow(0.5)
        out[f"historical_realized_volatility_h{h}"] = (
            increments.pow(2).rolling(h, min_periods=h).sum().pow(0.5)
        )
        out[f"label_end_h{h}"] = labels.shift(-h)
    return out
