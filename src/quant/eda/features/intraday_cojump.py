"""Session-local synchronized co-jump rate from paired one-minute returns.

This module validates array shape, numeric integrity, scale and coverage only.
Callers must independently establish source clock synchronization, contract and
session validity, and quote-age validity before passing observations here.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


MAD_NORMALIZER = 1.4826
THRESHOLD_MULTIPLIER = 4.0
MIN_COVERAGE = 0.95


def intraday_cojump_feature(
    gc_returns: Sequence[float],
    vx_returns: Sequence[float],
    *,
    expected_bins: int,
    clock_validated: bool,
    contract_session_validated: bool,
    quote_age_validated: bool,
    min_coverage: float = MIN_COVERAGE,
) -> dict[str, float | int]:
    """Return normalized co-jump fraction and auditable session diagnostics.

    Arrays must contain only the canonical intersection of valid paired bins;
    there is no imputation, filtering, or scale fitting across sessions.
    """
    if not (clock_validated and contract_session_validated and quote_age_validated):
        raise ValueError(
            "upstream clock, contract/session, and quote-age validation are required"
        )
    gc, vx = np.asarray(gc_returns, dtype=float), np.asarray(vx_returns, dtype=float)
    if gc.ndim != 1 or vx.ndim != 1 or gc.size == 0 or gc.shape != vx.shape:
        raise ValueError(
            "paired returns must be nonempty equal-length one-dimensional arrays"
        )
    if not np.isfinite(gc).all() or not np.isfinite(vx).all():
        raise ValueError("paired returns must be finite")
    if (
        isinstance(expected_bins, bool)
        or not isinstance(expected_bins, (int, np.integer))
        or expected_bins < 1
    ):
        raise ValueError("expected_bins must be a positive integer")
    if not np.isfinite(min_coverage) or not (0 < min_coverage <= 1):
        raise ValueError("min_coverage must be finite and in (0, 1]")
    coverage = gc.size / expected_bins
    if coverage > 1.0 or coverage < min_coverage:
        raise ValueError("paired-bin coverage is outside the accepted session range")

    def scale(x: np.ndarray) -> float:
        center = float(np.median(x))
        value = MAD_NORMALIZER * float(np.median(np.abs(x - center)))
        if not np.isfinite(value) or value <= 0:
            raise ValueError("each session MAD scale must be finite and positive")
        return value

    gc_scale, vx_scale = scale(gc), scale(vx)
    gc_jump = np.abs(gc) > THRESHOLD_MULTIPLIER * gc_scale
    vx_jump = np.abs(vx) > THRESHOLD_MULTIPLIER * vx_scale
    count = int(np.count_nonzero(gc_jump & vx_jump))
    return {
        "cojump_fraction": count / gc.size,
        "cojump_count": count,
        "valid_paired_bins": int(gc.size),
        "expected_bins": int(expected_bins),
        "coverage": float(coverage),
        "gc_scale": gc_scale,
        "vx_scale": vx_scale,
        "threshold_multiplier": THRESHOLD_MULTIPLIER,
    }
