"""Validation primitives that preserve time order and purge overlapping labels.

These helpers define engineering splits only. They do not authenticate source
clocks, establish a holdout, or authorize model claims.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PurgedFold:
    """One expanding-window training/validation fold, represented by positions."""

    fold: int
    train_indices: tuple[int, ...]
    validation_indices: tuple[int, ...]
    purged_indices: tuple[int, ...]
    embargoed_indices: tuple[int, ...]
    validation_start: str
    validation_end: str


def _utc_index(values: Sequence[object], name: str) -> pd.DatetimeIndex:
    try:
        raw = list(values)
        stamps = [pd.Timestamp(value) for value in raw]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain valid timestamps") from exc
    if any(stamp.tzinfo is None for stamp in stamps):
        raise ValueError(f"{name} must contain timezone-aware timestamps")
    parsed = pd.DatetimeIndex(pd.to_datetime(stamps, utc=True, errors="raise"))
    if parsed.isna().any():
        raise ValueError(f"{name} must not contain missing timestamps")
    return parsed


def create_purged_walk_forward_splits(
    decision_times: Sequence[object],
    label_end_times: Sequence[object],
    *,
    n_splits: int = 3,
    min_train_size: int,
    embargo_observations: int = 0,
) -> tuple[PurgedFold, ...]:
    """Create expanding chronological folds, purging labels that reach validation.

    Validation windows partition the observations after ``min_train_size``.
    Each fold's candidate training set contains only earlier decisions. Labels
    whose interval reaches or crosses the first validation decision are purged;
    the configured observation embargo is then removed immediately before the
    validation boundary. No shuffling or random sampling is performed.

    ``label_end_times`` must represent the last instant used to construct each
    target (inclusive). If label availability is later than target end, callers
    should pass that later timestamp to enforce a stricter training cutoff.
    """
    decisions = _utc_index(decision_times, "decision_times")
    label_ends = _utc_index(label_end_times, "label_end_times")
    n = len(decisions)
    if n != len(label_ends):
        raise ValueError("decision_times and label_end_times must have equal lengths")
    if n < 2 or not decisions.is_monotonic_increasing or decisions.has_duplicates:
        raise ValueError(
            "decision_times must be strictly increasing with at least two rows"
        )
    if (label_ends < decisions).any():
        raise ValueError("each label_end_time must be at or after its decision_time")
    if isinstance(n_splits, bool) or not isinstance(n_splits, int) or n_splits < 1:
        raise ValueError("n_splits must be a positive integer")
    if (
        isinstance(min_train_size, bool)
        or not isinstance(min_train_size, int)
        or min_train_size < 1
        or min_train_size >= n
    ):
        raise ValueError("min_train_size must be between 1 and len(data) - 1")
    if (
        isinstance(embargo_observations, bool)
        or not isinstance(embargo_observations, int)
        or embargo_observations < 0
    ):
        raise ValueError("embargo_observations must be a non-negative integer")

    remaining = n - min_train_size
    if n_splits > remaining:
        raise ValueError(
            "n_splits cannot exceed observations available after min_train_size"
        )
    blocks = np.array_split(np.arange(min_train_size, n), n_splits)
    folds: list[PurgedFold] = []
    for fold_number, block in enumerate(blocks, start=1):
        start = int(block[0])
        candidates = list(range(start))
        embargoed = candidates[-embargo_observations:] if embargo_observations else []
        embargo_set = set(embargoed)
        eligible = [idx for idx in candidates if idx not in embargo_set]
        validation_start = decisions[start]
        purged = [idx for idx in eligible if label_ends[idx] >= validation_start]
        purged_set = set(purged)
        train = tuple(idx for idx in eligible if idx not in purged_set)
        if not train:
            raise ValueError(
                f"fold {fold_number} has no training observations after purge/embargo"
            )
        folds.append(
            PurgedFold(
                fold=fold_number,
                train_indices=train,
                validation_indices=tuple(int(idx) for idx in block),
                purged_indices=tuple(purged),
                embargoed_indices=tuple(embargoed),
                validation_start=validation_start.isoformat(),
                validation_end=decisions[int(block[-1])].isoformat(),
            )
        )
    return tuple(folds)


def holm_adjust(p_values: Sequence[float]) -> tuple[float, ...]:
    """Return Holm step-down adjusted p-values in original hypothesis order."""
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("p_values must be a one-dimensional sequence in [0, 1]")
    n = len(p)
    if n == 0:
        return ()
    order = np.argsort(p, kind="stable")
    sorted_adjusted = np.maximum.accumulate((n - np.arange(n)) * p[order])
    sorted_adjusted = np.minimum(sorted_adjusted, 1.0)
    adjusted = np.empty(n, dtype=float)
    adjusted[order] = sorted_adjusted
    return tuple(float(value) for value in adjusted)
