"""Causal calendar alignment helpers for cross-market feature series."""

from __future__ import annotations

import pandas as pd


def bounded_backward_asof(
    values: pd.Series,
    target_dates: pd.Index | pd.Series,
    *,
    max_age_days: int = 3,
) -> pd.Series:
    """Align the latest source value at or before each target date within an age limit."""
    if isinstance(max_age_days, bool) or not isinstance(max_age_days, int) or max_age_days < 0:
        raise ValueError("max_age_days must be a nonnegative integer")

    targets = pd.DatetimeIndex(pd.to_datetime(target_dates, errors="coerce"))
    if targets.isna().any() or not targets.is_monotonic_increasing:
        raise ValueError("target dates must be valid and chronological")

    source = pd.DataFrame(
        {
            "source_date": pd.to_datetime(values.index, errors="coerce"),
            "value": pd.to_numeric(values, errors="coerce").to_numpy(),
        }
    ).dropna(subset=["source_date", "value"])
    if source["source_date"].duplicated().any():
        raise ValueError("source series dates must be unique")
    source = source.sort_values("source_date")
    target = pd.DataFrame({"target_date": targets})
    aligned = pd.merge_asof(
        target,
        source,
        left_on="target_date",
        right_on="source_date",
        direction="backward",
        tolerance=pd.Timedelta(days=max_age_days),
        allow_exact_matches=True,
    )
    return pd.Series(aligned["value"].to_numpy(), index=targets, dtype=float)
