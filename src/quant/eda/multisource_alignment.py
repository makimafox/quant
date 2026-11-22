"""Exploratory market joins using date-label chronology only.

These scenarios do not establish event time, publication time, or historical
availability. They select prior source observations under an explicit lag
assumption and label every matched value ``ASSUMED_AVAILABILITY``.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Iterable

import numpy as np
import pandas as pd


MAX_ASOF_AGE_DAYS = 4
SUPPORTED_LAGS = (1, 2, 3)
RETURN_FORMULA = "log(close_t / close_previous_source_observation)"


def _date_labels(values: Iterable[object], name: str) -> pd.DatetimeIndex:
    """Parse strict YYYY-MM-DD labels (or date objects), rejecting clocks."""
    parsed: list[pd.Timestamp] = []
    for value in values:
        if isinstance(value, str):
            if (
                not pd.Series([value], dtype="string")
                .str.fullmatch(r"\d{4}-\d{2}-\d{2}")
                .iloc[0]
            ):
                raise ValueError(f"{name} must contain date-only YYYY-MM-DD labels")
            try:
                stamp = pd.Timestamp(datetime.strptime(value, "%Y-%m-%d").date())
            except ValueError as exc:
                raise ValueError(f"{name} contains an invalid calendar date") from exc
        elif isinstance(value, (datetime, pd.Timestamp, np.datetime64)):
            stamp = pd.Timestamp(value)
            if stamp.tzinfo is not None or stamp != stamp.normalize():
                raise ValueError(
                    f"{name} must contain date-only labels, not clock timestamps"
                )
            stamp = stamp.normalize()
        elif isinstance(value, date):
            stamp = pd.Timestamp(value)
        else:
            raise ValueError(f"{name} must contain date-only YYYY-MM-DD labels")
        parsed.append(stamp)
    result = pd.DatetimeIndex(parsed)
    if result.empty or result.hasnans:
        raise ValueError(f"{name} must be nonempty and contain valid date labels")
    if result.has_duplicates or not result.is_monotonic_increasing:
        raise ValueError(f"{name} labels must be unique and strictly increasing")
    return result


def build_market_lag_scenarios(
    decision_dates: Iterable[object],
    source_dates: Iterable[object],
    source_close: Iterable[float],
    *,
    source_id: str,
    lags: Iterable[int] = SUPPORTED_LAGS,
    max_age_days: int = MAX_ASOF_AGE_DAYS,
) -> dict[int, pd.DataFrame]:
    """Join source returns to decisions under explicit strict-prior lag profiles.

    Lag 1 selects the latest source return whose observation date is strictly
    before the decision label; lag 2 and lag 3 select the second and third latest
    returns, respectively. Source returns are calculated on the source's own
    observation chronology. Matches older than ``max_age_days`` are marked
    stale and have no value. No interpolation, filling, or clock inference is
    performed. The returned frames preserve decision input order.
    """
    decisions = _date_labels(decision_dates, "decision_dates")
    observations = _date_labels(source_dates, "source_dates")
    if not isinstance(source_id, str) or not source_id.strip():
        raise ValueError("source_id must be a nonempty string")
    lag_values = tuple(lags)
    if (
        not lag_values
        or len(set(lag_values)) != len(lag_values)
        or any(
            isinstance(lag, bool)
            or not isinstance(lag, (int, np.integer))
            or lag not in SUPPORTED_LAGS
            for lag in lag_values
        )
    ):
        raise ValueError("lags must be unique members of (1, 2, 3)")
    if (
        isinstance(max_age_days, bool)
        or not isinstance(max_age_days, int)
        or max_age_days < 0
    ):
        raise ValueError("max_age_days must be a nonnegative integer")

    closes = pd.to_numeric(pd.Series(list(source_close)), errors="coerce").to_numpy(
        dtype=float
    )
    if len(closes) != len(observations):
        raise ValueError("source_dates and source_close must have equal lengths")
    if not np.isfinite(closes).all() or (closes <= 0).any():
        raise ValueError("source_close values must be finite and positive")

    returns = np.diff(np.log(closes))
    return_dates = observations[1:]
    output: dict[int, pd.DataFrame] = {}
    for lag in lag_values:
        records = []
        for decision in decisions:
            prior_positions = np.flatnonzero(return_dates < decision)
            if len(prior_positions) < lag:
                records.append((pd.NaT, np.nan, np.nan, "MISSING_NO_PRIOR_OBSERVATION"))
                continue
            position = int(prior_positions[-lag])
            observation_date = return_dates[position]
            age = int((decision - observation_date).days)
            if age > max_age_days:
                records.append((observation_date, age, np.nan, "MISSING_STALE"))
            else:
                records.append(
                    (
                        observation_date,
                        age,
                        float(returns[position]),
                        "ASSUMED_AVAILABILITY",
                    )
                )
        frame = pd.DataFrame(
            {
                "decision_date": decisions.strftime("%Y-%m-%d"),
                "source_id": source_id,
                "source_observation_date": [
                    None if pd.isna(row[0]) else row[0].strftime("%Y-%m-%d")
                    for row in records
                ],
                "source_age_days": [row[1] for row in records],
                "source_log_return": [row[2] for row in records],
                "availability_status": [row[3] for row in records],
                "lag": int(lag),
                "scenario_profile": f"strict_prior_observation_lag_{lag}_max_age_{max_age_days}d",
                "actual_known_at": "UNKNOWN",
            }
        )
        frame.attrs["scenario_metadata"] = {
            "source_id": source_id,
            "formula": RETURN_FORMULA,
            "lag_definition": "k-th latest source log return with source observation date strictly before decision date label",
            "lag": int(lag),
            "max_asof_age_days": max_age_days,
            "clock_semantics": "date-label chronology only; no event-time or timezone inference",
            "availability_status_for_matches": "ASSUMED_AVAILABILITY",
            "actual_known_at": "UNKNOWN",
            "interpolation": "NONE",
            "fill": "NONE",
        }
        output[int(lag)] = frame
    return output
