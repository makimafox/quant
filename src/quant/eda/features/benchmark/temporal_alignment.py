"""Explicit date-lag joins and native-observation forward-return target alignment.

Assumed availability is recorded as an assumption and always leaves historical
PIT evidence UNKNOWN. These helpers do not authorize target construction or
model execution; callers must invoke them only after the applicable operation
controls permit the work.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from quant.eda.features.benchmark.splits import validate_target_timing


@dataclass(frozen=True)
class AvailabilityLagAssumption:
    """A named, explicit lag used for retrospective as-of alignment."""

    assumption_id: str
    lag: pd.Timedelta
    description: str

    def __post_init__(self) -> None:
        if not isinstance(self.assumption_id, str) or not self.assumption_id.strip():
            raise ValueError("assumption_id must be a nonempty string")
        try:
            lag = pd.Timedelta(self.lag)
        except (TypeError, ValueError) as exc:
            raise ValueError("lag must be a valid nonnegative Timedelta") from exc
        if pd.isna(lag) or lag < pd.Timedelta(0):
            raise ValueError("lag must be a valid nonnegative Timedelta")
        if not isinstance(self.description, str) or not self.description.strip():
            raise ValueError("assumption description must be nonempty")
        object.__setattr__(self, "lag", lag)


def _aware_utc(values: Sequence[object], name: str) -> pd.Series:
    raw = list(values)
    if not raw or any(value is None or pd.isna(value) for value in raw):
        raise ValueError(f"{name} must contain explicit non-missing timestamps")
    parsed: list[pd.Timestamp] = []
    for value in raw:
        try:
            stamp = pd.Timestamp(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must contain valid timestamps") from exc
        if stamp.tzinfo is None:
            raise ValueError(f"{name} must contain timezone-aware timestamps")
        parsed.append(stamp.tz_convert("UTC"))
    return pd.Series(
        pd.DatetimeIndex(parsed), index=getattr(values, "index", None), name=name
    )


def assumed_availability_asof_join(
    origins: pd.DataFrame,
    source: pd.DataFrame,
    *,
    left_time: str,
    source_time: str,
    assumption: AvailabilityLagAssumption,
    by: str | Sequence[str] | None = None,
    suffixes: tuple[str, str] = ("", "_source"),
) -> pd.DataFrame:
    """Backward as-of join using a named assumed availability lag.

    A source value may join only when ``source_time + assumption.lag`` is no
    later than the origin timestamp. Matched rows carry ``availability_timing_status
    = ASSUMED`` and every row carries ``historical_pit_evidence = UNKNOWN``.
    Unmatched origins remain in place and have status ``NO_PRIOR_SOURCE``.
    """
    if not isinstance(assumption, AvailabilityLagAssumption):
        raise TypeError("assumption must be an AvailabilityLagAssumption")
    if left_time not in origins or source_time not in source:
        raise ValueError("left_time and source_time columns must exist")
    group_columns = [by] if isinstance(by, str) else list(by or ())
    missing = [
        column
        for column in group_columns
        if column not in origins or column not in source
    ]
    if missing:
        raise ValueError(f"as-of join grouping columns are missing: {missing}")
    if origins[group_columns].isna().any().any() if group_columns else False:
        raise ValueError("origin grouping keys must be non-missing")
    if source[group_columns].isna().any().any() if group_columns else False:
        raise ValueError("source grouping keys must be non-missing")
    reserved = {
        "matched_source_observation_at",
        "assumed_available_at",
        "availability_timing_status",
        "availability_assumption_id",
        "historical_pit_evidence",
        "__phase85_assumed_available_at",
        "__phase85_row_order",
    }
    collisions = reserved.intersection(origins.columns)
    if collisions:
        raise ValueError(
            f"origin columns use reserved temporal metadata names: {sorted(collisions)}"
        )
    left = origins.copy()
    left["__phase85_row_order"] = np.arange(len(left), dtype=np.int64)
    left[left_time] = _aware_utc(left[left_time], left_time).to_numpy()
    if source.empty:
        result = left.copy()
        result["matched_source_observation_at"] = pd.NaT
        result["assumed_available_at"] = pd.NaT
        result["availability_timing_status"] = "NO_PRIOR_SOURCE"
        result["availability_assumption_id"] = assumption.assumption_id
        result["historical_pit_evidence"] = "UNKNOWN"
        return result

    right = source.copy()
    source_times = _aware_utc(right[source_time], source_time)
    right["matched_source_observation_at"] = source_times.to_numpy()
    right["assumed_available_at"] = source_times.to_numpy() + assumption.lag
    if (
        "matched_source_observation_at" in source.columns
        or "assumed_available_at" in source.columns
    ):
        raise ValueError("source columns collide with reserved temporal metadata names")
    right["__phase85_assumed_available_at"] = right["assumed_available_at"]
    # Distinct observations that become available at the same instant are
    # ambiguous under an as-of join, so fail instead of silently choosing one.
    duplicate_keys = [*group_columns, "__phase85_assumed_available_at"]
    if right.duplicated(duplicate_keys, keep=False).any():
        raise ValueError(
            "source rows have ambiguous duplicate assumed-availability timestamps"
        )

    left = left.sort_values([left_time, *group_columns], kind="stable")
    right = right.sort_values(
        ["__phase85_assumed_available_at", *group_columns], kind="stable"
    )
    result = pd.merge_asof(
        left,
        right,
        left_on=left_time,
        right_on="__phase85_assumed_available_at",
        by=group_columns or None,
        direction="backward",
        allow_exact_matches=True,
        suffixes=suffixes,
    )
    result["availability_timing_status"] = np.where(
        result["matched_source_observation_at"].notna(), "ASSUMED", "NO_PRIOR_SOURCE"
    )
    result["availability_assumption_id"] = assumption.assumption_id
    result["historical_pit_evidence"] = "UNKNOWN"
    matched = result["assumed_available_at"].notna()
    if (
        result.loc[matched, "assumed_available_at"] > result.loc[matched, left_time]
    ).any():
        raise AssertionError(
            "backward as-of join selected a future assumed-availability row"
        )
    result = result.sort_values("__phase85_row_order", kind="stable")
    return result.drop(
        columns=["__phase85_row_order", "__phase85_assumed_available_at"]
    ).reset_index(drop=True)


def build_forward_log_return_target(
    frame: pd.DataFrame,
    *,
    close_column: str = "close",
    observation_time_column: str = "observation_time",
    prediction_cutoff_column: str = "prediction_cutoff",
    label_available_at_column: str = "label_available_at",
    horizon_rows: int,
    group_columns: Sequence[str] = (),
) -> pd.DataFrame:
    """Create row-aligned native-horizon log-return labels and price anchors.

    The final ``horizon_rows`` origins in each group remain present with null
    target/timing fields. Values are computed only within each group. The
    input ``label_available_at_column`` is the per-observation label clock;
    the output ``label_available_at`` is replaced by the future horizon row's
    clock. This function is pure transformation code and does not authorize its
    use on any dataset.
    """
    if type(horizon_rows) is not int or horizon_rows < 1:
        raise ValueError("horizon_rows must be a positive integer")
    groups = tuple(group_columns)
    required = {
        close_column,
        observation_time_column,
        prediction_cutoff_column,
        label_available_at_column,
        *groups,
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"target input is missing required columns: {sorted(missing)}")
    if (
        "target" in frame
        or "origin_close" in frame
        or "target_interval_start" in frame
        or "target_realization_time" in frame
    ):
        raise ValueError("target output columns already exist in input frame")
    if groups and frame[list(groups)].isna().any().any():
        raise ValueError("target grouping keys must be non-missing")
    closes = pd.to_numeric(frame[close_column], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(closes).all() or (closes <= 0).any():
        raise ValueError("close values must be finite positive numbers")
    observations = _aware_utc(frame[observation_time_column], observation_time_column)
    cutoffs = _aware_utc(frame[prediction_cutoff_column], prediction_cutoff_column)
    label_clocks = _aware_utc(
        frame[label_available_at_column], label_available_at_column
    )
    if (cutoffs < observations).any():
        raise ValueError(
            "prediction cutoff cannot precede the current observation time"
        )

    n = len(frame)
    targets = np.full(n, np.nan, dtype=float)
    starts: list[object] = [pd.NaT] * n
    realizations: list[object] = [pd.NaT] * n
    label_availability: list[object] = [pd.NaT] * n
    origin_closes = closes.copy()
    work = pd.DataFrame(
        {"__position": np.arange(n), "__observation": observations.to_numpy()}
    )
    for column in groups:
        work[column] = frame[column].to_numpy()
    if groups:
        grouped_positions = work.sort_values(
            [*groups, "__observation"], kind="stable"
        ).groupby(list(groups), sort=False, dropna=False)
        position_groups = [
            part["__position"].to_numpy(dtype=int) for _, part in grouped_positions
        ]
    else:
        position_groups = [
            work.sort_values("__observation", kind="stable")["__position"].to_numpy(
                dtype=int
            )
        ]

    for positions in position_groups:
        times = observations.iloc[positions].reset_index(drop=True)
        if times.duplicated().any() or not times.is_monotonic_increasing:
            raise ValueError(
                "observation times must be ordered and unique within each group"
            )
        for local_position in range(max(0, len(positions) - horizon_rows)):
            origin = int(positions[local_position])
            next_observation = int(positions[local_position + 1])
            future = int(positions[local_position + horizon_rows])
            if observations.iloc[next_observation] <= cutoffs.iloc[origin]:
                raise ValueError(
                    "target interval must begin strictly after prediction cutoff"
                )
            targets[origin] = np.log(closes[future] / closes[origin])
            starts[origin] = observations.iloc[next_observation]
            realizations[origin] = observations.iloc[future]
            label_availability[origin] = label_clocks.iloc[future]

    result = frame.copy()
    result["target"] = targets
    result["origin_close"] = origin_closes
    # Expose the canonical contract regardless of the caller's source schema.
    result["prediction_cutoff"] = cutoffs.to_numpy()
    result["target_interval_start"] = pd.to_datetime(starts, utc=True)
    result["target_realization_time"] = pd.to_datetime(realizations, utc=True)
    result["label_available_at"] = pd.to_datetime(label_availability, utc=True)
    valid = result["target"].notna()
    if valid.any():
        validate_target_timing(
            result.loc[
                valid,
                [
                    "prediction_cutoff",
                    "target_interval_start",
                    "target_realization_time",
                    "label_available_at",
                ],
            ]
        )
    return result
