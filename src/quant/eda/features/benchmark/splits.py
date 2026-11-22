"""Strict temporal contracts and reusable walk-forward split wrappers.

The split primitive delegates to the repository's generic label-interval
purging utility. It does not repair, infer, or normalize missing source clocks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from quant.eda.validation.chronological import (
    PurgedFold,
    create_purged_walk_forward_splits,
)


@dataclass(frozen=True)
class TemporalColumns:
    observation_time: str = "observation_timestamp"
    feature_available_at: str = "available_at"
    prediction_cutoff: str = "prediction_cutoff"
    target_interval_start: str = "target_interval_start"
    target_realization: str = "target_realization_time"
    label_available_at: str = "label_available_at"


@dataclass(frozen=True)
class TrainValidationTestDesign:
    """Walk-forward validation on development rows plus a distinct final test."""

    validation_folds: tuple[PurgedFold, ...]
    final_test_fold: PurgedFold
    test_start_position: int
    test_exposure_status: str


def _strict_utc(values: Sequence[object], name: str) -> pd.Series:
    """Parse explicit aware timestamps; never infer timezone or replace nulls."""
    raw = list(values)
    if not raw or any(value is None or pd.isna(value) for value in raw):
        raise ValueError(f"{name} must contain explicit non-missing timestamps")
    parsed = []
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


def validate_feature_timing(
    frame: pd.DataFrame, columns: TemporalColumns = TemporalColumns()
) -> pd.DataFrame:
    """Validate explicit feature, observation and cutoff clocks on every row."""
    required = (
        columns.observation_time,
        columns.feature_available_at,
        columns.prediction_cutoff,
    )
    missing = [name for name in required if name not in frame]
    if missing:
        raise ValueError(f"missing required explicit timing columns: {missing}")
    result = frame.copy()
    observation = _strict_utc(
        result[columns.observation_time], columns.observation_time
    )
    available = _strict_utc(
        result[columns.feature_available_at], columns.feature_available_at
    )
    cutoff = _strict_utc(result[columns.prediction_cutoff], columns.prediction_cutoff)
    if (observation > cutoff).any():
        raise ValueError("observation time cannot be later than prediction cutoff")
    if (available > cutoff).any():
        raise ValueError("feature availability exceeds prediction cutoff")
    result[columns.observation_time] = observation.to_numpy()
    result[columns.feature_available_at] = available.to_numpy()
    result[columns.prediction_cutoff] = cutoff.to_numpy()
    return result


def validate_target_timing(
    frame: pd.DataFrame,
    columns: TemporalColumns = TemporalColumns(),
) -> pd.DataFrame:
    """Require future target intervals and explicit realization/availability."""
    required = (
        columns.prediction_cutoff,
        columns.target_interval_start,
        columns.target_realization,
        columns.label_available_at,
    )
    missing = [name for name in required if name not in frame]
    if missing:
        raise ValueError(f"missing explicit target timing columns: {missing}")
    result = frame.copy()
    cutoff = _strict_utc(result[columns.prediction_cutoff], columns.prediction_cutoff)
    start = _strict_utc(
        result[columns.target_interval_start], columns.target_interval_start
    )
    end = _strict_utc(result[columns.target_realization], columns.target_realization)
    available = _strict_utc(
        result[columns.label_available_at], columns.label_available_at
    )
    if (start <= cutoff).any():
        raise ValueError("target interval must begin strictly after prediction cutoff")
    if (start > end).any():
        raise ValueError("target realization must be at or after target interval start")
    if (available < end).any():
        raise ValueError("label availability must be at or after target realization")
    for name, values in (
        (columns.prediction_cutoff, cutoff),
        (columns.target_interval_start, start),
        (columns.target_realization, end),
        (columns.label_available_at, available),
    ):
        result[name] = values.to_numpy()
    return result


def assert_non_overlapping_target_intervals(
    starts: Sequence[object], ends: Sequence[object], *, name: str = "target intervals"
) -> None:
    """Reject any pair of intersecting closed target intervals."""
    start = _strict_utc(starts, f"{name} start")
    end = _strict_utc(ends, f"{name} end")
    if len(start) != len(end):
        raise ValueError(f"{name} start/end lengths differ")
    if (start > end).any():
        raise ValueError(f"{name} contain reversed intervals")
    order = start.sort_values(kind="stable").index
    sorted_starts = start.loc[order].reset_index(drop=True)
    sorted_ends = end.loc[order].reset_index(drop=True)
    if (
        len(sorted_starts) > 1
        and (
            sorted_starts.iloc[1:].reset_index(drop=True)
            <= sorted_ends.iloc[:-1].cummax().reset_index(drop=True)
        ).any()
    ):
        raise ValueError(f"overlapping {name} are not permitted")


def assert_no_train_evaluation_label_overlap(
    train_indices: Sequence[int],
    evaluation_indices: Sequence[int],
    starts: Sequence[object],
    ends: Sequence[object],
) -> None:
    """Reject closed target-interval intersections across a split boundary.

    Evaluation labels may overlap one another (as forward-horizon labels
    commonly do); only training/evaluation contamination is prohibited.
    """
    start = _strict_utc(starts, "target_interval_start")
    end = _strict_utc(ends, "target_realization_time")
    if len(start) != len(end) or (start > end).any():
        raise ValueError("target intervals must be complete and ordered")
    train = list(train_indices)
    evaluation = list(evaluation_indices)
    for train_index in train:
        if train_index < 0 or train_index >= len(start):
            raise ValueError("train split contains an out-of-range row")
    for eval_index in evaluation:
        if eval_index < 0 or eval_index >= len(start):
            raise ValueError("evaluation split contains an out-of-range row")
    if not train or not evaluation:
        return
    train_starts = start.iloc[train].array.asi8
    train_ends = end.iloc[train].array.asi8
    order = np.argsort(train_starts, kind="stable")
    sorted_starts = train_starts[order]
    prefix_max_ends = np.maximum.accumulate(train_ends[order])
    eval_starts = start.iloc[evaluation].array.asi8
    eval_ends = end.iloc[evaluation].array.asi8
    positions = np.searchsorted(sorted_starts, eval_ends, side="right") - 1
    valid = positions >= 0
    overlaps = np.zeros(len(evaluation), dtype=bool)
    overlaps[valid] = prefix_max_ends[positions[valid]] >= eval_starts[valid]
    if overlaps.any():
        raise ValueError("training target interval overlaps evaluation target interval")


def walk_forward_splits(
    decision_times: Sequence[object],
    target_realization_times: Sequence[object],
    *,
    n_splits: int = 3,
    min_train_size: int,
    embargo_observations: int = 0,
) -> tuple[PurgedFold, ...]:
    """Generate expanding folds with interval-end purging and row embargo.

    Inputs must already be sorted by unique decision time. The repository
    primitive purges training labels whose realization reaches the first
    evaluation cutoff and supports explicit observation embargoes.
    """
    return create_purged_walk_forward_splits(
        decision_times,
        target_realization_times,
        n_splits=n_splits,
        min_train_size=min_train_size,
        embargo_observations=embargo_observations,
    )


def train_validation_test_splits(
    decision_times: Sequence[object],
    label_available_times: Sequence[object],
    *,
    n_validation_splits: int,
    min_train_size: int,
    test_size: int,
    embargo_observations: int = 0,
    test_exposure_status: str,
) -> TrainValidationTestDesign:
    """Split development/validation history from a distinct final test interval.

    The final test interval is always the last ``test_size`` ordered rows.
    Validation folds are built only from earlier rows. Final-test training may
    use all pre-test rows only after purging outcomes reaching the test cutoff
    and applying the configured observation embargo.
    """
    decisions = _strict_utc(decision_times, "decision_times")
    labels = _strict_utc(label_available_times, "label_available_times")
    n = len(decisions)
    if (
        len(labels) != n
        or n < 2
        or not decisions.is_monotonic_increasing
        or decisions.duplicated().any()
    ):
        raise ValueError(
            "decision and label times must align and decisions must be ordered and unique"
        )
    if type(test_size) is not int or test_size < 1 or test_size >= n:
        raise ValueError("test_size must be a positive integer smaller than the sample")
    if test_exposure_status not in {
        "VERIFIED_UNEXPOSED",
        "EXPOSED",
        "UNKNOWN",
        "SOFTWARE_TEST_ONLY",
    }:
        raise ValueError("test_exposure_status must be explicit")
    test_start = n - test_size
    if test_start <= min_train_size:
        raise ValueError(
            "test interval leaves insufficient pre-test development observations"
        )
    if type(embargo_observations) is not int or embargo_observations < 0:
        raise ValueError("embargo_observations must be a nonnegative integer")
    validation_folds = None
    max_initial_train = test_start - n_validation_splits
    for candidate_train_size in range(min_train_size, max_initial_train + 1):
        try:
            candidate_folds = create_purged_walk_forward_splits(
                decisions.iloc[:test_start],
                labels.iloc[:test_start],
                n_splits=n_validation_splits,
                min_train_size=candidate_train_size,
                embargo_observations=embargo_observations,
            )
        except ValueError:
            continue
        if all(len(fold.train_indices) >= min_train_size for fold in candidate_folds):
            validation_folds = candidate_folds
            break
    if validation_folds is None:
        raise ValueError(
            "insufficient pre-test rows to meet minimum post-purge validation training size"
        )
    pretest_ids = list(range(test_start))
    embargoed = pretest_ids[-embargo_observations:] if embargo_observations else []
    embargoed_set = set(embargoed)
    candidates = [index for index in pretest_ids if index not in embargoed_set]
    cutoff = decisions.iloc[test_start]
    purged = [index for index in candidates if labels.iloc[index] >= cutoff]
    purged_set = set(purged)
    train = tuple(index for index in candidates if index not in purged_set)
    if len(train) < min_train_size:
        raise ValueError(
            "final test has fewer than min_train_size rows after purge and embargo"
        )
    test_indices = tuple(range(test_start, n))
    if not train:
        raise ValueError(
            "final test has no training observations after purge and embargo"
        )
    test_fold = PurgedFold(
        fold=n_validation_splits + 1,
        train_indices=train,
        validation_indices=test_indices,
        purged_indices=tuple(purged),
        embargoed_indices=tuple(embargoed),
        validation_start=decisions.iloc[test_start].isoformat(),
        validation_end=decisions.iloc[-1].isoformat(),
    )
    return TrainValidationTestDesign(
        validation_folds=validation_folds,
        final_test_fold=test_fold,
        test_start_position=test_start,
        test_exposure_status=test_exposure_status,
    )


def validate_snapshot_scope(
    frame: pd.DataFrame, *, dataset_id: str, instrument_id: str, snapshot_id: str
) -> None:
    """Reject mixed dataset, instrument, or snapshot rows before splitting."""
    required = {"dataset_id", "instrument_id", "source_snapshot_id"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"missing snapshot scope columns: {sorted(missing)}")
    if frame["dataset_id"].isna().any() or set(frame["dataset_id"].astype(str)) != {
        dataset_id
    }:
        raise ValueError("feature rows do not match the requested dataset")
    if frame["instrument_id"].isna().any() or set(
        frame["instrument_id"].astype(str)
    ) != {instrument_id}:
        raise ValueError("feature rows do not match the requested instrument")
    if frame["source_snapshot_id"].isna().any() or set(
        frame["source_snapshot_id"].astype(str)
    ) != {snapshot_id}:
        raise ValueError("mixed or unexpected source snapshots in feature rows")
