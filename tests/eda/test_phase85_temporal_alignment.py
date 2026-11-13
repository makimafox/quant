from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.eda.features.benchmark.temporal_alignment import (
    AvailabilityLagAssumption,
    assumed_availability_asof_join,
    build_forward_log_return_target,
)
from quant.eda.features.benchmark.splits import walk_forward_splits


def _times(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2026-01-01 16:00", periods=n, freq="D", tz="UTC")


def test_assumed_asof_join_lags_sources_and_keeps_pit_unknown() -> None:
    times = _times(4)
    origins = pd.DataFrame({"decision_time": times + pd.Timedelta(hours=1)})
    source = pd.DataFrame({
        "observed_at": list(times[:3]),
        "value": [10.0, 20.0, 30.0],
    })
    result = assumed_availability_asof_join(
        origins, source, left_time="decision_time", source_time="observed_at",
        assumption=AvailabilityLagAssumption(
            assumption_id="macro_daily_plus_one_day", lag=pd.Timedelta(days=1),
            description="One calendar day after observation date, unverified.",
        ),
    )

    assert pd.isna(result.loc[0, "value"])
    assert result["value"].iloc[1:].tolist() == [10.0, 20.0, 30.0]
    assert result.loc[1, "assumed_available_at"] <= result.loc[1, "decision_time"]
    assert result.loc[0, "availability_timing_status"] == "NO_PRIOR_SOURCE"
    assert set(result.loc[1:, "availability_timing_status"]) == {"ASSUMED"}
    assert set(result["historical_pit_evidence"]) == {"UNKNOWN"}


def test_asof_join_never_uses_a_future_or_not_yet_available_row() -> None:
    origins = pd.DataFrame({"decision_time": [pd.Timestamp("2026-01-02 10:00", tz="UTC")]})
    source = pd.DataFrame({
        "observed_at": [pd.Timestamp("2026-01-02 09:00", tz="UTC")],
        "value": [99.0],
    })
    result = assumed_availability_asof_join(
        origins, source, left_time="decision_time", source_time="observed_at",
        assumption=AvailabilityLagAssumption("cot_release_lag", pd.Timedelta(hours=2), "Assumed release lag."),
    )
    assert pd.isna(result.loc[0, "value"])


def test_asof_join_groups_series_without_cross_series_value_leakage() -> None:
    origins = pd.DataFrame({
        "series": ["A", "B"],
        "decision_time": [pd.Timestamp("2026-01-03", tz="UTC")] * 2,
    })
    source = pd.DataFrame({
        "series": ["A", "B"],
        "observed_at": [pd.Timestamp("2026-01-01", tz="UTC")] * 2,
        "value": [1.0, 9.0],
    })
    result = assumed_availability_asof_join(
        origins, source, left_time="decision_time", source_time="observed_at",
        by="series",
        assumption=AvailabilityLagAssumption("lagged_macro", pd.Timedelta(days=1), "Assumption."),
    )
    assert result["value"].tolist() == [1.0, 9.0]


def test_forward_return_target_is_horizon_aligned_and_group_local() -> None:
    times = _times(4)
    frame = pd.DataFrame({
        "symbol": ["X", "X", "X", "X", "Y", "Y", "Y", "Y"],
        "observation_time": list(times) * 2,
        "prediction_cutoff": list(times + pd.Timedelta(minutes=1)) * 2,
        "label_available_at": list(times + pd.Timedelta(minutes=2)) * 2,
        "close": [100.0, 110.0, 121.0, 133.1, 200.0, 180.0, 162.0, 145.8],
        "feature": [1, 2, 3, 4, 5, 6, 7, 8],
    })
    result = build_forward_log_return_target(
        frame, close_column="close", observation_time_column="observation_time",
        prediction_cutoff_column="prediction_cutoff", label_available_at_column="label_available_at",
        horizon_rows=2, group_columns=("symbol",),
    )
    assert np.isclose(result.loc[0, "target"], np.log(121.0 / 100.0))
    assert np.isclose(result.loc[4, "target"], np.log(162.0 / 200.0))
    assert result.loc[0, "origin_close"] == 100.0
    assert result.loc[0, "target_interval_start"] == times[1]
    assert result.loc[0, "target_realization_time"] == times[2]
    assert result.loc[0, "label_available_at"] == times[2] + pd.Timedelta(minutes=2)
    assert result["target"].iloc[[2, 3, 6, 7]].isna().all()
    assert (result.loc[result.target.notna(), "target_interval_start"] > result.loc[result.target.notna(), "prediction_cutoff"]).all()


def test_target_alignment_rejects_late_cutoff_and_invalid_closes() -> None:
    frame = pd.DataFrame({
        "observation_time": _times(3),
        "prediction_cutoff": _times(3) + pd.Timedelta(days=2),
        "label_available_at": _times(3) + pd.Timedelta(days=3),
        "close": [100.0, 101.0, 102.0],
    })
    with pytest.raises(ValueError, match="target interval must begin strictly after"):
        build_forward_log_return_target(
            frame, close_column="close", observation_time_column="observation_time",
            prediction_cutoff_column="prediction_cutoff", label_available_at_column="label_available_at",
            horizon_rows=1,
        )
    frame["prediction_cutoff"] = _times(3) + pd.Timedelta(minutes=1)
    frame.loc[1, "close"] = 0.0
    with pytest.raises(ValueError, match="finite positive"):
        build_forward_log_return_target(
            frame, close_column="close", observation_time_column="observation_time",
            prediction_cutoff_column="prediction_cutoff", label_available_at_column="label_available_at",
            horizon_rows=1,
        )


def test_walk_forward_purges_overlapping_horizon_labels_chronologically() -> None:
    decisions = _times(40)
    realizations = decisions + pd.Timedelta(days=5)
    folds = walk_forward_splits(decisions, realizations, n_splits=3, min_train_size=8, embargo_observations=5)
    assert len(folds) == 3
    for fold in folds:
        assert max(fold.train_indices) < min(fold.validation_indices)
        assert fold.purged_indices or fold.embargoed_indices
        assert not set(fold.train_indices) & set(fold.validation_indices)


def test_cot_release_assumption_waits_six_calendar_days() -> None:
    tuesday_report = pd.Timestamp("2026-02-03 16:00", tz="UTC")
    origins = pd.DataFrame({"decision_time": [
        tuesday_report + pd.Timedelta(days=4),
        tuesday_report + pd.Timedelta(days=6),
    ]})
    source = pd.DataFrame({"report_date": [tuesday_report], "net_share": [0.25]})
    result = assumed_availability_asof_join(
        origins, source, left_time="decision_time", source_time="report_date",
        assumption=AvailabilityLagAssumption(
            "cot_tuesday_to_next_market_day", pd.Timedelta(days=6),
            "Assume Tuesday report is available by the following Monday; not verified for this row.",
        ),
    )
    assert pd.isna(result.loc[0, "net_share"])
    assert result.loc[1, "net_share"] == 0.25
    assert result.loc[1, "historical_pit_evidence"] == "UNKNOWN"


def test_assumed_join_rejects_naive_clock_and_empty_source_still_validates_clock() -> None:
    assumption = AvailabilityLagAssumption("daily_lag", pd.Timedelta(days=1), "Explicit assumption.")
    with pytest.raises(ValueError, match="timezone-aware"):
        assumed_availability_asof_join(
            pd.DataFrame({"decision_time": ["2026-01-02"]}),
            pd.DataFrame({"observed_at": [pd.Timestamp("2026-01-01", tz="UTC")], "x": [1]}),
            left_time="decision_time", source_time="observed_at", assumption=assumption,
        )
    with pytest.raises(ValueError, match="timezone-aware"):
        assumed_availability_asof_join(
            pd.DataFrame({"decision_time": ["2026-01-02"]}),
            pd.DataFrame(columns=["observed_at", "x"]),
            left_time="decision_time", source_time="observed_at", assumption=assumption,
        )


def test_target_builder_emits_canonical_timing_columns_for_custom_input_names() -> None:
    times = _times(3)
    frame = pd.DataFrame({
        "bar_time": times,
        "decision_cutoff": times + pd.Timedelta(minutes=1),
        "label_clock": times + pd.Timedelta(minutes=2),
        "close": [10.0, 11.0, 12.0],
    })
    result = build_forward_log_return_target(
        frame, close_column="close", observation_time_column="bar_time",
        prediction_cutoff_column="decision_cutoff", label_available_at_column="label_clock",
        horizon_rows=1,
    )
    assert result.loc[0, "prediction_cutoff"] == times[0] + pd.Timedelta(minutes=1)
    assert result.loc[0, "target_interval_start"] == times[1]
    assert result.loc[0, "target_realization_time"] == times[1]
    assert result.loc[0, "label_available_at"] == times[1] + pd.Timedelta(minutes=2)
