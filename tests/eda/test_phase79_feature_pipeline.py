"""Synthetic-only tests for the Phase 79 feature-to-target pipeline."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.eda.features.benchmark.preprocessing import TrainOnlyPreprocessor
from quant.eda.features.benchmark.splits import assert_no_train_evaluation_label_overlap
from research.quant.phase79.feature_pipeline import (
    FROZEN_FEATURES,
    SYNTHETIC_DATASET_ID,
    build_synthetic_design,
    make_synthetic_prices,
    select_frozen_features,
    synthetic_walk_forward,
)


@pytest.mark.parametrize("horizon", [1, 5, 20])
def test_realized_volatility_target_alignment_matches_independent_oracle(horizon: int) -> None:
    prices = make_synthetic_prices(260)
    design = build_synthetic_design(prices, horizon)
    closes = prices.close.to_numpy()
    # Independent oracle uses explicit log ratios and loop summation, without
    # calling the implementation's return or target code.
    for row in design.iloc[[0, 37, -1]].itertuples():
        t = int(row.origin_position)
        oracle = sum((np.log(closes[j] / closes[j - 1])) ** 2 for j in range(t + 1, t + horizon + 1)) ** 0.5
        assert row.target == pytest.approx(oracle, rel=1e-12, abs=1e-15)
        assert row.target_interval_start == prices.observation_timestamp.iloc[t + 1]
        assert row.target_realization_time == prices.observation_timestamp.iloc[t + horizon]
        assert row.prediction_cutoff < row.target_interval_start
    assert design.origin_position.iloc[-1] == len(prices) - horizon - 1
    assert design.attrs["dataset_id"] == SYNTHETIC_DATASET_ID
    assert design.attrs["source_classification"] == "SOFTWARE_TEST_ONLY"


def test_feature_timing_and_lagged_feature_cutoffs_reject_future_information() -> None:
    prices = make_synthetic_prices(80)
    design = build_synthetic_design(prices, 5)
    assert tuple(select_frozen_features(design).columns) == FROZEN_FEATURES
    bad = prices.copy()
    bad.loc[12, "available_at"] = bad.loc[12, "prediction_cutoff"] + pd.Timedelta(seconds=1)
    with pytest.raises(ValueError, match="feature availability exceeds prediction cutoff"):
        build_synthetic_design(bad, 5)
    with pytest.raises(ValueError, match="outside frozen specification"):
        select_frozen_features(design, (*FROZEN_FEATURES, "future_target"))


def test_train_only_preprocessing_ignores_extreme_evaluation_values() -> None:
    train = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [2.0, 4.0, 6.0]})
    evaluation = pd.DataFrame({"a": [10000.0], "b": [-5000.0]})
    altered_evaluation = evaluation * 100
    first = TrainOnlyPreprocessor()
    first.fit_transform(train)
    config = first.get_config()
    second = TrainOnlyPreprocessor()
    second.fit_transform(train)
    second.transform(altered_evaluation)
    assert first.get_config() == second.get_config()
    assert config["training_imputation_values"] == [2.0, 4.0]
    assert config["training_means"] == [2.0, 4.0]


def test_rolling_origin_is_chronological_purged_and_embargoed() -> None:
    horizon = 5
    design = build_synthetic_design(make_synthetic_prices(260), horizon)
    folds = synthetic_walk_forward(design, horizon=horizon, min_train_size=60)
    for fold in folds:
        train, valid = list(fold.train_indices), list(fold.validation_indices)
        assert max(train) < min(valid)
        assert len(fold.embargoed_indices) >= horizon
        assert_no_train_evaluation_label_overlap(
            train, valid, design.target_interval_start, design.target_realization_time
        )
        # Independent interval check: no training closed interval intersects
        # any validation closed interval.
        starts = pd.DatetimeIndex(design.target_interval_start)
        ends = pd.DatetimeIndex(design.target_realization_time)
        assert all(not (starts[i] <= ends[j] and starts[j] <= ends[i])
                   for i in train for j in valid)
