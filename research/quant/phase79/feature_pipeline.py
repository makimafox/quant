"""Synthetic-only Phase 79 feature/target construction helpers.

These functions intentionally accept only explicitly classified synthetic
fixtures. They exercise Phase 72 temporal and preprocessing contracts without
opening or transforming warehouse observations.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from quant.eda.features.benchmark.splits import (
    TemporalColumns,
    validate_feature_timing,
    validate_target_timing,
    walk_forward_splits,
)


SYNTHETIC_DATASET_ID = "phase79_synthetic_xauusd_fixture"
FROZEN_FEATURES = ("return_lag_1", "return_lag_2", "volatility_lag_1")


def make_synthetic_prices(n: int = 320, *, seed: int = 7901) -> pd.DataFrame:
    """Create deterministic positive synthetic closes and explicit UTC clocks."""
    if type(n) is not int or n < 40:
        raise ValueError("n must be an integer >= 40")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    rng = np.random.default_rng(seed)
    # A mild, deterministic volatility regime keeps the fixture nontrivial.
    innovations = rng.normal(0.0002, 0.008, n)
    innovations[n // 2:] = rng.normal(0.0001, 0.015, n - n // 2)
    times = pd.date_range("2020-01-01", periods=n, freq="D", tz="UTC")
    close = 1800.0 * np.exp(np.cumsum(innovations))
    return pd.DataFrame({
        "dataset_id": SYNTHETIC_DATASET_ID,
        "source_classification": "SOFTWARE_TEST_ONLY",
        "instrument_id": "SYNTHETIC_XAUUSD",
        "source_snapshot_id": f"synthetic-{seed}-{n}",
        "observation_timestamp": times,
        "available_at": times + pd.Timedelta(minutes=1),
        "prediction_cutoff": times + pd.Timedelta(minutes=2),
        "close": close,
        "return": np.r_[np.nan, np.diff(np.log(close))],
    })


def build_synthetic_design(prices: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Build forward realized-volatility labels and lagged frozen features.

    At origin t, label is sqrt(sum(r[t+1:t+h+1]**2)); the right boundary is
    exclusive in Python slicing. Incomplete tail windows are omitted.
    """
    if prices.get("source_classification", pd.Series(dtype=object)).nunique() != 1 or not (
        prices["source_classification"] == "SOFTWARE_TEST_ONLY"
    ).all():
        raise ValueError("Phase79 fixture builder accepts synthetic software-test rows only")
    if prices["dataset_id"].nunique() != 1 or prices["dataset_id"].iloc[0] != SYNTHETIC_DATASET_ID:
        raise ValueError("unexpected dataset_id for synthetic fixture")
    if type(horizon) is not int or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    prices = validate_feature_timing(prices)
    if prices["observation_timestamp"].duplicated().any() or not prices["observation_timestamp"].is_monotonic_increasing:
        raise ValueError("synthetic observations must be uniquely ordered")
    closes = prices["close"].to_numpy(dtype=float)
    if not np.isfinite(closes).all() or np.any(closes <= 0):
        raise ValueError("closes must be finite and positive")
    returns = np.r_[np.nan, np.diff(np.log(closes))]
    rows = []
    n = len(prices)
    for t in range(max(2, horizon), n - horizon):
        future = returns[t + 1:t + horizon + 1]
        # Independent alignment is easy to inspect: exactly h subsequent
        # close-to-close returns, ending at row t+h.
        if len(future) != horizon or not np.isfinite(future).all():
            continue
        volatility_lag = float(np.sqrt(np.mean(returns[max(1, t - 5):t] ** 2)))
        rows.append({
            "origin_position": t,
            "observation_timestamp": prices.iloc[t]["observation_timestamp"],
            "available_at": prices.iloc[t]["available_at"],
            "prediction_cutoff": prices.iloc[t]["prediction_cutoff"],
            "return_lag_1": returns[t],
            "return_lag_2": returns[t - 1],
            "volatility_lag_1": volatility_lag,
            "lagged_target": float(np.sqrt(np.mean(returns[t - horizon + 1:t + 1] ** 2))),
            "target_interval_start": prices.iloc[t + 1]["observation_timestamp"],
            "target_realization_time": prices.iloc[t + horizon]["observation_timestamp"],
            "label_available_at": prices.iloc[t + horizon]["available_at"],
            "target": float(np.sqrt(np.sum(future ** 2))),
        })
    frame = pd.DataFrame(rows)
    frame.attrs.update({"dataset_id": SYNTHETIC_DATASET_ID,
                        "source_classification": "SOFTWARE_TEST_ONLY",
                        "horizon": horizon,
                        "feature_ids": list(FROZEN_FEATURES)})
    return validate_target_timing(frame, TemporalColumns())


def select_frozen_features(frame: pd.DataFrame, feature_ids: Sequence[str] = FROZEN_FEATURES) -> pd.DataFrame:
    """Select only spec-frozen feature columns, in frozen order."""
    requested = tuple(feature_ids)
    if not requested or len(set(requested)) != len(requested):
        raise ValueError("feature_ids must be nonempty and unique")
    if set(requested) - set(FROZEN_FEATURES):
        raise ValueError("feature selection includes columns outside frozen specification")
    missing = set(requested) - set(frame.columns)
    if missing:
        raise ValueError(f"missing frozen feature columns: {sorted(missing)}")
    return frame.loc[:, list(requested)].copy()


def synthetic_walk_forward(frame: pd.DataFrame, *, horizon: int, n_splits: int = 3,
                           min_train_size: int = 60, embargo: int | None = None):
    """Use repository expanding walk-forward splits on synthetic label clocks."""
    if frame.attrs.get("source_classification") != "SOFTWARE_TEST_ONLY":
        raise ValueError("walk-forward fixture must be classified SOFTWARE_TEST_ONLY")
    return walk_forward_splits(
        frame["prediction_cutoff"], frame["target_realization_time"],
        n_splits=n_splits, min_train_size=min_train_size,
        embargo_observations=horizon if embargo is None else embargo,
    )
