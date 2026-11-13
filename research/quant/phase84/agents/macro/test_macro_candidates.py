"""Software-only formula and temporal guard tests for macro descriptive features."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "src"))
from build_macro_candidates import build_feature_matrix  # noqa: E402


def source(series: str, dates: list[str], values: list[float | None]) -> pd.DataFrame:
    return pd.DataFrame({
        "obs_date": dates,
        "series_id": series,
        "value": values,
        "value_status": ["source_missing" if pd.isna(v) else "observed" for v in values],
        "source": "fred",
        "ingested_at": "2026-11-13T00:00:00Z",
        "source_obs_date": dates,
    })


def test_native_change_acceleration_and_descriptive_status():
    frame = source("DFF", ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"], [1.0, 1.5, 2.5, 2.0])
    out = build_feature_matrix(frame)
    assert out.macro_native_change.iloc[0] != out.macro_native_change.iloc[0]
    assert out.macro_native_change.iloc[1] == pytest.approx(0.5)
    assert out.macro_native_change.iloc[2] == pytest.approx(1.0)
    assert out.macro_change_acceleration.iloc[2] == pytest.approx(0.5)
    assert set(out.availability_status) == {"HISTORICAL_DESCRIPTIVE_ONLY"}
    assert set(out.source_snapshot_id) == {"787:787:"}


def test_cpi_gap_invalidates_change_and_following_acceleration():
    dates = ["2020-01-01", "2020-02-01", "2020-04-01", "2020-05-01"]
    out = build_feature_matrix(source("CPIAUCSL", dates, [100.0, 101.0, 103.0, 104.0]))
    assert out.macro_native_change.iloc[1] == pytest.approx(0.01)
    assert np.isnan(out.macro_native_change.iloc[2])
    assert np.isnan(out.macro_change_acceleration.iloc[2])
    assert out.macro_native_change.iloc[3] == pytest.approx(104.0 / 103.0 - 1.0)  # May follows April; April itself did not bridge March


def test_full_window_candidate_formulas_and_prior_only_scale():
    dates = pd.date_range("2020-01-01", periods=62, freq="D").strftime("%Y-%m-%d").tolist()
    # Changes alternate 1 and 2, so the trailing absolute median is positive and
    # the prior-only population standard deviation is nonzero.
    values = [0.0]
    for i in range(61):
        values.append(values[-1] + (1.0 if i % 2 == 0 else 2.0))
    out = build_feature_matrix(source("DFF", dates, values))
    assert np.isnan(out.macro_change_shock_scale.iloc[59])
    assert np.isfinite(out.macro_change_shock_scale.iloc[60])
    assert np.isfinite(out.macro_change_magnitude_imbalance.iloc[60])
    assert np.isnan(out.macro_acceleration_prior_scale.iloc[60])
    assert np.isfinite(out.macro_acceleration_prior_scale.iloc[61])
    assert out.macro_change_magnitude_imbalance.iloc[60] == pytest.approx(1.0)


def test_mismatched_source_observation_date_rejected():
    frame = source("DFII10", ["2020-01-01", "2020-01-02"], [1.0, 1.1])
    frame.loc[1, "source_obs_date"] = "2020-01-01"
    with pytest.raises(ValueError, match="not an availability timestamp"):
        build_feature_matrix(frame)


def test_bad_value_status_rejected():
    frame = source("DFII10", ["2020-01-01", "2020-01-02"], [1.0, None])
    frame.loc[1, "value_status"] = "observed"
    with pytest.raises(ValueError, match="does not match value missingness"):
        build_feature_matrix(frame)
