"""Synthetic correctness tests for Phase83 native macro transforms."""
import numpy as np
import pandas as pd
import pytest

from research.quant.phase83.agents.macro.feature_candidates import build_macro_candidates


def frame(series, dates, values):
    return pd.DataFrame({"series_id": series, "obs_date": dates, "value": values,
                         "value_status": ["source_missing" if pd.isna(x) else "observed" for x in values],
                         "source": ["synthetic"] * len(values), "ingested_at": ["fixture"] * len(values)})


def test_cpi_yoy_uses_twelve_month_lag_and_requires_contiguous_months():
    dates = pd.date_range("2020-01-01", periods=14, freq="MS")
    values = np.arange(100.0, 114.0)
    out = build_macro_candidates(frame(["CPIAUCSL"] * len(dates), dates, values))
    assert out.loc[12, "macro_cpi_yoy_12"] == pytest.approx(12 / 100)
    assert out.loc[11, "macro_cpi_yoy_12"] != out.loc[11, "macro_cpi_yoy_12"]


def test_cpi_yoy_does_not_bridge_a_missing_month():
    dates = pd.date_range("2020-01-01", periods=20, freq="MS")
    values = np.arange(100.0, 120.0)
    values[5] = np.nan
    out = build_macro_candidates(frame(["CPIAUCSL"] * len(dates), dates, values))
    assert out.loc[12, "macro_cpi_yoy_12"] != out.loc[12, "macro_cpi_yoy_12"]
    assert np.isfinite(out.loc[18, "macro_cpi_yoy_12"])


def test_rate_zscore_uses_previous_rows_only():
    dates = pd.date_range("2020-01-01", periods=65, freq="D")
    values = np.arange(65.0)
    out = build_macro_candidates(frame(["DFF"] * 65, dates, values))
    expected_mean = np.mean(values[0:60])
    expected_sd = np.std(values[0:60], ddof=0)
    assert out.loc[60, "macro_level_zscore_prior_60"] == pytest.approx((60 - expected_mean) / expected_sd)
    assert out.loc[59, "macro_level_zscore_prior_60"] != out.loc[59, "macro_level_zscore_prior_60"]


def test_rate_spread_requires_exact_date_pair_without_carry():
    data = pd.concat([
        frame(["DFF"] * 2, ["2020-01-01", "2020-01-03"], [1.0, 2.0]),
        frame(["DFII10"] * 2, ["2020-01-01", "2020-01-02"], [3.0, 4.0]),
    ], ignore_index=True)
    out = build_macro_candidates(data)
    dff_jan3 = out[(out.series_id == "DFF") & (out.obs_date == "2020-01-03")].iloc[0]
    common_jan1 = out[(out.series_id == "DFF") & (out.obs_date == "2020-01-01")].iloc[0]
    assert pd.isna(dff_jan3.macro_real_yield_minus_fed_funds)
    assert common_jan1.macro_real_yield_minus_fed_funds == pytest.approx(2.0)


def test_invalid_date_or_duplicate_series_date_rejected():
    with pytest.raises(ValueError, match="valid"):
        build_macro_candidates(frame(["DFF"], ["bad"], [1.0]))
    with pytest.raises(ValueError, match="duplicate"):
        build_macro_candidates(frame(["DFF", "DFF"], ["2020-01-01", "2020-01-01"], [1.0, 2.0]))
