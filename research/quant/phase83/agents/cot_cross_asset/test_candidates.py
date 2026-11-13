"""Synthetic software tests for Phase 83 COT/cross-asset feature formulas."""
import numpy as np
import pandas as pd
import pytest

from research.quant.phase83.agents.cot_cross_asset.candidates import (
    build_cot_candidates,
    build_gold_silver_correlation,
)


def cot_frame(n=60):
    return pd.DataFrame({
        "commodity": "GOLD",
        "market_name": "GOLD - TEST",
        "report_date": pd.date_range("2020-01-07", periods=n, freq="7D"),
        "open_interest": np.arange(n, dtype=float) + 1000,
        "comm_long": np.arange(n, dtype=float) * 2 + 300,
        "comm_short": np.arange(n, dtype=float) + 200,
        "net_speculative_position": np.sin(np.arange(n) / 4) * 100,
        "source": "synthetic",
    })


def test_commercial_net_share_change_uses_four_prior_reports():
    frame = cot_frame(8)
    out = build_cot_candidates(frame)
    share = (frame.comm_long - frame.comm_short) / frame.open_interest
    assert out.cot_commercial_net_share_change_4reports.iloc[:4].isna().all()
    np.testing.assert_allclose(out.cot_commercial_net_share_change_4reports.iloc[4:], share.iloc[4:].to_numpy() - share.iloc[:-4].to_numpy())


def test_robust_extreme_uses_only_previous_52_reports():
    frame = cot_frame(58)
    out = build_cot_candidates(frame)
    assert out.cot_speculative_share_robust_z_prior52.iloc[:52].isna().all()
    assert np.isfinite(out.cot_speculative_share_robust_z_prior52.iloc[52:]).all()
    share = frame.net_speculative_position / frame.open_interest
    baseline = share.iloc[:52]
    expected = (share.iloc[52] - baseline.median()) / (1.4826 * np.median(np.abs(baseline - baseline.median())))
    np.testing.assert_allclose(out.cot_speculative_share_robust_z_prior52.iloc[52], expected)
    changed = frame.copy()
    changed.loc[52, "net_speculative_position"] = 10000
    changed_out = build_cot_candidates(changed)
    # The current report may change its own score, but cannot alter prior scores.
    np.testing.assert_allclose(
        out.cot_speculative_share_robust_z_prior52.iloc[:52],
        changed_out.cot_speculative_share_robust_z_prior52.iloc[:52], equal_nan=True,
    )
    assert out.cot_speculative_share_robust_z_prior52.iloc[52] != changed_out.cot_speculative_share_robust_z_prior52.iloc[52]


def test_cot_duplicate_rows_fail_closed():
    frame = cot_frame(4)
    frame.loc[3, "report_date"] = frame.loc[2, "report_date"]
    with pytest.raises(ValueError, match="duplicate COT"):
        build_cot_candidates(frame)


def test_gold_silver_correlation_uses_exact_shared_dates_and_prior_history():
    n = 65
    dates = pd.date_range("2021-01-01", periods=n)
    gold_r = np.sin(np.arange(n) / 3) / 100
    silver_r = gold_r * 0.7 + np.cos(np.arange(n) / 5) / 500
    gold = 1800 * np.exp(np.cumsum(gold_r))
    silver = 24 * np.exp(np.cumsum(silver_r))
    rows = []
    for i, date in enumerate(dates):
        rows.append({"symbol":"XAUUSD","trade_date":date,"close":gold[i],"price_status":"observed"})
        if i != 10:
            rows.append({"symbol":"XAGUSD","trade_date":date,"close":silver[i],"price_status":"observed"})
    out = build_gold_silver_correlation(pd.DataFrame(rows), window=10)
    assert pd.Timestamp(dates[10]) not in set(out.trade_date)
    assert out.xau_xag_return_correlation_60.notna().sum() == len(out) - 10
    shared_prices = pd.DataFrame({"gold": gold, "silver": silver}, index=dates).drop(index=dates[10])
    paired_returns = np.log(shared_prices).diff().dropna()
    expected_last = paired_returns.tail(10).corr().loc["gold", "silver"]
    np.testing.assert_allclose(out.xau_xag_return_correlation_60.iloc[-1], expected_last)
    assert out.trade_date.is_monotonic_increasing


def test_gold_silver_rejects_duplicate_or_nonpositive_observed_rows():
    frame = pd.DataFrame([
        {"symbol":"XAUUSD","trade_date":"2022-01-01","close":1800,"price_status":"observed"},
        {"symbol":"XAUUSD","trade_date":"2022-01-01","close":1801,"price_status":"observed"},
        {"symbol":"XAGUSD","trade_date":"2022-01-01","close":20,"price_status":"observed"},
    ])
    with pytest.raises(ValueError, match="duplicate symbol"):
        build_gold_silver_correlation(frame)
    frame = frame.drop(index=1)
    frame.loc[0,"close"] = -1
    with pytest.raises(ValueError, match="positive"):
        build_gold_silver_correlation(frame)
