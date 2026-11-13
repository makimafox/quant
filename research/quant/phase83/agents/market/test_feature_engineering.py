"""Synthetic software tests for Phase 83 market features; never market evidence."""
import numpy as np
import pandas as pd
import pytest

from research.quant.phase83.agents.market.feature_engineering import (
    FEATURES,
    build_market_candidates,
)


def bars_from_returns(returns, symbol="XAUUSD"):
    close = 100.0 * np.exp(np.r_[0.0, np.cumsum(np.asarray(returns, dtype=float))])
    return pd.DataFrame({
        "symbol": symbol,
        "trade_date": pd.date_range("2020-01-01", periods=len(close), freq="D"),
        "close": close,
        "price_status": "observed",
    })


def test_semivariance_ratio_and_top_two_share_match_direct_oracle():
    returns = np.array([-.10, .05, -.02, .03] * 5 + [.08])
    bars = bars_from_returns(returns)
    out = build_market_candidates(bars)
    sample = returns[-20:]
    down = np.square(np.minimum(sample, 0)).sum()
    up = np.square(np.maximum(sample, 0)).sum()
    expected_ratio = np.log(down / up)
    expected_top = np.sort(np.abs(sample))[-2:].sum() / np.abs(sample).sum()
    assert out[FEATURES[0]].iloc[-1] == pytest.approx(expected_ratio)
    assert out[FEATURES[2]].iloc[-1] == pytest.approx(expected_top)


def test_sign_transition_persistence_matches_direct_oracle():
    returns = np.array([.01, .02, -.01, -.03] * 5 + [.04, .01])
    out = build_market_candidates(bars_from_returns(returns))
    signs = np.sign(returns[-21:])
    expected = np.mean(signs[1:] == signs[:-1])
    assert out[FEATURES[1]].iloc[-1] == pytest.approx(expected)


def test_required_history_and_zero_denominators_remain_missing():
    bars = bars_from_returns(np.linspace(-.02, .02, 19))
    out = build_market_candidates(bars)
    assert out.iloc[:-1].isna().all().all()
    assert out[FEATURES[1]].isna().all()
    flat = bars_from_returns(np.zeros(25))
    flat_out = build_market_candidates(flat)
    assert flat_out.isna().all().all()


def test_each_symbol_is_transformed_independently_and_index_is_preserved():
    a = bars_from_returns(np.linspace(-.02, .02, 25), "XAUUSD")
    b = bars_from_returns(np.linspace(.03, -.01, 25), "XAGUSD")
    combined = pd.concat([a, b], ignore_index=True)
    combined.index = np.arange(100, 152)
    out = build_market_candidates(combined)
    assert out.index.tolist() == combined.index.tolist()
    assert out.iloc[:20].isna().all().all()
    assert out.iloc[20:26].notna().any(axis=1).all()
    assert out.iloc[26:46].isna().all().all()
    assert out.iloc[46:52].notna().any(axis=1).all()


def test_future_mutation_does_not_change_earlier_feature_rows():
    bars = bars_from_returns(np.sin(np.arange(40)) * .01)
    original = build_market_candidates(bars)
    changed = bars.copy()
    changed.loc[39, "close"] *= 1.5
    recomputed = build_market_candidates(changed)
    pd.testing.assert_frame_equal(original.iloc[:39], recomputed.iloc[:39])


def test_invalid_source_rows_poison_dependent_windows():
    bars = bars_from_returns(np.linspace(-.01, .02, 35))
    bars.loc[25, "price_status"] = "invalid_close"
    out = build_market_candidates(bars)
    assert out.iloc[25:46].isna().all().all() if len(out) > 46 else out.iloc[25:].isna().all().all()


def test_out_of_order_and_duplicate_dates_fail_closed():
    bars = bars_from_returns(np.linspace(-.01, .02, 25))
    out_of_order = bars.iloc[[0, 2, 1, *range(3, len(bars))]].copy()
    with pytest.raises(ValueError, match="strictly increasing"):
        build_market_candidates(out_of_order)
    duplicate = bars.copy()
    duplicate.loc[2, "trade_date"] = duplicate.loc[1, "trade_date"]
    with pytest.raises(ValueError, match="strictly increasing"):
        build_market_candidates(duplicate)


def test_unknown_status_is_rejected_instead_of_silently_missing():
    bars = bars_from_returns(np.linspace(-.01, .02, 25))
    bars.loc[4, "price_status"] = "unexpected_status"
    with pytest.raises(ValueError, match="unsupported value"):
        build_market_candidates(bars)
