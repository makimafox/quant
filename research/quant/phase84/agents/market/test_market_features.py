import numpy as np
import pandas as pd
import pytest

from market_features import FEATURES, build_market_features, feature_definitions


def bars(n=100, symbols=("XAUUSD",)):
    rows = []
    for j, symbol in enumerate(symbols):
        for i, date in enumerate(pd.date_range("2020-01-01", periods=n, freq="D")):
            close = 100 * np.exp((0.01 + 0.002 * j) * i)
            rows.append({"symbol": symbol, "trade_date": date, "open": close,
                         "high": close * np.exp(0.01), "low": close * np.exp(-0.01),
                         "close": close, "price_status": "observed", "ohlc_valid": True})
    return pd.DataFrame(rows)


def test_formula_values_and_required_history():
    x = build_market_features(bars(100))
    # Returns need two closes. Five-row return windows end at row 5.
    assert np.isnan(x.loc[0, "log_return_1"])
    assert x.loc[1, "log_return_1"] == pytest.approx(0.01)
    assert x.loc[6, "log_return_lag_5"] == pytest.approx(0.01)
    assert x.loc[5, "momentum_5"] == pytest.approx(0.05)
    assert x.loc[5, "realized_volatility_5"] == pytest.approx(np.sqrt(5) * 0.01)
    assert x.loc[5, "price_path_efficiency_5"] == pytest.approx(1.0)
    assert x.loc[5, "price_directional_balance_5"] == pytest.approx(1.0)
    assert x.loc[4, "momentum_5"] != x.loc[4, "momentum_5"]
    assert x.loc[60, "volatility_regime_log_20_60"] == pytest.approx(np.log(np.sqrt(20 / 60)))
    assert x.loc[20, "momentum_20"] == pytest.approx(0.20)
    assert x.loc[21, "log_return_lag_20"] == pytest.approx(0.01)
    assert x.loc[20, "price_path_efficiency_20"] == pytest.approx(1.0)
    assert x.loc[20, "price_directional_balance_20"] == pytest.approx(1.0)
    assert x.loc[24, "range_expansion_log_5v20"] == pytest.approx(0.0)
    assert x.loc[79, "range_expansion_log_20v60"] == pytest.approx(0.0)
    assert x.columns.tolist() == ["symbol", "trade_date", *FEATURES]


def test_missing_observation_invalidates_touching_returns_and_windows():
    d = bars(100)
    d.loc[40, "price_status"] = "missing"
    x = build_market_features(d)
    assert np.isnan(x.loc[40, "log_return_1"])
    assert np.isnan(x.loc[41, "log_return_1"])
    assert np.isnan(x.loc[45, "momentum_5"])
    assert np.isfinite(x.loc[46, "momentum_5"])


def test_symbols_are_transformed_independently():
    d = bars(70, ("XAGUSD", "XAUUSD"))
    x = build_market_features(d)
    assert x.loc[5, "momentum_5"] == pytest.approx(0.05)
    assert x.loc[75, "momentum_5"] == pytest.approx(0.06)


def test_duplicate_symbol_date_is_rejected():
    d = bars(3)
    d.loc[2, "trade_date"] = d.loc[1, "trade_date"]
    with pytest.raises(ValueError, match="unique"):
        build_market_features(d)


def test_registry_covers_every_output_feature_and_marks_descriptive():
    definitions = feature_definitions()
    assert {d["feature_id"] for d in definitions} == set(FEATURES)
    assert all(d["predictive_eligible"] is False for d in definitions)
    assert all(d["availability_status"] == "HISTORICAL_DESCRIPTIVE_ONLY" for d in definitions)
    assert all(d["hypothesis_id"].startswith("P84-MKT-") for d in definitions)
    assert all(d["required_history"] > 0 for d in definitions)
