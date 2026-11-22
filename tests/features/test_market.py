import unittest

import numpy as np
import pandas as pd

from quant.features.market import build_market_features


def _prices(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n)
    rows = []
    for symbol, start in (("XAUUSD", 1500.0), ("DX-Y.NYB", 100.0), ("^VIX", 20.0)):
        close = start * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
        rows.append(pd.DataFrame({"trade_date": dates, "symbol": symbol, "close": close}))
    return pd.concat(rows, ignore_index=True)


class MarketFeatureTest(unittest.TestCase):
    def test_values_match_formulas(self) -> None:
        prices = _prices()
        out = build_market_features(prices).set_index("trade_date")
        close = prices.pivot(index="trade_date", columns="symbol", values="close")
        last = close.iloc[-1]
        dxy_ret = np.log(last["DX-Y.NYB"] / close["DX-Y.NYB"].iloc[-2])
        gold_ret = np.log(last["XAUUSD"] / close["XAUUSD"].iloc[-2])
        vix = close["^VIX"]
        row = out.iloc[-1]
        self.assertAlmostEqual(row["dxy_return_1d"], dxy_ret)
        self.assertAlmostEqual(row["gold_dxy_return_spread"], gold_ret - dxy_ret)
        self.assertAlmostEqual(row["vix_ratio_20d"], vix.iloc[-1] / vix.iloc[-20:].mean())
        z = (vix.iloc[-1] - vix.iloc[-252:].mean()) / vix.iloc[-252:].std()
        self.assertAlmostEqual(row["vix_zscore_252d"], z)
        self.assertTrue(out["vix_zscore_252d"].iloc[:251].isna().all())

    def test_no_future_leakage(self) -> None:
        prices = _prices()
        cut = pd.Timestamp(sorted(prices["trade_date"].unique())[280])
        changed = prices.copy()
        future = changed["trade_date"] > cut
        changed.loc[future, "close"] *= 1.5
        base = build_market_features(prices)
        alt = build_market_features(changed)
        keep = pd.to_datetime(base["trade_date"]) <= cut
        pd.testing.assert_frame_equal(base[keep], alt[keep])

    def test_missing_context_date_uses_bounded_prior_observation(self) -> None:
        prices = _prices()
        missing_day = prices["trade_date"].iloc[100]
        prices = prices[~((prices["symbol"] == "DX-Y.NYB") & (prices["trade_date"] == missing_day))]
        out = build_market_features(prices).set_index("trade_date")
        previous_date = out.index[out.index < missing_day.date()][-1]
        self.assertAlmostEqual(
            out.loc[missing_day.date(), "dxy_return_1d"],
            out.loc[previous_date, "dxy_return_1d"],
        )


if __name__ == "__main__":
    unittest.main()
