import unittest

import numpy as np
import pandas as pd

from quant.features.gold import build_gold_features
from quant.features.market import build_market_features
from quant.features.silver import build_silver_features


def _market_prices(rows: int = 320) -> pd.DataFrame:
    rng = np.random.default_rng(19)
    dates = pd.bdate_range("2022-01-03", periods=rows)
    result = []
    for symbol, start in (
        ("XAUUSD", 1800.0),
        ("XAGUSD", 22.0),
        ("^GSPC", 4000.0),
        ("^VIX", 20.0),
        ("DX-Y.NYB", 100.0),
    ):
        close = start * np.exp(np.cumsum(rng.normal(0, 0.008, rows)))
        open_price = np.r_[close[0], close[:-1]]
        result.append(pd.DataFrame({
            "trade_date": dates,
            "symbol": symbol,
            "open": open_price,
            "high": np.maximum(open_price, close) * 1.002,
            "low": np.minimum(open_price, close) * 0.998,
            "close": close,
            "price_status": "observed",
            "ohlc_valid": True,
        }))
    return pd.concat(result, ignore_index=True)


class SourceFeatureCausalityTest(unittest.TestCase):
    def test_future_price_changes_do_not_change_earlier_feature_rows(self):
        prices = _market_prices()
        cutoff = pd.Timestamp(prices["trade_date"].drop_duplicates().iloc[270])
        changed = prices.copy()
        future = changed["trade_date"] > cutoff
        changed.loc[future, "close"] *= 1.4

        builders = (
            (build_gold_features, (pd.DataFrame(), pd.DataFrame())),
            (build_silver_features, ()),
            (build_market_features, ()),
        )
        for builder, extra in builders:
            with self.subTest(builder=builder.__name__):
                before = builder(prices, *extra)
                after = builder(changed, *extra)
                before_dates = pd.to_datetime(before["trade_date"])
                after_dates = pd.to_datetime(after["trade_date"])
                keep_before = before.loc[before_dates <= cutoff].reset_index(drop=True)
                keep_after = after.loc[after_dates <= cutoff].reset_index(drop=True)
                pd.testing.assert_frame_equal(keep_before, keep_after)


if __name__ == "__main__":
    unittest.main()
