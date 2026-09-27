"""TradingView spot-volume publication guard (no network required)."""

import unittest
from unittest.mock import Mock

import pandas as pd

from quant.data.sources.tradingview_fetch import TradingViewSource


class TradingViewVolumeTests(unittest.TestCase):
    @staticmethod
    def _source(volumes):
        frame = pd.DataFrame({
            "symbol": ["OANDA:XAUUSD"] * len(volumes),
            "open": [100.0] * len(volumes),
            "high": [101.0] * len(volumes),
            "low": [99.0] * len(volumes),
            "close": [100.5] * len(volumes),
            "volume": volumes,
        }, index=pd.date_range("2026-09-23", periods=len(volumes), name="datetime"))
        source = TradingViewSource()
        source._tv = Mock()
        source._tv.get_hist.return_value = frame
        return source

    def test_rejects_all_zero_spot_volume(self):
        with self.assertRaisesRegex(ValueError, "all-zero spot volume"):
            self._source([0.0, 0.0]).fetch_raw("XAUUSD")

    def test_rejects_missing_spot_volume(self):
        with self.assertRaisesRegex(ValueError, "invalid, or all-zero spot volume"):
            self._source([42.0, None]).fetch_raw("XAUUSD")

    def test_preserves_valid_spot_volume(self):
        result = self._source([42.0, 0.0]).fetch_raw("XAUUSD")
        self.assertEqual(result.data["volume"].tolist(), [42.0, 0.0])
        self.assertEqual(result.total_rows, 2)


if __name__ == "__main__":
    unittest.main()
