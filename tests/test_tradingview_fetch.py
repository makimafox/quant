"""TradingView spot-volume publication guard (no network required)."""

import unittest
from datetime import datetime, timezone
import os
import time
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
        self.assertEqual(result.data["source_exchange"].tolist(), ["OANDA", "OANDA"])
        self.assertEqual(result.data["source_interval"].tolist(), ["1d", "1d"])
        self.assertEqual(result.data["provider_symbol"].tolist(), ["OANDA:XAUUSD"] * 2)
        self.assertEqual(result.data["provider_timestamp_raw"].tolist(),
                         ["2026-09-23 00:00:00", "2026-09-24 00:00:00"])

    def test_naive_epoch_decoded_provider_times_round_trip_to_utc(self):
        previous_tz = os.environ.get("TZ")
        try:
            epoch = datetime(2026, 11, 4, 5, tzinfo=timezone.utc).timestamp()
            # tvDatafeed uses datetime.fromtimestamp(epoch), producing a naive local wall time.
            for zone in ("America/New_York", "Asia/Bangkok", "UTC"):
                with self.subTest(zone=zone):
                    os.environ["TZ"] = zone
                    time.tzset()
                    local_wall_time = datetime.fromtimestamp(epoch)
                    frame = pd.DataFrame({"symbol": ["OANDA:XAUUSD"], "open": [100.0], "high": [101.0],
                                          "low": [99.0], "close": [100.5], "volume": [42.0]},
                                         index=pd.DatetimeIndex([local_wall_time], name="datetime"))
                    source = TradingViewSource()
                    source._tv = Mock()
                    source._tv.get_hist.return_value = frame
                    result = source.fetch_raw("XAUUSD")
                    self.assertEqual(result.data["timestamp_utc"].iloc[0], pd.Timestamp("2026-11-04T05:00:00Z"))
                    self.assertEqual(result.data["date"].iloc[0], "2026-11-04")
        finally:
            if previous_tz is None:
                os.environ.pop("TZ", None)
            else:
                os.environ["TZ"] = previous_tz
            time.tzset()


if __name__ == "__main__":
    unittest.main()
