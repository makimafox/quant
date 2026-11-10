"""Synthetic yfinance connector contract tests; no network request is made."""

import unittest
from unittest.mock import patch

import pandas as pd

from quant.data.sources.yfinance_fetch import YFinanceSource


class YFinanceRequestIdentityTests(unittest.TestCase):
    def test_request_symbol_and_interval_are_recorded_as_unverified_identity(self):
        history = pd.DataFrame(
            {"Open": [100.0], "High": [102.0], "Low": [99.0], "Close": [101.0]},
            index=pd.DatetimeIndex(["2026-11-06"], name="Date"),
        )
        ticker = type("TickerFixture", (), {"history": lambda self, **kwargs: history})()
        with patch("quant.data.sources.yfinance_fetch.yf.Ticker", return_value=ticker) as factory:
            result = YFinanceSource().fetch_raw("^GSPC", period="10y", interval="1d")

        factory.assert_called_once_with("^GSPC")
        self.assertEqual(result.data.loc[0, "requested_symbol"], "^GSPC")
        self.assertEqual(result.data.loc[0, "requested_interval"], "1d")
        self.assertEqual(result.data.loc[0, "source"], "yfinance")
        self.assertEqual(result.data.loc[0, "provider_timestamp_raw"], "2026-11-06 00:00:00")
        self.assertNotIn("provider_symbol", result.data.columns)
        self.assertNotIn("source_interval", result.data.columns)


if __name__ == "__main__":
    unittest.main()
