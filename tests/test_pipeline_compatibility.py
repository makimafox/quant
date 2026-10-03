"""The container's pandas version must preserve source volume statuses."""

from pathlib import Path
import tempfile
import unittest

import pandas as pd

from quant.data.pipeline.clean_pipeline import CleanDataPipeline, MARKET


class PipelineCompatibilityTests(unittest.TestCase):
    def test_nullable_volume_statuses(self):
        with tempfile.TemporaryDirectory() as temp:
            for name, symbol in MARKET.items():
                frame = pd.DataFrame({
                    "date": ["2026-09-01", "2026-09-02", "2026-09-03", "2026-09-04"],
                    "timestamp_utc": [f"2026-09-0{i}T00:00:00Z" for i in range(1, 5)],
                    "symbol": symbol,
                    "source": "tradingview" if name in ("XAUUSD", "XAGUSD") else "yfinance",
                    "open": 100, "high": 101, "low": 99, "close": 100,
                    "adj_close": 100, "volume": [100, 0, None, -1],
                    "ingested_at": "2026-10-03T00:00:00Z",
                })
                frame.to_csv(Path(temp) / f"{name}_raw.csv", index=False)
            market = CleanDataPipeline(raw_dir=temp).clean_market_prices()
            gold = market.loc[market.symbol.eq("XAUUSD")]
            self.assertEqual(gold.volume_status.tolist(),
                             ["observed", "zero_reported", "missing", "invalid_negative"])


if __name__ == "__main__":
    unittest.main()
