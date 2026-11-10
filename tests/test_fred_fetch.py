"""Tests for opt-in FRED vintage snapshot ingestion."""

import unittest
from pathlib import Path
import sys
import tempfile
from unittest.mock import Mock, patch

import pandas as pd

from quant.data.sources.base import RawDataResult
from quant.data.sources.fred_fetch import FredSource, main


class FredVintageSnapshotTests(unittest.TestCase):
    def test_fetches_each_requested_vintage_and_preserves_realtime_metadata(self):
        responses = []
        for realtime_start, realtime_end, value in (
            ("2024-01-15", "2024-02-01", "100.0"),
            ("2024-02-01", "9999-12-31", "101.0"),
        ):
            response = Mock()
            response.json.return_value = {
                "count": 1,
                "observations": [{"date": "2024-01-01", "value": value,
                                   "realtime_start": realtime_start, "realtime_end": realtime_end}],
            }
            responses.append(response)
        with patch("quant.data.sources.fred_fetch.requests.get", side_effect=responses) as get:
            result = FredSource().fetch_vintage_snapshots("CPIAUCSL", ["2024-01-15", "2024-02-01"],
                                                          api_key="test-api-key")

        self.assertEqual(len(result.data), 2)
        self.assertEqual(result.data["value"].tolist(), [100.0, 101.0])
        self.assertEqual(result.data["vintage_date"].tolist(), ["2024-01-15", "2024-02-01"])
        self.assertEqual(result.data["realtime_start"].tolist(), ["2024-01-15", "2024-02-01"])
        self.assertEqual(result.data["realtime_end"].tolist(), ["2024-02-01", "9999-12-31"])
        self.assertEqual(result.data["vintage_id"].tolist(), ["CPIAUCSL:2024-01-15", "CPIAUCSL:2024-02-01"])
        self.assertTrue(result.data["availability_status"].eq(
            "date_level_vintage_intraday_publication_unknown").all())
        self.assertNotIn("available_at", result.data.columns)
        self.assertNotIn("api_key", result.data.columns)
        self.assertEqual(get.call_count, 2)
        self.assertEqual(get.call_args_list[0].kwargs["params"]["output_type"], 1)
        self.assertEqual(get.call_args_list[0].kwargs["params"]["realtime_start"], "2024-01-15")

    def test_requires_key_without_making_request(self):
        with patch.dict("os.environ", {}, clear=True), patch("quant.data.sources.fred_fetch.requests.get") as get:
            with self.assertRaisesRegex(ValueError, "registered API key"):
                FredSource().fetch_vintage_snapshots("DFF", ["2024-01-15"])
        get.assert_not_called()

    def test_rejects_invalid_or_duplicate_vintage_dates(self):
        source = FredSource()
        with self.assertRaisesRegex(ValueError, "YYYY-MM-DD"):
            source.fetch_vintage_snapshots("DFF", ["01/15/2024"], api_key="key")
        with self.assertRaisesRegex(ValueError, "distinct"):
            source.fetch_vintage_snapshots("DFF", ["2024-01-15", "2024-01-15"], api_key="key")

    def test_missing_realtime_fields_fails_closed(self):
        response = Mock()
        response.json.return_value = {"count": 1, "observations": [{"date": "2024-01-01", "value": "1"}]}
        with patch("quant.data.sources.fred_fetch.requests.get", return_value=response):
            with self.assertRaisesRegex(ValueError, "missing date, value, or real-time fields"):
                FredSource().fetch_vintage_snapshots("DFF", ["2024-01-15"], api_key="key")

    def test_paginates_large_vintage_response(self):
        responses = []
        for date, value in (("2024-01-01", "1.0"), ("2024-01-02", "2.0")):
            response = Mock()
            response.json.return_value = {"count": 2,
                                          "observations": [{"date": date, "value": value,
                                                             "realtime_start": "2024-01-15",
                                                             "realtime_end": "9999-12-31"}]}
            responses.append(response)
        with patch("quant.data.sources.fred_fetch.requests.get", side_effect=responses) as get:
            result = FredSource().fetch_vintage_snapshots("DFF", ["2024-01-15"], api_key="key")
        self.assertEqual(result.data["date"].tolist(), ["2024-01-01", "2024-01-02"])
        self.assertEqual([call.kwargs["params"]["offset"] for call in get.call_args_list], [0, 1])

    def test_cli_saves_opt_in_vintage_snapshot_to_explicit_path(self):
        frame = pd.DataFrame({"date": ["2024-01-01"], "value": [1.0], "symbol": ["DFF"],
                              "source": ["fred"], "vintage_date": ["2024-01-15"],
                              "vintage_id": ["DFF:2024-01-15"], "realtime_start": ["2024-01-15"],
                              "realtime_end": ["9999-12-31"],
                              "availability_status": ["date_level_vintage_intraday_publication_unknown"],
                              "ingested_at": ["2024-01-16T00:00:00+00:00"]})
        result = RawDataResult("fred", "DFF", frame, "2024-01-01", "2024-01-01", 1,
                               "2024-01-16T00:00:00+00:00")
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "DFF_vintages.csv"
            argv = ["fred_fetch", "--symbol", "DFF", "--vintage-date", "2024-01-15",
                    "--vintage-output", str(output)]
            with patch.object(sys, "argv", argv), \
                    patch.object(FredSource, "fetch_vintage_snapshots", return_value=result) as fetch, \
                    patch("quant.data.sources.fred_fetch._print_summary"):
                main()
            fetch.assert_called_once_with("DFF", ["2024-01-15"])
            written = pd.read_csv(output)
            self.assertEqual(written["vintage_id"].tolist(), ["DFF:2024-01-15"])
            self.assertNotIn("available_at", written.columns)


if __name__ == "__main__":
    unittest.main()
