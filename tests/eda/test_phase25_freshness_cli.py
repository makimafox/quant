from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from quant.eda.multi_asset_forward_cli import main


class Phase25FreshnessCliTests(unittest.TestCase):
    def test_freshness_is_read_only_report_path_in_existing_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "runs"
            payload = {
                "status": "OK", "operation": "check", "read_only": True,
                "target_labels_read": False, "forecast_committed": False,
                "freshness_status": {"assets": {"XAUUSD": {
                    "latest_bar_label": "2026-11-05",
                    "latest_verified_complete_time": None,
                    "forecast_commit_eligible": False,
                }}},
                "source_quality_by_asset": {"XAUUSD": {"row_count": 1}},
                "phase21": {"bytes_unchanged": True}, "phase24_ledger": {"valid": True},
            }
            with patch("quant.eda.multi_asset_forward_cli.check", return_value=payload) as reader, \
                    patch("quant.eda.multi_asset_forward_cli.forecast_once",
                          side_effect=AssertionError("freshness must not forecast")) as forecast, \
                    patch("quant.eda.multi_asset_forward_cli.mature_once",
                          side_effect=AssertionError("freshness must not mature labels")) as mature:
                self.assertEqual(main(["freshness", "--output-root", str(output)]), 0)
            self.assertEqual(reader.call_count, 1)
            forecast.assert_not_called()
            mature.assert_not_called()
            runs = list(output.glob("*_phase25_ingestion_freshness"))
            self.assertEqual(len(runs), 1)
            freshness = json.loads((runs[0] / "freshness_status.json").read_text())
            self.assertIsNone(freshness["assets"]["XAUUSD"]["latest_verified_complete_time"])
            self.assertFalse(json.loads((runs[0] / "run_summary.json").read_text())["commit_requested"])
            manifest = json.loads((runs[0] / "manifest.json").read_text())
            self.assertIn("freshness_status.json", {item["path"] for item in manifest["artifacts"]})

    def test_freshness_rejects_commit_flag(self):
        with self.assertRaises(SystemExit) as error:
            main(["freshness", "--commit"])
        self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
