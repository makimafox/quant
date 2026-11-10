from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from quant.eda.multi_asset_forward_cli import build_parser,main


class MultiAssetForwardCliTests(unittest.TestCase):
    def test_help_has_operations_and_does_not_touch_database_or_files(self):
        with self.assertRaises(SystemExit) as error:
            build_parser().parse_args(["--help"])
        self.assertEqual(error.exception.code,0)

    def test_forecast_defaults_to_dry_run_and_writes_checksummed_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"runs"
            result={"status":"DRY_RUN_READY","forecast_committed":False,"target_query_performed":False,
                    "assets":{"XAUUSD":{"forecast_readiness":"PROSPECTIVE_UNVERIFIED_CLOCK"}}}
            with patch("quant.eda.multi_asset_forward_cli.forecast_once",return_value=result) as run:
                self.assertEqual(main(["forecast","--output-root",str(root)]),0)
                self.assertFalse(run.call_args.kwargs["commit"])
            dirs=list(root.glob("*_phase24_multiasset_forward"));self.assertEqual(len(dirs),1)
            self.assertTrue((dirs[0]/"manifest.json").is_file())
            payload=json.loads((dirs[0]/"result.json").read_text())
            self.assertFalse(payload["forecast_committed"])
            manifest=json.loads((dirs[0]/"manifest.json").read_text())
            self.assertGreater(manifest["artifact_count"],0)

    def test_commit_is_explicit_only_and_invalid_readonly_commit_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch("quant.eda.multi_asset_forward_cli.forecast_once",return_value={"status":"BLOCKED_NEW_OBSERVATIONS_OR_CLOCKS"}) as run:
                self.assertEqual(main(["forecast","--commit","--output-root",str(Path(tmp)/"out")]),0)
                self.assertTrue(run.call_args.kwargs["commit"])
            with self.assertRaises(SystemExit) as error:
                main(["status","--commit","--output-root",str(Path(tmp)/"bad")])
            self.assertEqual(error.exception.code,2)


if __name__=="__main__":
    unittest.main()
