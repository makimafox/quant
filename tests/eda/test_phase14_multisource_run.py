from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from quant.eda import phase14_multisource_run as runner


class Phase14MultiSourceRunnerTests(unittest.TestCase):
    @staticmethod
    def _write_raw(path: Path, symbol: str, source: str, dates: pd.DatetimeIndex, seed: int) -> None:
        rng = np.random.default_rng(seed)
        returns = rng.normal(0.0002, 0.006, len(dates))
        close = 1900 * np.exp(np.cumsum(returns)) if symbol == "XAUUSD" else 18 * np.exp(np.cumsum(returns))
        pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "symbol": symbol, "source": source,
                      "close": close, "open": close * 0.999, "high": close * 1.004,
                      "low": close * 0.996, "volume": 0}).to_csv(path, index=False)

    def test_protocol_is_frozen_before_scoring_and_outputs_are_hashed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw = root / "src/quant/data/raw"
            raw.mkdir(parents=True)
            dates = pd.date_range("2021-01-01", periods=700, freq="D")
            gold = raw / "XAUUSD_raw.csv"
            vix = raw / "VIX_raw.csv"
            self._write_raw(gold, "XAUUSD", "tradingview", dates, 11)
            self._write_raw(vix, "^VIX", "yfinance", dates, 22)
            output = root / "reports/figures"
            real_score = runner._score_configuration
            observed_calls = []

            def score_after_freeze(*args, **kwargs):
                dirs = list(output.glob("*" + runner.RUN_SUFFIX))
                self.assertEqual(len(dirs), 1)
                protocol = dirs[0] / "protocol.json"
                self.assertTrue(protocol.is_file())
                self.assertFalse(protocol.stat().st_mode & 0o222)
                observed_calls.append(True)
                return real_score(*args, **kwargs)

            with patch.object(runner, "_score_configuration", side_effect=score_after_freeze):
                run_dir = runner.run_phase14_multisource(root, output, seed=7,
                    now=datetime(2026, 11, 6, tzinfo=timezone.utc))
            self.assertTrue(observed_calls)
            protocol_path = run_dir / "protocol.json"
            protocol = json.loads(protocol_path.read_text())
            digest = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
            self.assertEqual((run_dir / "protocol.sha256").read_text().split()[0], digest)
            self.assertEqual(protocol["availability_scenarios"]["lags"], [1, 2, 3])
            self.assertEqual(protocol["verified_pit"], "NO-GO; actual event/bar/publication/availability times and revisions remain unknown")
            summary = json.loads((run_dir / "run_summary.json").read_text())
            self.assertEqual(summary["scored_configurations"], 18)
            metrics = pd.read_csv(run_dir / "fold_metrics.csv")
            self.assertEqual(set(metrics["source_group"]), {"gold_only", "vix_only", "full"})
            self.assertEqual(set(metrics["target_family"]), {"forward_log_return", "forward_realized_volatility"})
            self.assertEqual(set(metrics["horizon"]), {1, 5, 20})
            self.assertTrue((metrics["model"] == "ridge").any())
            manifest = json.loads((run_dir / "manifest.json").read_text())
            for item in manifest["files"]:
                payload = (run_dir / item["path"]).read_bytes()
                self.assertEqual(len(payload), item["bytes"])
                self.assertEqual(hashlib.sha256(payload).hexdigest(), item["sha256"])

    def test_unknown_input_selection_fails_without_assuming_cleaned_files(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(FileNotFoundError):
                runner._discover_inputs(Path(temp), {"primary_source_datasets": []})


if __name__ == "__main__":
    unittest.main()
