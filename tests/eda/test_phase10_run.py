from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from quant.eda.phase10_run import _allocate_run_dir, _prepare, run_phase10


class Phase10RunTests(unittest.TestCase):
    def test_phase10_rejects_schema_duplicate_labels_and_nonpositive_closes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            missing_schema = root / "missing_schema.csv"
            missing_schema.write_text("trade_date,symbol,close\n2024-01-01,XAUUSD,2000\n")
            with self.assertRaisesRegex(ValueError, "missing required columns"):
                _prepare(missing_schema)

            duplicate_dates = root / "duplicate_dates.csv"
            pd.DataFrame({"trade_date": ["2024-01-01", "2024-01-01"],
                          "symbol": ["XAUUSD", "XAUUSD"], "close": [2000, 2001],
                          "source": ["feed", "feed"]}).to_csv(duplicate_dates, index=False)
            with self.assertRaisesRegex(ValueError, "labels must be valid and unique"):
                _prepare(duplicate_dates)

            invalid_close = root / "invalid_close.csv"
            pd.DataFrame({"trade_date": ["2024-01-01"], "symbol": ["XAUUSD"],
                          "close": [0], "source": ["feed"]}).to_csv(invalid_close, index=False)
            with self.assertRaisesRegex(ValueError, "finite and positive"):
                _prepare(invalid_close)

    def test_run_directory_collision_gets_unique_suffix_and_preserves_prior(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            instant = datetime(2026, 11, 6, 12, 0, 0, tzinfo=timezone.utc)
            first = _allocate_run_dir(root, instant)
            marker = first / "keep.txt"
            marker.write_text("preserve", encoding="utf-8")
            second = _allocate_run_dir(root, instant)
            self.assertNotEqual(first, second)
            self.assertTrue(second.name.endswith("_01_xauusd_phase10_exploratory"))
            self.assertEqual(marker.read_text(encoding="utf-8"), "preserve")

    def test_synthetic_sandbox_pipeline_repeat_checksums_and_status(self):
        # Engineering-only coverage: do not fit models on TradingView-labeled
        # project history while its model-use rights remain unresolved.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rng = np.random.default_rng(2718)
            returns = rng.normal(0.0002, 0.008, 1200)
            synthetic = pd.DataFrame({
                "trade_date": pd.date_range("2020-01-01", periods=len(returns), freq="D"),
                "symbol": "XAUUSD",
                "close": 1800.0 * np.exp(np.cumsum(returns)),
                "source": "synthetic_fixture_only",
            })
            source = root / "synthetic_xauusd.csv"
            synthetic.to_csv(source, index=False)
            one = run_phase10(source, root / "runs", seed=2718, include_trees=False,
                              bootstrap_replicates=20,
                              now=datetime(2026, 11, 6, 12, 1, 0, tzinfo=timezone.utc))
            two = run_phase10(source, root / "runs", seed=2718, include_trees=False,
                              bootstrap_replicates=20,
                              now=datetime(2026, 11, 6, 12, 1, 0, tzinfo=timezone.utc))
            self.assertNotEqual(one, two)
            for run in (one, two):
                manifest = json.loads((run / "manifest.json").read_text())
                summary = json.loads((run / "run_summary.json").read_text())
                protocol = json.loads((run / "evaluation_protocol.json").read_text())
                self.assertEqual(manifest["classification"], "RESEARCH_SANDBOX")
                self.assertIn("NOT VALIDATED / NOT FOR TRADING", manifest["warning"])
                self.assertEqual(manifest["evaluation_protocol_sha256"],
                                 hashlib.sha256((run / "evaluation_protocol.json").read_bytes()).hexdigest())
                self.assertEqual(protocol["comparison_only_anchor"], "2024-11-20T00:00:00Z")
                self.assertIn("proxies only", protocol["observation_label_semantics"])
                self.assertEqual(protocol["classification"], "RESEARCH_SANDBOX")
                self.assertEqual(protocol["uncertainty_settings"]["replicates"], 20)
                self.assertEqual(protocol["negative_control_settings"]["replicates_per_outer_fold"], 50)
                self.assertEqual(protocol["negative_control_settings"]["reproducible_improvement_flag_threshold"], 0.8)
                self.assertEqual(summary["selected_features"], [])
                self.assertFalse(summary["verified_training"])
                self.assertFalse(summary["trading_ready"])
                for relative, record in manifest["artifacts"].items():
                    artifact = run / relative
                    self.assertTrue(artifact.is_file(), relative)
                    self.assertEqual(record["bytes"], artifact.stat().st_size, relative)
                    self.assertEqual(record["sha256"], hashlib.sha256(artifact.read_bytes()).hexdigest(), relative)
                self.assertEqual(set(protocol["protocols"]), {"1", "5", "20"})
                folds = json.loads((run / "folds.json").read_text())
                metrics = json.loads((run / "model_metrics.json").read_text())["by_horizon"]
                features = json.loads((run / "feature_diagnostics.json").read_text())["by_horizon"]
                targets = json.loads((run / "target_diagnostics.json").read_text())["horizons"]
                for horizon, info in folds["horizons"].items():
                    self.assertTrue(info["outer_folds"])
                    self.assertTrue(info["inner_folds"])
                    self.assertEqual(metrics[horizon]["multiplicity"]["family_size"], 36)
                    self.assertEqual(metrics[horizon]["multiplicity"]["unavailable_hypotheses_counted_as_p_one"], 18)
                    self.assertEqual(features[horizon]["multiple_testing_family"]["family_size"], 252)
                    self.assertEqual(len(targets[f"h{horizon}"]["outer_fold_coverage"]), 3)
                    self.assertTrue(targets[f"h{horizon}"]["observation_counts_by_year"])
                card = json.loads((run / "model_cards" / "h1_ridge.json").read_text())
                self.assertEqual(card["split_protocol_version"], protocol["protocols"]["1"]["protocol_version"])
                self.assertIn("pooled_comparisons_vs_baselines", card)
                self.assertIn("negative_control", card)
            self.assertEqual((one / "model_metrics.json").read_bytes(),
                             (two / "model_metrics.json").read_bytes())
            self.assertEqual((one / "folds.json").read_bytes(), (two / "folds.json").read_bytes())
            self.assertEqual((one / "feature_report.csv").read_bytes(),
                             (two / "feature_report.csv").read_bytes())
            first_plots = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in (one / "plots").glob("*.png")}
            second_plots = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in (two / "plots").glob("*.png")}
            self.assertEqual(first_plots, second_plots)
            self.assertIn("target_acf.png", first_plots)
            self.assertIn("baseline_deltas.png", first_plots)


if __name__ == "__main__":
    unittest.main()
