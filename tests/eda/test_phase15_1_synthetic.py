import hashlib
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from quant.eda.phase15_1_synthetic import (
    benchmark_synthetic_bars,
    generate_synthetic_ohlc,
    run_synthetic_validation,
)
from quant.eda.target_research import build_targets


class Phase15SyntheticEngineeringTests(unittest.TestCase):
    def test_target_alignment_and_parkinson_lags_one_through_three(self):
        bars = generate_synthetic_ohlc(seed=151, rows=800)
        dates = pd.DatetimeIndex(pd.to_datetime(bars["trade_date"], utc=True))
        close = pd.Series(bars["close"].to_numpy(), index=dates)
        targets = build_targets(close, (1, 5, 20))
        for horizon in (1, 5, 20):
            origin = 50
            returns = np.diff(np.log(close.iloc[origin:origin + horizon + 1].to_numpy()))
            expected = np.sqrt(np.square(returns).sum())
            self.assertAlmostEqual(targets.iloc[origin][f"forward_realized_volatility_h{horizon}"], expected)
            self.assertEqual(targets.iloc[origin][f"label_end_h{horizon}"], dates[origin + horizon])
            self.assertTrue(targets[f"forward_realized_volatility_h{horizon}"].tail(horizon).isna().all())

        range_variance = np.square(np.log(bars["high"] / bars["low"])) / (4.0 * np.log(2.0))
        cut = 400
        future_changed = bars.copy()
        future_changed.loc[cut:, "high"] *= 1.1
        future_changed.loc[cut:, "low"] /= 1.1
        changed_range_variance = np.square(np.log(future_changed["high"] / future_changed["low"])) / (4.0 * np.log(2.0))
        for lag in (1, 2, 3):
            original_feature = range_variance.shift(lag)
            mutated_feature = changed_range_variance.shift(lag)
            origin_rows = np.arange(len(bars))
            uses_pre_cut_bar = origin_rows - lag < cut
            np.testing.assert_allclose(original_feature[uses_pre_cut_bar], mutated_feature[uses_pre_cut_bar],
                                       equal_nan=True)

    def test_benchmark_is_seeded_nested_and_refuses_real_source_labels(self):
        bars = generate_synthetic_ohlc(seed=151, rows=1400)
        first = benchmark_synthetic_bars(bars)
        second = benchmark_synthetic_bars(generate_synthetic_ohlc(seed=151, rows=1400))
        self.assertEqual(first, second)
        self.assertEqual(first["classification"], "SYNTHETIC_TEST_ONLY")
        self.assertFalse(first["model_fitting"])
        self.assertEqual(first["candidate_features_scored"], 0)
        for horizon in ("1", "5", "20"):
            result = first["folds"][horizon]
            self.assertEqual(len(result["outer_folds"]), 3)
            self.assertTrue(all(fold["inner_folds"] == 2 for fold in result["outer_folds"]))
            self.assertTrue(all(fold["purged_train_rows"] > 0 for fold in result["outer_folds"]))
            self.assertEqual(set(result["pooled_metrics"]), {
                "training_mean_variance", "training_median_variance",
                "last_daily_variance_persistence", "rolling_daily_variance", "ewma_daily_variance",
            })
        wrong_source = bars.copy()
        wrong_source["source"] = "tradingview"
        with self.assertRaisesRegex(ValueError, "refuses non-synthetic"):
            benchmark_synthetic_bars(wrong_source)

    def test_run_is_reproducible_checksummed_and_not_market_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            instant = datetime(2026, 11, 6, 17, 0, tzinfo=timezone.utc)
            first = run_synthetic_validation(temp, now=instant)
            second = run_synthetic_validation(temp, now=instant)
            self.assertNotEqual(first, second)
            self.assertTrue(first.name.endswith("_xauusd_phase15_1_daily_volatility"))
            metrics_one = (first / "fold_metrics.json").read_bytes()
            metrics_two = (second / "fold_metrics.json").read_bytes()
            self.assertEqual(metrics_one, metrics_two)
            for run in (first, second):
                manifest = json.loads((run / "manifest.json").read_text())
                summary = json.loads((run / "run_summary.json").read_text())
                self.assertEqual(manifest["classification"], "SYNTHETIC_TEST_ONLY")
                self.assertFalse(summary["verified_pit"])
                self.assertFalse(summary["independently_validated"])
                self.assertFalse(summary["trading_ready"])
                self.assertEqual(summary["status"], "BLOCKED_SOURCE_RIGHTS")
                self.assertFalse(summary["real_data_scored"])
                self.assertEqual(summary["selected_features"], [])
                for expected in (
                    "experiment_ledger.jsonl",
                    "fold_predictions.csv",
                    "synthetic_data_audit.json",
                    "target_diagnostics.json",
                    "lag_sensitivity.json",
                    "feature_catalog.json",
                    "fold_coverage.json",
                    "figure_data.json",
                ):
                    self.assertIn(expected, manifest["artifacts"])
                self.assertTrue({"source_rights_audit.json", "source_rights_gate.json"} & set(manifest["artifacts"]))
                self.assertTrue(any(name.startswith("model_cards/") for name in manifest["artifacts"]))
                self.assertTrue(any(name.startswith("plots/") for name in manifest["artifacts"]))
                ledger = [json.loads(line) for line in (run / "experiment_ledger.jsonl").read_text().splitlines()]
                self.assertEqual({row["phase"] for row in ledger}, {"9", "10-11", "12", "14.1", "15.0", "15.1"})
                self.assertTrue(all(row["candidate_count"] == 0 for row in ledger if row["phase"] == "15.1"))
                for name, item in manifest["artifacts"].items():
                    payload = (run / name).read_bytes()
                    self.assertEqual(len(payload), item["bytes"])
                    self.assertEqual(hashlib.sha256(payload).hexdigest(), item["sha256"])
                protocol = run / "frozen_protocol.json"
                self.assertFalse(protocol.stat().st_mode & 0o222)
                self.assertEqual(manifest["protocol_sha256"], hashlib.sha256(protocol.read_bytes()).hexdigest())
                source = pd.read_csv(run / "synthetic_input.csv")
                self.assertEqual(set(source["source"]), {"synthetic_fixture_only"})
                predictions = pd.read_csv(run / "fold_predictions.csv")
                self.assertFalse(predictions.empty)
                self.assertEqual(set(predictions["horizon"]), {1, 5, 20})
                audit = json.loads((run / "synthetic_data_audit.json").read_text())
                self.assertEqual(audit["ohlc_ordering_violations"], 0)
                lag = json.loads((run / "lag_sensitivity.json").read_text())
                self.assertTrue(all(item["passed"] for item in lag["scenarios"]))


if __name__ == "__main__":
    unittest.main()
