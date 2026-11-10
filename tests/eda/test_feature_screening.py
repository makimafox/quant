import contextlib
import io
import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from quant.eda.validation import screen_feature_family
from quant.eda.validation.screening import _feature_decision, _nonoverlapping_paper_portfolio
from quant.eda.validation.screen_cli import main as screen_cli_main


class FeatureScreeningTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2026)
        n = 180
        index = pd.RangeIndex(n)
        signal = rng.normal(size=n)
        target = 0.015 * signal + rng.normal(scale=0.01, size=n)
        self.features = pd.DataFrame({
            "candidate_a": signal,
            "candidate_b": rng.normal(size=n),
        }, index=index)
        self.target = pd.Series(target, index=index)
        self.decisions = pd.date_range("2020-01-01", periods=n, freq="D", tz="UTC")
        self.label_end = self.decisions + pd.Timedelta(days=1)

    def test_freezes_joint_hypothesis_family_and_reports_holm_and_placebo(self):
        result = screen_feature_family(
            self.features,
            {1: self.target, 5: self.target},
            self.decisions,
            {1: self.label_end, 5: self.decisions + pd.Timedelta(days=5)},
            family_id="fixture-v1", mode="engineering_demo", n_splits=3,
            negative_control_shift=4,
        )
        self.assertEqual(result["n_hypotheses_frozen"], 4)
        self.assertEqual(result["n_baseline_hypotheses_frozen"], 8)
        self.assertEqual([family["hypothesis_count"] for family in result["hypothesis_families"]], [4, 8])
        self.assertTrue(all(trial["baseline_family_id"] == "fixture-v1:naive-baseline-comparisons-v1"
                            for trial in result["trials"]))
        self.assertEqual(len(result["trials"]), 4)
        self.assertEqual({trial["n_hypotheses_frozen"] for trial in result["trials"]}, {4})
        self.assertTrue(all(trial["decision"] == "EXPLORATORY" for trial in result["trials"]))
        self.assertTrue(all(trial["negative_control_is_noncausal_and_not_selected"] for trial in result["trials"]))
        self.assertTrue(all(trial["hac_max_lag"] >= trial["horizon"] - 1 for trial in result["trials"]))
        self.assertTrue(all(trial["future_shift_negative_control_mean_improvement"] is not None
                            for trial in result["trials"]))
        self.assertTrue(all(len(trial["paper_portfolio_scenarios"]) == 12 for trial in result["trials"]))
        self.assertTrue(all(trial["paper_portfolio_warning"] for trial in result["trials"]))
        self.assertEqual({item["cost_bps_per_turnover_unit"]
                          for item in result["trials"][0]["paper_portfolio_scenarios"]}, {0.0, 5.0, 10.0, 20.0})
        h5_scenarios = [item for trial in result["trials"] if trial["horizon"] == 5
                        for item in trial["paper_portfolio_scenarios"]]
        self.assertTrue(all("skipped_overlapping_signals" in item for item in h5_scenarios))
        self.assertTrue(any(item["skipped_overlapping_signals"] > 0 for item in h5_scenarios))
        self.assertTrue(all(trial["fold_effect_std"] is not None for trial in result["trials"]))
        self.assertTrue(all([item["delay_observations"] for item in trial["latency_robustness"]] == [0, 1, 5]
                            for trial in result["trials"]))
        self.assertTrue(all(trial["latency_robustness_warning"] for trial in result["trials"]))
        self.assertTrue(all(set(trial["naive_baseline_comparisons"]) == {"zero_return", "training_mean"}
                            for trial in result["trials"]))
        raw = [trial["p_value"] for trial in result["trials"]]
        adjusted = [trial["holm_adjusted_p_value"] for trial in result["trials"]]
        self.assertTrue(all(adj >= p for adj, p in zip(adjusted, raw)))

    def test_one_step_screen_compares_with_persistence_and_adjusts_baseline_family(self):
        features = self.features.copy()
        features["log_return_1"] = np.sin(np.arange(len(features)) / 9)
        result = screen_feature_family(
            features, {1: self.target, 5: self.target}, self.decisions,
            {1: self.label_end, 5: self.decisions + pd.Timedelta(days=5)},
            family_id="baseline-comparison-v1", mode="engineering_demo", n_splits=3,
        )
        self.assertEqual(result["n_baseline_hypotheses_frozen"], 15)
        for trial in result["trials"]:
            comparisons = trial["naive_baseline_comparisons"]
            self.assertIn("zero_return", comparisons)
            self.assertIn("training_mean", comparisons)
            if trial["horizon"] == 1:
                self.assertIn("persistence_log_return_1", comparisons)
                self.assertIn("holm_adjusted_p_value", comparisons["persistence_log_return_1"])
            else:
                self.assertNotIn("persistence_log_return_1", comparisons)

    def test_redundancy_is_measured_only_on_each_training_fold(self):
        features = self.features.copy()
        features["candidate_a_copy"] = features["candidate_a"] * 3.0
        result = screen_feature_family(
            features, {1: self.target}, self.decisions, {1: self.label_end},
            family_id="redundancy-fixture-v1", mode="engineering_demo", n_splits=3,
        )
        pair = next(item for item in result["training_fold_redundancy_pairs"]
                    if (item["feature_a"], item["feature_b"]) == ("candidate_a", "candidate_a_copy"))
        self.assertEqual(pair["fold_horizon_occurrences"], 3)
        self.assertTrue(all(record["training_rows"] < 180 for record in pair["records"]))

    def test_nonoverlapping_paper_portfolio_uses_target_end_times(self):
        decisions = pd.date_range("2024-01-01", periods=4, freq="D", tz="UTC")
        result = _nonoverlapping_paper_portfolio(
            np.ones(4), np.array([0.1, 0.2, 0.3, 0.4]), decisions,
            decisions + pd.Timedelta(days=2),
        )
        self.assertEqual(result["trade_count"], 2)
        self.assertEqual(result["skipped_overlapping_signals"], 2)
        self.assertEqual(result["turnover_units"], 2.0)
        self.assertAlmostEqual(result["gross_return_sum"], 0.4)

    def test_verified_development_without_validated_contract_fails_pit_closed(self):
        result = screen_feature_family(
            self.features, {1: self.target}, self.decisions, {1: self.label_end},
            family_id="blocked-v1", mode="verified_development", n_splits=3,
        )
        self.assertEqual({trial["decision"] for trial in result["trials"]}, {"BLOCKED_PIT"})
        with self.assertRaises(TypeError):
            screen_feature_family(
                self.features, {1: self.target}, self.decisions, {1: self.label_end},
                family_id="no-booleans", mode="verified_development", pit_verified=True,
            )

    def test_feature_decision_table_covers_all_statuses_and_gate_order(self):
        passing_trial = {"naive_baseline_comparisons": {
            "zero_return": {"holm_adjusted_p_value": 0.01,
                             "mean_squared_error_improvement_vs_baseline": 0.1,
                             "folds_with_positive_improvement": 3},
            "training_mean": {"holm_adjusted_p_value": 0.02,
                              "mean_squared_error_improvement_vs_baseline": 0.05,
                              "folds_with_positive_improvement": 2},
        }}
        all_gates = {"source_verified": True, "pit_verified": True,
                     "untouched_holdout_verified": True}
        cases = [
            ("engineering_demo", {}, "EXPLORATORY"),
            ("verified_development", {"source_verified": False, "pit_verified": True,
                                       "untouched_holdout_verified": True}, "BLOCKED_PIT"),
            ("verified_development", {"source_verified": True, "pit_verified": True,
                                       "untouched_holdout_verified": False}, "HOLDOUT_NOT_AVAILABLE"),
            ("verified_development", all_gates, "ELIGIBLE_FOR_MODELING"),
        ]
        for mode, readiness, expected in cases:
            with self.subTest(expected=expected):
                decision, reason = _feature_decision(
                    passing_trial, mode=mode, readiness=readiness, alpha=0.05)
                self.assertEqual(decision, expected)
                self.assertTrue(reason)

        failing_trial = {"naive_baseline_comparisons": {
            "zero_return": {"holm_adjusted_p_value": 0.20,
                             "mean_squared_error_improvement_vs_baseline": 0.1,
                             "folds_with_positive_improvement": 3},
        }}
        self.assertEqual(_feature_decision(failing_trial, mode="verified_development",
                                           readiness=all_gates, alpha=0.05)[0], "REJECTED")

    def test_rejects_misaligned_target_or_invalid_family(self):
        with self.assertRaisesRegex(ValueError, "align exactly"):
            screen_feature_family(
                self.features, {1: self.target.iloc[:-1]}, self.decisions, {1: self.label_end},
                family_id="bad-v1",
            )
        with self.assertRaisesRegex(ValueError, "family_id"):
            screen_feature_family(
                self.features, {1: self.target}, self.decisions, {1: self.label_end}, family_id="",
            )

    def test_screening_cli_writes_new_machine_readable_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frame = self.features.iloc[:120].copy()
            frame["decision_time"] = self.decisions[:120].astype(str)
            frame["target_h1"] = self.target.iloc[:120].to_numpy()
            frame["target_end_h1"] = self.label_end[:120].astype(str)
            source = root / "screen_input.csv"
            output = root / "screening.json"
            frame.to_csv(source, index=False)
            argv = ["screen_cli", "--input", str(source), "--horizon", "1:target_h1:target_end_h1",
                    "--family-id", "cli-fixture-v1", "--output", str(output)]
            cli_output = io.StringIO()
            with patch("sys.argv", argv), contextlib.redirect_stdout(cli_output):
                screen_cli_main()
            report = json.loads(output.read_text())
            self.assertEqual(report["family_id"], "cli-fixture-v1")
            self.assertEqual(report["n_hypotheses_frozen"], 2)
            printed = json.loads(cli_output.getvalue())
            self.assertEqual(printed["feature_hypotheses"], 2)
            self.assertEqual(printed["baseline_comparison_hypotheses"], 4)
            with patch("sys.argv", argv), self.assertRaises(SystemExit):
                screen_cli_main()


if __name__ == "__main__":
    unittest.main()
