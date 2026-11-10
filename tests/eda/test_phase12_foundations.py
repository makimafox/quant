import tempfile
import unittest
import json
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from quant.eda.data_capability import audit_ohlc, inspect_capabilities
from quant.eda.feature_evolution import FeatureEvolution, materialize_candidates
from quant.eda.target_research import build_targets, target_contracts
from quant.eda.phase12_run import _evaluate, _next_action, _plots, _run_dir, verify_manifest
from quant.eda.research_diagnostics import training_diagnostics
from quant.eda.model_diagnostics import summarize_coefficients


class Phase12TargetTests(unittest.TestCase):
    def test_future_targets_and_historical_volatility_have_exact_alignment(self):
        increments = np.arange(1, 31, dtype=float) / 1000
        close = pd.Series(100 * np.exp(np.cumsum(increments)))
        result = build_targets(close)
        for h in (1, 5, 20):
            t = 8
            future = increments[t + 1:t + h + 1]
            self.assertAlmostEqual(result.loc[t, f"forward_log_return_h{h}"], future.sum())
            self.assertAlmostEqual(result.loc[t, f"forward_realized_volatility_h{h}"], np.sqrt(np.sum(future ** 2)))
            self.assertAlmostEqual(result.loc[t, f"forward_realized_variance_h{h}"], np.sum(future ** 2))
            self.assertAlmostEqual(result.loc[t, f"forward_realized_variance_h{h}"],
                                   result.loc[t, f"forward_realized_volatility_h{h}"] ** 2)
            self.assertEqual(result.loc[t, f"label_end_h{h}"], t + h)
            self.assertTrue(result[f"forward_log_return_h{h}"].tail(h).isna().all())
            self.assertTrue(result[f"forward_realized_variance_h{h}"].tail(h).isna().all())
        self.assertAlmostEqual(result.loc[8, "historical_realized_volatility_h5"],
                               np.sqrt(np.sum(increments[4:9] ** 2)))

    def test_targets_obey_end_boundaries_and_contracts_are_exploratory(self):
        close = pd.Series(np.exp(np.arange(40, dtype=float) / 100))
        changed = close.copy()
        changed.iloc[20:] *= 3
        before, after = build_targets(close), build_targets(changed)
        for h in (1, 5, 20):
            pd.testing.assert_series_equal(before[f"forward_log_return_h{h}"].iloc[:max(0, 20-h)],
                                           after[f"forward_log_return_h{h}"].iloc[:max(0, 20-h)])
        for contract in target_contracts():
            self.assertEqual(contract.classification, "UNVERIFIED_EXPLORATORY_REAL")
            self.assertIn("purge", contract.overlap_policy)
            self.assertIn("unverified", contract.label_available_at)

    def test_invalid_horizons_values_and_chronology_fail(self):
        with self.assertRaisesRegex(ValueError, "horizons"):
            target_contracts((1, 2))
        with self.assertRaisesRegex(ValueError, "finite and positive"):
            build_targets(pd.Series([1.0] * 21 + [0.0]))
        with self.assertRaisesRegex(ValueError, "chronological"):
            build_targets(pd.Series(np.ones(25), index=list(reversed(range(25)))))
        with self.assertRaisesRegex(ValueError, "insufficient"):
            build_targets(pd.Series(np.ones(20)))


class Phase12CapabilityTests(unittest.TestCase):
    def test_ohlc_coherence_and_missing_values(self):
        frame = pd.DataFrame({"open": [10, 10, None], "high": [12, 9, 12],
                              "low": [9, 8, 9], "close": [11, 10, 11]})
        audit = audit_ohlc(frame)
        self.assertEqual(audit["ordering_violations"], 1)
        self.assertEqual(audit["missing_or_nonfinite"], 1)

    def test_inventory_fails_closed_even_with_plausible_source_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "src/quant/data/cleaned"
            directory.mkdir(parents=True)
            path = directory / "cleaned_market_prices.csv"
            pd.DataFrame({"trade_date": ["2020-01-01", "2020-01-02"],
                          "symbol": ["XAUUSD", "XAUUSD"], "open": [10, 11],
                          "high": [12, 13], "low": [9, 10], "close": [11, 12],
                          "source": ["tradingview", "tradingview"]}).to_csv(path, index=False)
            report = inspect_capabilities(root)
            self.assertEqual(report["strict_pit_status"], "PIT_BLOCKED")
            self.assertFalse(report["strict_pit_override_available"])
            self.assertEqual(report["records"][0]["known_at_evidence"], "UNAVAILABLE")
            self.assertEqual(report["records"][0]["license_status"], "UNVERIFIED")
            self.assertEqual(sum(r.get("status") == "UNAVAILABLE" for r in report["records"]), 2)
            data = pd.read_csv(path)
            data.loc[0, "trade_date"] = "2020-01-01T00:00:00Z"
            data.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "date-only"):
                inspect_capabilities(root)

    def test_duplicate_market_keys_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "src/quant/data/cleaned"
            directory.mkdir(parents=True)
            row = {"trade_date": "2020-01-01", "symbol": "XAUUSD", "open": 10,
                   "high": 12, "low": 9, "close": 11, "source": "tradingview"}
            pd.DataFrame([row, row]).to_csv(directory / "cleaned_market_prices.csv", index=False)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                inspect_capabilities(tmp)

    def test_missing_market_source_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(FileNotFoundError, "required source dataset"):
                inspect_capabilities(tmp)

    def test_cross_market_source_remains_descriptive_without_alignment_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "src/quant/data/cleaned"
            directory.mkdir(parents=True)
            rows = [{"trade_date": date, "symbol": symbol, "open": 10, "high": 12,
                     "low": 9, "close": 11, "source": "provider"}
                    for date, symbol in (("2020-01-01", "XAUUSD"), ("2020-01-02", "XAGUSD"))]
            pd.DataFrame(rows).to_csv(directory / "cleaned_market_prices.csv", index=False)
            report = inspect_capabilities(tmp)
            silver = next(row for row in report["records"] if row["instrument"] == "XAGUSD")
            self.assertEqual(silver["strict_pit_status"], "PIT_BLOCKED")
            self.assertIn("descriptive only", silver["allowable_usage"])
            self.assertTrue(any("alignment" in reason for reason in silver["blocking_reasons"]))


class Phase12OhlcFeatureTests(unittest.TestCase):
    def test_prior_bar_formulas_warmup_and_no_current_bar_dependency(self):
        close = np.arange(100, 135, dtype=float)
        bars = pd.DataFrame({"open": close - 0.5, "high": close + 1,
                             "low": close - 1, "close": close})
        engine = FeatureEvolution(seed=12, max_candidates=18)
        body = engine.propose(generation=1, operation="lagged_ohlc_body", parent_ids=(),
                              parameters={"lag": 1})
        parkinson = engine.propose(generation=1, operation="lagged_parkinson_volatility", parent_ids=(),
                                   parameters={"lag": 1, "window": 20})
        specs = [engine.archive[body.feature_id], engine.archive[parkinson.feature_id]]
        made = materialize_candidates(bars, specs)
        self.assertTrue(pd.isna(made.loc[0, body.feature_id]))
        self.assertTrue(made[parkinson.feature_id].iloc[:20].isna().all())
        self.assertAlmostEqual(made.loc[20, body.feature_id], np.log(close[19] / (close[19] - 0.5)))
        expected = np.sqrt(np.mean(np.log((close[:20] + 1) / (close[:20] - 1)) ** 2) / (4 * np.log(2)))
        self.assertAlmostEqual(made.loc[20, parkinson.feature_id], expected)
        self.assertEqual(specs[1].dependency_offsets, tuple(range(-20, 0)))
        self.assertEqual(specs[1].known_at_status, "ASSUMED")
        self.assertEqual(specs[1].target_applicability, ("forward_realized_volatility",))
        changed = bars.copy()
        changed.loc[25:, ["open", "high", "low", "close"]] *= 3
        changed_made = materialize_candidates(changed, specs)
        pd.testing.assert_frame_equal(made.iloc[:26], changed_made.iloc[:26])

    def test_invalid_bars_and_unregistered_parameters_are_rejected(self):
        bars = pd.DataFrame({"open": [10.0] * 25, "high": [12.0] * 25,
                             "low": [9.0] * 25, "close": [11.0] * 25})
        engine = FeatureEvolution(seed=12, max_candidates=18)
        valid = engine.propose(generation=1, operation="lagged_ohlc_body", parent_ids=(),
                               parameters={"lag": 1})
        bad = engine.propose(generation=1, operation="lagged_ohlc_body", parent_ids=(),
                             parameters={"lag": 0})
        self.assertEqual(bad.status, "REJECTED")
        self.assertIn("lagged_body_requires_lag_one", bad.reasons)
        bars.loc[10, "high"] = 8
        with self.assertRaisesRegex(ValueError, "coherent"):
            materialize_candidates(bars, [engine.archive[valid.feature_id]])


class Phase12RunnerTests(unittest.TestCase):
    def test_zero_signal_cannot_satisfy_relative_gain_gates(self):
        rng = np.random.default_rng(41)
        base = pd.DataFrame({"log_return_1": rng.normal(size=110), "other": rng.normal(size=110)})
        feature = pd.Series(rng.normal(size=110))
        def fold(number, train_end, eval_end):
            return SimpleNamespace(fold=number, train_indices=tuple(range(train_end)),
                                   evaluation_indices=tuple(range(train_end, eval_end)))
        outer = (fold(1, 40, 60), fold(2, 60, 80), fold(3, 80, 100))
        inner = tuple((fold(1, 20, 30), fold(2, 30, 40)) for _ in outer)
        result = _evaluate(base, feature, np.zeros(110), np.zeros(110),
                           SimpleNamespace(outer_folds=outer, inner_folds=inner),
                           target="forward_log_return", horizon=1, seed=2718)
        self.assertEqual(result["status"], "SCORED")
        self.assertFalse(result["gates"]["one_percent_vs_parent"])
        self.assertFalse(result["gates"]["one_percent_vs_best_simple_baseline"])
        self.assertEqual(result["raw_p_value"], 1.0)

    def test_coefficient_stability_reports_sign_changes_and_pruning(self):
        rows = [{"candidate_standardized_coefficient": 0.1},
                {"candidate_standardized_coefficient": -0.2},
                {"candidate_standardized_coefficient": 0.3}]
        report = summarize_coefficients(rows)
        self.assertFalse(report["same_nonzero_sign_in_all_folds"])
        self.assertEqual(report["coefficient_range"], [-0.2, 0.3])
        self.assertEqual(summarize_coefficients([])["status"], "NOT_EVALUATED")

    def test_fallback_regime_threshold_uses_only_supplied_training_rows(self):
        training = np.arange(1, 81, dtype=float)
        first = training_diagnostics(training, training * .01, training, horizon=5)
        future_values = np.concatenate([training, np.full(20, 100000.0)])
        unchanged = training_diagnostics(future_values[:80], training * .01, future_values[:80], horizon=5)
        self.assertEqual(first, unchanged)
        self.assertEqual(first["training_only_regime"]["q75_threshold"], np.quantile(training, .75))
        self.assertEqual(first["training_only_regime"]["high_rows"], 20)
        self.assertEqual(first["overlap_shared_increments"], 4)

    def test_redundant_candidate_is_pruned_before_candidate_fit_but_baselines_remain(self):
        rng = np.random.default_rng(3)
        base = pd.DataFrame({"log_return_1": rng.normal(size=110), "other": rng.normal(size=110)})
        y = rng.normal(size=110)
        def fold(number, train_end, eval_end):
            return SimpleNamespace(fold=number, train_indices=tuple(range(train_end)),
                                   evaluation_indices=tuple(range(train_end, eval_end)))
        outer = (fold(1, 40, 60), fold(2, 60, 80), fold(3, 80, 100))
        inner = tuple((fold(1, 20, 30), fold(2, 30, 40)) for _ in outer)
        evaluation = SimpleNamespace(outer_folds=outer, inner_folds=inner)
        result = _evaluate(base, base["other"], y, np.ones(110), evaluation,
                           target="forward_log_return", horizon=1, seed=2718)
        self.assertEqual(result["status"], "REJECTED")
        self.assertEqual(result["reason"], "training_fold_redundancy")
        self.assertEqual(result["raw_p_value"], 1.0)
        self.assertIn("zero_return", result["pooled_metrics"])
        self.assertNotIn("candidate_ridge", result["pooled_metrics"])
        self.assertEqual(len(result["negative_control"]), 3)

    def test_stop_and_run_directory_collision(self):
        self.assertEqual(_next_action([{"decision": "REJECTED"}, {"decision": "INCONCLUSIVE"}]), "STOP_NO_EVIDENCE")
        self.assertEqual(_next_action([{"decision": "PROMISING_EXPLORATORY"}]), "REPLICATE_ON_FUTURE_PROTECTED_DATA")
        with tempfile.TemporaryDirectory() as tmp:
            now = datetime(2024, 1, 1, tzinfo=timezone.utc)
            first = _run_dir(Path(tmp), now)
            second = _run_dir(Path(tmp), now)
            self.assertNotEqual(first, second)
            self.assertTrue(first.is_dir() and second.is_dir())

    def test_volatility_uses_matched_baselines_and_fold_local_fits(self):
        rng = np.random.default_rng(9)
        base = pd.DataFrame({"log_return_1": rng.normal(size=110), "other": rng.normal(size=110)})
        feature = pd.Series(rng.normal(size=110))
        y = np.abs(rng.normal(size=110))
        historical = np.full(110, 0.8)
        def fold(number, train_end, eval_end):
            return SimpleNamespace(fold=number, train_indices=tuple(range(train_end)),
                                   evaluation_indices=tuple(range(train_end, eval_end)))
        outer = (fold(1, 40, 60), fold(2, 60, 80), fold(3, 80, 100))
        inner = tuple((fold(1, 20, 30), fold(2, 30, 40)) for _ in outer)
        result = _evaluate(base, feature, y, historical, SimpleNamespace(outer_folds=outer, inner_folds=inner),
                           target="forward_realized_volatility", horizon=5, seed=2718)
        repeated = _evaluate(base, feature, y, historical, SimpleNamespace(outer_folds=outer, inner_folds=inner),
                             target="forward_realized_volatility", horizon=5, seed=2718)
        self.assertEqual(result, repeated)
        self.assertEqual(result["status"], "SCORED")
        self.assertIn("historical_volatility", result["pooled_metrics"])
        self.assertNotIn("zero_return", result["pooled_metrics"])
        self.assertEqual(result["pooled_metrics"]["historical_volatility"]["n"], 60)
        self.assertEqual(len(result["fold_metrics"]), 3)
        self.assertEqual(result["bootstrap_comparisons"]["parent_ridge"]["block_length"], 5)

    def test_manifest_corruption_is_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = root / "a.json"
            artifact.write_text("{}")
            (root / "manifest.json").write_text(json.dumps({"artifacts": {"a.json": {
                "bytes": 2, "sha256": hashlib.sha256(b"{}").hexdigest()}}}))
            verify_manifest(root)
            artifact.write_text("[]")
            with self.assertRaisesRegex(ValueError, "checksum"):
                verify_manifest(root)

    def test_plots_are_deterministic_for_the_same_data(self):
        targets = ("forward_log_return", "forward_realized_volatility")
        diagnostics = {f"{target}_h{h}": {"valid_development_rows": 100}
                       for target in targets for h in (1, 5, 20)}
        trials = [{"target": targets[0], "horizon": 1, "result": {"status": "REJECTED"}, "decision": "REJECTED"}]
        with tempfile.TemporaryDirectory() as tmp:
            first, second = Path(tmp) / "first", Path(tmp) / "second"
            first.mkdir(); second.mkdir()
            paths = _plots(first, diagnostics, trials)
            self.assertEqual(paths, _plots(second, diagnostics, trials))
            for path in paths:
                self.assertEqual((first / path).read_bytes(), (second / path).read_bytes())


if __name__ == "__main__":
    unittest.main()
