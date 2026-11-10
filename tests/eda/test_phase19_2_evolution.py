"""Synthetic-only checks for the bounded Phase 19.2 evolution machinery."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from quant.eda.phase19_2_feature_evolution import (
    MAX_CANDIDATES_PER_GENERATION, MAX_GENERATIONS, build_candidate_features,
    candidate_catalog, choose_generation_candidate, evaluate_candidate_inner,
    _pairwise_pearson, train_only_correlation_gate,
    evolve_within_outer_training, fit_selected_outer_model, match_prediction_keys, run,
    synthetic_verification,
)
from quant.models.evaluation import FROZEN_DEVELOPMENT_CUTOFF, create_nested_evaluation
from quant.models.offline_volatility_training import _pipeline


def _bars(n: int = 40) -> pd.DataFrame:
    dates = pd.bdate_range("2021-01-01", periods=n)
    close = 100 * np.exp(np.cumsum(np.sin(np.arange(n)/4)*.002))
    open_ = close * np.exp(np.cos(np.arange(n)/5)*.003)
    return pd.DataFrame({"trade_date": dates, "open": open_,
                         "high": np.maximum(open_, close)*1.003,
                         "low": np.minimum(open_, close)*.997, "close": close})


class Phase192EvolutionTests(unittest.TestCase):
    def test_catalog_is_bounded_and_has_declared_parentage(self):
        catalog = candidate_catalog()
        self.assertEqual(len(catalog), MAX_GENERATIONS*MAX_CANDIDATES_PER_GENERATION)
        for generation in range(1, MAX_GENERATIONS+1):
            rows = [row for row in catalog if row["generation"] == generation]
            self.assertEqual(len(rows), MAX_CANDIDATES_PER_GENERATION)
            self.assertTrue(all(row["parents"] and row["formula"] for row in rows))

    def test_candidate_features_are_repeatable_and_future_invariant(self):
        bars = _bars(50)
        original = build_candidate_features(bars)
        again = build_candidate_features(bars.copy())
        pd.testing.assert_frame_equal(original, again)
        changed = bars.copy()
        changed.loc[30:, ["open", "high", "low", "close"]] *= 1.4
        mutated = build_candidate_features(changed)
        pd.testing.assert_frame_equal(original.iloc[:30], mutated.iloc[:30])
        self.assertTrue(pd.isna(original.loc[0, "downside_gap_sq"]))
        self.assertTrue(original.loc[:3, "downside_body_range_mean5"].isna().all())

    def test_generation_selection_uses_inner_folds_and_rejects_single_fold_wins(self):
        pass_candidate = {"generation": 1, "feature_id": "candidate_a", "coverage": 1.0,
                          "correlation_gate_status": "COMPARABLE",
                          "max_abs_train_correlation": .4, "mean_delta_parent": -.03,
                          "mean_delta_ewma": -.04,
                          "familywise_upper": {"parent": -.001, "ewma": -.002},
                          "fold_deltas": [{"parent": -.02, "ewma": -.03},
                                          {"parent": -.04, "ewma": -.05}]}
        selected = choose_generation_candidate([pass_candidate], generation=1)
        self.assertEqual(selected["decision"], "ADVANCE")
        only_one_fold = {**pass_candidate, "fold_deltas": [
            {"parent": -.02, "ewma": -.03}, {"parent": .01, "ewma": .02}]}
        stopped = choose_generation_candidate([only_one_fold], generation=1)
        self.assertEqual(stopped["decision"], "STOP_NO_FEATURE_SELECTED")

    def test_imputation_fit_is_isolated_to_training_partition(self):
        pipeline = _pipeline("ridge", 1.0, None)
        pipeline.fit(np.array([[1.0], [3.0]]), np.array([0.0, .1]))
        imputer = pipeline.named_steps["simpleimputer"]
        self.assertEqual(float(imputer.statistics_[0]), 2.0)
        # An extreme later validation value is transformed using the frozen train statistic.
        mapped = imputer.transform(np.array([[1_000.0]]))
        self.assertEqual(float(mapped[0, 0]), 1_000.0)

    def test_candidate_and_parent_tuning_are_inner_fold_local(self):
        rng = np.random.default_rng(192)
        x = rng.normal(size=(100, 4))
        candidate = rng.normal(size=100)
        candidate[:3] = np.nan
        y = np.exp(.2*x[:, 0] + rng.normal(0, .1, 100))
        ewma = np.full(100, float(np.median(y)))
        result = evaluate_candidate_inner(
            x, candidate, y, ewma,
            [(list(range(45)), list(range(45, 70))),
             (list(range(70)), list(range(70, 100)))],
            generation=1, feature_id="synthetic_candidate", model_family="ridge",
            horizon=1, bootstrap_replicates=50,
        )
        self.assertEqual(result["scoring_scope"], "outer-training inner folds only")
        self.assertEqual(len(result["configurations"]["candidate"]), 5)
        self.assertEqual(len(result["fold_deltas"]), 2)
        self.assertIn("parent", result["familywise_upper"])
        self.assertIn("ewma", result["familywise_upper"])

    def test_constant_pairs_are_not_encoded_as_perfect_correlation(self):
        rng = np.random.default_rng(1904)
        n = 80
        # Every candidate/parent pair is undefined because the candidate is constant.
        x = rng.normal(size=(n, 2))
        candidate = np.ones(n)
        y = np.exp(rng.normal(0, .1, n))
        result = evaluate_candidate_inner(
            x, candidate, y, np.full(n, float(np.median(y))),
            [(list(range(40)), list(range(40, 60))),
             (list(range(60)), list(range(60, 80)))],
            generation=1, feature_id="constant_candidate", model_family="ridge",
            horizon=1, bootstrap_replicates=20,
        )
        self.assertEqual(result["correlation_gate_status"], "NOT_COMPARABLE")
        self.assertIsNone(result["max_abs_train_correlation"])
        self.assertEqual(result["correlation_pairs_checked"], 0)
        self.assertEqual(result["constant_or_insufficient_correlation_pairs"], 4)
        self.assertEqual(result["evaluation_status"], "SKIPPED_CORRELATION_GATE")
        self.assertEqual(
            choose_generation_candidate([result], generation=1)["decision"],
            "STOP_NO_FEATURE_SELECTED",
        )

    def test_constant_parent_is_excluded_when_other_pairs_are_comparable(self):
        rng = np.random.default_rng(1914)
        n = 80
        x = np.column_stack([np.ones(n), rng.normal(size=n)])
        candidate = rng.normal(size=n)
        y = np.exp(rng.normal(0, .1, n))
        result = evaluate_candidate_inner(
            x, candidate, y, np.full(n, float(np.median(y))),
            [(list(range(40)), list(range(40, 60))),
             (list(range(60)), list(range(60, 80)))],
            generation=1, feature_id="variable_candidate", model_family="ridge",
            horizon=1, bootstrap_replicates=20,
        )
        self.assertEqual(result["correlation_gate_status"], "COMPARABLE")
        self.assertEqual(result["correlation_pairs_checked"], 2)
        self.assertEqual(result["constant_or_insufficient_correlation_pairs"], 2)
        self.assertIsNotNone(result["max_abs_train_correlation"])

    def test_pairwise_pearson_classifies_constants_and_near_constants(self):
        both = _pairwise_pearson(np.ones(4), np.ones(4))
        self.assertEqual(both, {"pearson_r": None, "status": "CONSTANT_OR_NEAR_CONSTANT_BOTH", "n_valid": 4})
        one = _pairwise_pearson(np.ones(4), np.arange(4.0))
        self.assertEqual(one["status"], "CONSTANT_OR_NEAR_CONSTANT_X")
        near = _pairwise_pearson(1.0 + np.arange(4) * np.finfo(float).eps, np.arange(4.0))
        self.assertEqual(near["status"], "CONSTANT_OR_NEAR_CONSTANT_X")

    def test_pairwise_pearson_classifies_no_overlap_and_small_overlap(self):
        no_overlap = _pairwise_pearson([np.nan, np.inf], [1.0, 2.0])
        self.assertEqual(no_overlap, {"pearson_r": None, "status": "NO_OVERLAP", "n_valid": 0})
        small = _pairwise_pearson([1.0, np.nan, 3.0], [1.0, 2.0, 3.0])
        self.assertEqual(small, {"pearson_r": None, "status": "INSUFFICIENT_N", "n_valid": 2})

    def test_pairwise_pearson_masks_nan_and_is_scale_and_overflow_safe(self):
        masked = _pairwise_pearson([0.0, 1.0, np.nan, 3.0], [2.0, 4.0, 8.0, 8.0])
        self.assertEqual(masked["status"], "VALID")
        self.assertEqual(masked["n_valid"], 3)
        self.assertAlmostEqual(masked["pearson_r"], 1.0)

        ordinary = _pairwise_pearson([0.0, 1.0, 2.0, 3.0], [3.0, 2.0, 1.0, 0.0])
        differently_scaled = _pairwise_pearson(
            np.array([0.0, 1.0, 2.0, 3.0]) * 1e300,
            np.array([3.0, 2.0, 1.0, 0.0]) * 1e-300,
        )
        extreme = _pairwise_pearson(
            [1e308, -1e308, 5e307, -5e307],
            [-1e308, 1e308, -5e307, 5e307],
        )
        for result in (ordinary, differently_scaled, extreme):
            self.assertEqual(result["status"], "VALID")
            self.assertAlmostEqual(result["pearson_r"], -1.0)

    def test_pairwise_pearson_accepts_repeated_values_and_is_deterministic(self):
        x = [1.0, 1.0, 2.0, 2.0, 3.0, 3.0]
        y = [2.0, 2.0, 4.0, 4.0, 6.0, 6.0]
        first = _pairwise_pearson(x, y)
        self.assertEqual(first["status"], "VALID")
        self.assertEqual(first, _pairwise_pearson(x, y))
        self.assertAlmostEqual(first["pearson_r"], 1.0)

    def test_selector_uses_strict_absolute_correlation_threshold_and_requires_status(self):
        eligible = {"generation": 1, "feature_id": "threshold", "coverage": 1.0,
                    "correlation_gate_status": "COMPARABLE", "max_abs_train_correlation": np.nextafter(.95, 0.0),
                    "mean_delta_parent": -.03, "mean_delta_ewma": -.04,
                    "familywise_upper": {"parent": -.001, "ewma": -.002},
                    "fold_deltas": [{"parent": -.02, "ewma": -.03}, {"parent": -.04, "ewma": -.05}]}
        self.assertEqual(choose_generation_candidate([eligible], generation=1)["decision"], "ADVANCE")
        for boundary in (.95, -.95):
            blocked = {**eligible, "max_abs_train_correlation": abs(boundary)}
            self.assertEqual(choose_generation_candidate([blocked], generation=1)["decision"],
                             "STOP_NO_FEATURE_SELECTED")
        missing_status = {key: value for key, value in eligible.items() if key != "correlation_gate_status"}
        self.assertEqual(choose_generation_candidate([missing_status], generation=1)["decision"],
                         "STOP_NO_FEATURE_SELECTED")

    def test_train_only_gate_returns_explicit_redundant_status_and_diagnostics(self):
        values = np.linspace(-2.0, 2.0, 30)
        result = train_only_correlation_gate(
            np.column_stack([values, np.ones_like(values)]), values.copy(),
            [(list(range(20)), list(range(20, 25))),
             (list(range(25)), list(range(25, 30)))],
        )
        self.assertEqual(result["correlation_gate_status"], "REDUNDANT")
        self.assertEqual(result["max_abs_train_correlation"], 1.0)
        self.assertEqual(result["correlation_pairs_checked"], 2)
        self.assertEqual(result["correlation_pairs_total"], 4)
        self.assertEqual(result["correlation_pair_coverage"], .5)
        self.assertEqual(result["correlation_pair_status_counts"]["VALID"], 2)
        self.assertEqual(result["correlation_pair_status_counts"]["CONSTANT_OR_NEAR_CONSTANT_X"], 2)
        self.assertEqual(result["max_correlation_attribution"]["inner_fold"], 1)
        self.assertEqual(result["max_correlation_attribution"]["parent_feature_index"], 0)
        self.assertEqual(choose_generation_candidate([{
            "generation": 1, "feature_id": "redundant", **result,
        }], generation=1)["decision"], "STOP_NO_FEATURE_SELECTED")

    def test_train_only_gate_threshold_is_strict_and_sign_invariant(self):
        x = np.array([1.0, -1.0, 0.0, 0.0])
        orthogonal = np.array([0.0, 0.0, 1.0, -1.0])

        def gate_for(r: float) -> dict[str, object]:
            candidate = r*x + np.sqrt(1-r*r)*orthogonal
            return train_only_correlation_gate(
                x[:, None], candidate, [(list(range(4)), [])],
            )

        self.assertEqual(_pairwise_pearson(x, .95*x + np.sqrt(1-.95**2)*orthogonal)["pearson_r"], .95)
        self.assertEqual(gate_for(.95)["correlation_gate_status"], "REDUNDANT")
        self.assertEqual(gate_for(-.95)["correlation_gate_status"], "REDUNDANT")
        self.assertEqual(gate_for(.949)["correlation_gate_status"], "COMPARABLE")

    def test_train_only_gate_ignores_inner_validation_values(self):
        x = np.array([0.0, 1.0, 2.0, 3.0, 50.0, 60.0])[:, None]
        candidate = np.array([1.0, 3.0, 5.0, 7.0, -100.0, 200.0])
        folds = [(list(range(4)), [4, 5])]
        first = train_only_correlation_gate(x, candidate, folds)
        x[4:, 0] = [1e200, -1e200]
        candidate[4:] = [1e-200, 1e-200]
        second = train_only_correlation_gate(x, candidate, folds)
        self.assertEqual(first, second)

    def test_gate_tie_attribution_is_first_inner_fold_then_parent_order(self):
        values = np.linspace(-1.0, 1.0, 80)
        x = np.column_stack([values, values])
        result = evaluate_candidate_inner(
            x, values.copy(), np.exp(values * .1), np.full(80, 1.0),
            [(list(range(40)), list(range(40, 60))),
             (list(range(60)), list(range(60, 80)))],
            generation=1, feature_id="tied_candidate", model_family="ridge",
            horizon=1, bootstrap_replicates=10,
        )
        self.assertEqual(result["max_correlation_attribution"], {
            "inner_fold": 1, "parent_feature_index": 0, "abs_pearson_r": 1.0, "n_valid": 40,
        })

    def test_mixed_valid_and_undefined_pairs_keep_only_finite_values_in_max(self):
        rng = np.random.default_rng(195)
        n = 80
        x = np.column_stack([np.ones(n), rng.normal(size=n), np.full(n, np.nan)])
        candidate = rng.normal(size=n)
        y = np.exp(rng.normal(0, .1, n))
        result = evaluate_candidate_inner(
            x, candidate, y, np.full(n, float(np.median(y))),
            [(list(range(40)), list(range(40, 60))),
             (list(range(60)), list(range(60, 80)))],
            generation=1, feature_id="mixed_candidate", model_family="ridge",
            horizon=1, bootstrap_replicates=10,
        )
        self.assertEqual(result["correlation_gate_status"], "COMPARABLE")
        self.assertEqual(result["correlation_pairs_checked"], 2)
        self.assertEqual(result["constant_or_insufficient_correlation_pairs"], 4)
        self.assertEqual(result["correlation_pair_status_counts"]["VALID"], 2)
        self.assertEqual(result["correlation_pair_coverage"], 2/6)
        self.assertEqual(result["max_abs_train_correlation"], max(
            abs(_pairwise_pearson(x[train, 1], candidate[train])["pearson_r"])
            for train in (np.arange(40), np.arange(60))))
        self.assertEqual(choose_generation_candidate([result], generation=1)["decision"],
                         "STOP_NO_FEATURE_SELECTED")

    def test_outer_generation_selection_never_needs_outer_validation_rows(self):
        rng = np.random.default_rng(1942)
        n = 150
        x = rng.normal(size=(n, 4))
        target = np.exp(.2*x[:, 0] + rng.normal(0, .15, n))
        ewma = np.full(n, float(np.median(target)))
        candidates = {f"g1_{i}": rng.normal(size=n) for i in range(3)}
        result = evolve_within_outer_training(
            x[:140], target[:140], ewma[:140], {key: value[:140] for key, value in candidates.items()},
            [(list(range(50)), list(range(50, 95))),
             (list(range(95)), list(range(95, 140)))],
            horizon=1, bootstrap_replicates=20,
        )
        self.assertEqual(result["selection_scope"], "outer training partition inner folds only")
        self.assertLessEqual(len(result["selected_feature_ids"]), MAX_GENERATIONS)
        # Only the final, frozen inner-selected procedure can consume outer validation rows.
        if result["model_family"] is not None:
            prediction = fit_selected_outer_model(
                result["final_training_matrix"], target[:140],
                np.column_stack([x[140:], *[candidates[key][140:] for key in result["selected_feature_ids"]]]),
                result["model_family"], result["selected_model_configuration"])
            self.assertEqual(prediction.shape, (10,))
            self.assertTrue(np.isfinite(prediction).all())

    def test_exact_key_join_discards_unmatched_and_rejects_target_mismatch(self):
        base = pd.DataFrame({"horizon": [1, 1], "fold": [1, 1], "origin": ["a", "b"],
                             "target_end": ["b", "c"], "actual": [.01, .02], "forecast": [.1, .2]})
        candidate = base.copy()
        parent = base.iloc[:1].copy()
        ewma = base.assign(forecast=[.3, .4])
        matched = match_prediction_keys(candidate, parent, ewma)
        self.assertEqual(matched.origin.tolist(), ["a"])
        bad = ewma.copy(); bad.loc[0, "actual"] = .99
        with self.assertRaises(ValueError):
            match_prediction_keys(candidate, parent, bad)

    def test_purge_uses_overlapping_label_intervals(self):
        dates = pd.date_range("2020-01-01", periods=250, tz="UTC")
        ends = dates + pd.Timedelta(days=5)
        folds = create_nested_evaluation(
            dates, dates, ends, horizon=5, development_cutoff=FROZEN_DEVELOPMENT_CUTOFF,
            minimums={"outer_train": 50, "outer_eval": 20, "inner_train": 25, "inner_eval": 10})
        for outer in folds.outer_folds:
            eval_start = dates[min(outer.evaluation_indices)]
            self.assertTrue(all(ends[index] < eval_start for index in outer.train_indices))

    def test_end_to_end_verifier_and_source_gate_are_fail_closed(self):
        self.assertEqual(synthetic_verification()["fixture_label"], "SYNTHETIC_TEST")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mission = root/"EDA_MISSION.md"
            mission.write_text("TradingView XAUUSD permission unresolved.\n")
            out = root/"run"
            with patch("quant.data.warehouse.load_market_prices", side_effect=AssertionError("warehouse rows must not load")):
                result = run(run_dir=out)
            self.assertEqual(result["status"], "EMPIRICAL_TUNING_BLOCKED_SOURCE_USE")
            self.assertFalse(result["warehouse_observations_loaded"])
            ledger = json.loads((out/"candidate_generation_ledger.json").read_text())
            self.assertEqual(len(ledger), 9)
            self.assertTrue(all(row["status"] == "NOT_RUN_SOURCE_GATE" for row in ledger))
            summary = json.loads((out/"run_summary.json").read_text())
            self.assertFalse(summary["synthetic_market_metrics_reported"])


if __name__ == "__main__":
    unittest.main()
