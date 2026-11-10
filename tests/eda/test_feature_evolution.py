import unittest
from dataclasses import replace

import numpy as np
import pandas as pd

from quant.eda.feature_evolution import (
    FeatureEvolution,
    materialize_candidates,
    registry_seed_specs,
)


class FeatureEvolutionTests(unittest.TestCase):
    def setUp(self):
        self.seeds = registry_seed_specs()

    def test_candidate_ids_and_ledgers_are_deterministic(self):
        def generate():
            engine = FeatureEvolution(seed=19, seeds=self.seeds)
            attempt = engine.propose(
                generation=1,
                operation="normalized_momentum",
                parent_ids=(),
                parameters={"momentum_horizon": 5, "volatility_window": 20},
            )
            return attempt, engine.ledger()

        first, first_ledger = generate()
        second, second_ledger = generate()
        self.assertEqual(first.feature_id, second.feature_id)
        self.assertEqual(first_ledger, second_ledger)
        self.assertEqual(first.status, "PROPOSED")
        self.assertEqual(first.specification["known_at_status"], "ASSUMED")
        self.assertEqual(first.specification["pit_status"], "UNVERIFIED_SOURCE_AVAILABILITY")

    def test_candidate_budget_is_hard_and_rejections_are_archived(self):
        engine = FeatureEvolution(seed=19, seeds=self.seeds, max_candidates=1)
        rejected = engine.propose(generation=1, operation="unsupported", parent_ids=("log_return_1",))
        self.assertEqual(rejected.status, "REJECTED")
        self.assertIn("unsupported_operator", rejected.reasons)
        self.assertEqual(len(engine.ledger()), 1)
        with self.assertRaisesRegex(RuntimeError, "budget exhausted"):
            engine.propose(generation=1, operation="unsupported", parent_ids=("log_return_1",))
        self.assertEqual(len(engine.ledger()), 1)

    def test_future_dated_parent_dependency_is_rejected(self):
        future_seed = replace(
            self.seeds["log_return_1"],
            feature_id="future_return",
            dependency_offsets=(0, 1),
            lineage=("close",),
        )
        engine = FeatureEvolution(seeds={"future_return": future_seed})
        attempt = engine.propose(
            generation=1,
            operation="interaction_product",
            parent_ids=("future_return", "future_return"),
            interaction_family="future_control",
        )
        self.assertEqual(attempt.status, "REJECTED")
        self.assertIn("future_dated_parent_dependency", attempt.reasons)

    def test_exact_duplicate_is_rejected_and_retained_in_ledger(self):
        engine = FeatureEvolution(seed=19, seeds=self.seeds)
        first = engine.propose(
            generation=1,
            operation="normalized_momentum",
            parent_ids=(),
            parameters={"momentum_horizon": 5, "volatility_window": 20},
        )
        duplicate = engine.propose(
            generation=1,
            operation="normalized_momentum",
            parent_ids=(),
            parameters={"momentum_horizon": 5, "volatility_window": 20},
        )
        self.assertEqual(first.status, "PROPOSED")
        self.assertEqual(duplicate.status, "REJECTED")
        self.assertIn("duplicate_definition", duplicate.reasons)
        self.assertEqual(len(engine.ledger()), 2)

    def test_interaction_family_budget_is_enforced(self):
        engine = FeatureEvolution(seeds=self.seeds, max_interaction_families=1)
        first = engine.propose(
            generation=1,
            operation="interaction_product",
            parent_ids=("sma_gap_20", "volatility_regime_ratio_20_60"),
            interaction_family="trend_x_volatility",
        )
        second = engine.propose(
            generation=1,
            operation="interaction_product",
            parent_ids=("drawdown_20", "return_zscore_20"),
            interaction_family="drawdown_x_shock",
        )
        self.assertEqual(first.status, "PROPOSED")
        self.assertEqual(second.status, "REJECTED")
        self.assertIn("interaction_family_budget_exhausted", second.reasons)

    def test_generated_feature_cannot_escalate_verified_parent_status(self):
        seeds = dict(self.seeds)
        seeds["drawdown_20"] = replace(
            seeds["drawdown_20"], pit_status="VERIFIED_PIT", known_at_status="VERIFIED"
        )
        engine = FeatureEvolution(seeds=seeds)
        attempt = engine.compose_interaction(
            generation=1, left_parent="drawdown_20",
            right_parent="volatility_regime_ratio_20_60",
            family="status_escalation_control", rationale="Regression control.",
        )
        self.assertEqual(attempt.status, "PROPOSED")
        self.assertEqual(attempt.specification["pit_status"], "UNVERIFIED_SOURCE_AVAILABILITY")
        self.assertEqual(attempt.specification["known_at_status"], "ASSUMED")
        self.assertTrue(attempt.specification["research_only"])

    def test_zero_denominator_is_nan_and_never_infinite(self):
        engine = FeatureEvolution(seeds=self.seeds)
        attempt = engine.propose(
            generation=1,
            operation="normalized_momentum",
            parent_ids=(),
            parameters={"momentum_horizon": 5, "volatility_window": 20},
        )
        bars = pd.DataFrame({"close": np.full(100, 1800.0)}, index=pd.RangeIndex(100))
        candidate = engine.archive[attempt.feature_id]
        generated = materialize_candidates(bars, [candidate])[attempt.feature_id]
        self.assertTrue(generated.isna().all())
        self.assertFalse(np.isinf(generated.to_numpy()).any())

    def test_robust_shock_preserves_warmup_and_guards_zero_mad(self):
        engine = FeatureEvolution(seeds=self.seeds)
        attempt = engine.propose(
            generation=1,
            operation="robust_shock",
            parent_ids=("log_return_1",),
            parameters={"window": 20},
        )
        bars = pd.DataFrame({"close": np.full(100, 1800.0)}, index=pd.RangeIndex(100))
        generated = materialize_candidates(bars, [engine.archive[attempt.feature_id]])[attempt.feature_id]
        self.assertTrue(generated.isna().all())
        self.assertFalse(np.isinf(generated.to_numpy()).any())

    def test_normalized_momentum_supported_windows_have_exact_offsets(self):
        expected = {
            (5, 20): -20,
            (10, 40): -40,
            (20, 60): -60,
        }
        engine = FeatureEvolution(seeds=self.seeds)
        for (momentum_horizon, volatility_window), earliest_offset in expected.items():
            attempt = engine.mutate_normalized_momentum(
                generation=1, momentum_horizon=momentum_horizon,
                volatility_window=volatility_window,
            )
            self.assertEqual(attempt.status, "PROPOSED")
            spec = engine.archive[attempt.feature_id]
            self.assertEqual(spec.parent_ids, ())
            self.assertEqual(spec.source_columns, ("close",))
            self.assertEqual(spec.lineage, ("close",))
            self.assertEqual(spec.dependency_offsets, tuple(range(earliest_offset, 1)))
            self.assertEqual(spec.minimum_observations, -earliest_offset + 1)
            self.assertEqual(spec.feature_type, "numeric")
            self.assertEqual(spec.evaluation_permission, "UNVERIFIED_EXPLORATORY_REAL_ONLY; source availability assumed.")
            self.assertIn("O(n", spec.computation_cost_estimate)

    def test_robust_shock_uses_prior_window_only(self):
        engine = FeatureEvolution(seeds=self.seeds)
        attempt = engine.mutate_robust_shock(generation=1, window=5)
        # The five returns before the shock are symmetric around zero. The
        # current shock must not alter either the median or MAD denominator.
        returns = np.array([0.0, -0.02, -0.01, 0.0, 0.01, 0.02, 0.10, 0.0])
        close = 100.0 * np.exp(np.cumsum(returns))
        bars = pd.DataFrame({"close": close}, index=pd.RangeIndex(len(close)))
        spec = engine.archive[attempt.feature_id]
        generated = materialize_candidates(bars, [spec])[attempt.feature_id]
        expected_mad = np.median(np.abs(returns[1:6] - np.median(returns[1:6])))
        expected = (returns[6] - np.median(returns[1:6])) / (1.4826 * expected_mad)
        self.assertAlmostEqual(generated.iloc[6], expected)
        self.assertEqual(spec.dependency_offsets, tuple(range(-6, 1)))

    def test_feature_values_are_invariant_to_future_close_perturbations(self):
        rng = np.random.default_rng(91)
        returns = rng.normal(0.0, 0.01, 120)
        bars = pd.DataFrame({"close": 100.0 * np.exp(np.cumsum(returns))})
        changed = bars.copy()
        changed.loc[90:, "close"] *= 3.0
        engine = FeatureEvolution(seeds=self.seeds)
        normalized = engine.mutate_normalized_momentum(
            generation=1, momentum_horizon=5, volatility_window=20)
        robust = engine.mutate_robust_shock(generation=1, window=20)
        candidates = [engine.archive[normalized.feature_id], engine.archive[robust.feature_id]]
        left = materialize_candidates(bars, candidates)
        right = materialize_candidates(changed, candidates)
        pd.testing.assert_frame_equal(left.iloc[:90], right.iloc[:90])

    def test_generation_and_invalid_parameter_guards(self):
        engine = FeatureEvolution(seeds=self.seeds)
        invalid = engine.propose(
            generation=4,
            operation="robust_shock",
            parent_ids=("log_return_1",),
            parameters={"window": 4},
        )
        self.assertEqual(invalid.status, "REJECTED")
        self.assertIn("generation_out_of_budget", invalid.reasons)
        self.assertIn("invalid_robust_shock_parameters", invalid.reasons)

        unsupported = engine.propose(
            generation=1,
            operation="normalized_momentum",
            parent_ids=(),
            parameters={"momentum_horizon": 7, "volatility_window": 20},
        )
        self.assertEqual(unsupported.status, "REJECTED")
        self.assertIn("unsupported_normalized_momentum_windows", unsupported.reasons)

        bad_epsilon = engine.propose(
            generation=1,
            operation="normalized_momentum",
            parent_ids=(),
            parameters={"momentum_horizon": 5, "volatility_window": 20, "epsilon": 0.0},
        )
        self.assertEqual(bad_epsilon.status, "REJECTED")
        self.assertIn("requires_positive_epsilon", bad_epsilon.reasons)


if __name__ == "__main__":
    unittest.main()
