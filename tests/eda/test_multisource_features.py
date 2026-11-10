from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from quant.eda.multisource_alignment import build_market_lag_scenarios
from quant.eda.multisource_features import build_vix_gold_volatility_interactions


class VixGoldVolatilityInteractionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dates = pd.date_range("2024-01-01", periods=100, freq="D").strftime("%Y-%m-%d").tolist()
        self.gold = pd.DataFrame(
            {"close": 2000 * np.exp(np.cumsum(np.sin(np.arange(100) / 6) * 0.001 + 0.0002))},
            index=pd.RangeIndex(100),
        )
        self.vix_close = 20 + np.cumsum(np.cos(np.arange(100) / 5) * 0.08 + 0.01)
        self.scenarios = build_market_lag_scenarios(
            self.dates, self.dates, self.vix_close, source_id="^VIX", lags=(1, 2, 3)
        )
        self.provenance = {
            "gold": {"path": "src/quant/data/cleaned/cleaned_market_prices.csv", "sha256": "a" * 64},
            "vix": {"path": "src/quant/data/cleaned/cleaned_market_prices.csv", "sha256": "b" * 64},
        }

    def _build(self, scenarios=None):
        return build_vix_gold_volatility_interactions(
            self.gold, self.scenarios if scenarios is None else scenarios,
            decision_dates=self.dates, source_provenance=self.provenance, seed=17,
        )

    def test_generates_three_deterministic_dimensionless_interactions_with_source_lineage(self) -> None:
        first, second = self._build(), self._build()

        self.assertEqual(len(first.candidate_specs), 3)
        self.assertEqual([s.feature_id for s in first.candidate_specs], [s.feature_id for s in second.candidate_specs])
        self.assertEqual(len(set(s.feature_id for s in first.candidate_specs)), 3)
        self.assertEqual(len(first.attempt_ledger), 3)
        for lag, spec in zip((1, 2, 3), first.candidate_specs):
            self.assertEqual(spec.formula, f"vix_log_return_lag_{lag} * realized_volatility_20")
            self.assertEqual(spec.operation, "interaction_product")
            self.assertEqual(spec.parent_ids, (f"vix_log_return_lag_{lag}", "realized_volatility_20"))
            self.assertEqual(spec.units, "dimensionless")
            self.assertEqual(spec.known_at_status, "ASSUMED")
            self.assertEqual(spec.target_applicability, ("forward_log_return", "forward_realized_volatility"))
            self.assertEqual(spec.feature_family, "conditional_volatility_transmission")
            self.assertIn(f"source_native_lag={lag}", spec.lineage)
            self.assertIn(f"source_path={self.provenance['vix']['path']}", spec.lineage)
            self.assertIn(f"source_sha256={self.provenance['vix']['sha256']}", spec.lineage)
            self.assertIn(f"source_path={self.provenance['gold']['path']}", spec.lineage)
            self.assertIn("actual_available_at=UNKNOWN", spec.lineage)
            self.assertNotEqual(spec.pit_status, "VERIFIED_PIT")
        self.assertTrue(all(row["status"] == "PROPOSED" for row in first.attempt_ledger))
        self.assertEqual(list(first.features.columns), [s.feature_id for s in first.candidate_specs])

    def test_preserves_gold_warmup_and_unavailable_vix_rows_without_filling(self) -> None:
        scenarios = {lag: frame.copy() for lag, frame in self.scenarios.items()}
        scenarios[2].loc[20, "source_log_return"] = np.nan
        scenarios[2].loc[20, "availability_status"] = "MISSING_STALE"
        result = self._build(scenarios)

        lag1, lag2, lag3 = [spec.feature_id for spec in result.candidate_specs]
        self.assertTrue(result.features[lag1].iloc[:20].isna().all())
        self.assertTrue(pd.isna(result.features.loc[20, lag2]))
        self.assertTrue(result.features[lag2].iloc[21:].notna().any())
        self.assertFalse(np.isinf(result.features.to_numpy(dtype=float)).any())

    def test_future_vix_perturbation_cannot_change_earlier_feature_rows(self) -> None:
        before = self._build()
        changed = {lag: frame.copy() for lag, frame in self.scenarios.items()}
        for frame in changed.values():
            frame.loc[80:, "source_log_return"] = 10.0
        after = self._build(changed)

        pd.testing.assert_frame_equal(before.features.iloc[:80], after.features.iloc[:80])

    def test_missing_lag_scenario_is_rejected_and_recorded(self) -> None:
        result = self._build({1: self.scenarios[1], 3: self.scenarios[3]})

        self.assertEqual(len(result.attempt_ledger), 3)
        rejected = [row for row in result.attempt_ledger if row["status"] == "REJECTED"]
        self.assertEqual(len(rejected), 1)
        self.assertIn("missing_lag_scenario", rejected[0]["reasons"])
        self.assertEqual(len(result.features.columns), 2)
        self.assertEqual(len(result.candidate_specs), 3)

    def test_rejects_non_strict_prior_scenario_and_invalid_provenance(self) -> None:
        scenarios = {lag: frame.copy() for lag, frame in self.scenarios.items()}
        scenarios[1].loc[5, "source_observation_date"] = scenarios[1].loc[5, "decision_date"]
        with self.assertRaisesRegex(ValueError, "strictly prior"):
            self._build(scenarios)

        bad_provenance = dict(self.provenance)
        bad_provenance["vix"] = {"path": "vix.csv", "sha256": "not-a-sha"}
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            build_vix_gold_volatility_interactions(
                self.gold, self.scenarios, decision_dates=self.dates,
                source_provenance=bad_provenance, seed=17,
            )

    def test_rejects_missing_source_observation_date_for_matched_return(self) -> None:
        scenarios = {lag: frame.copy() for lag, frame in self.scenarios.items()}
        scenarios[1].loc[5, "source_observation_date"] = None

        with self.assertRaisesRegex(ValueError, "matched VIX source observation dates"):
            self._build(scenarios)

    def test_rejects_malformed_matched_source_return(self) -> None:
        scenarios = {lag: frame.copy() for lag, frame in self.scenarios.items()}
        scenarios[1]["source_log_return"] = scenarios[1]["source_log_return"].astype(object)
        scenarios[1].loc[5, "source_log_return"] = "not-a-number"

        with self.assertRaisesRegex(ValueError, "matched VIX source returns must be finite numeric values"):
            self._build(scenarios)


if __name__ == "__main__":
    unittest.main()
