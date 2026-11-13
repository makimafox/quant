from __future__ import annotations

import unittest
from datetime import datetime, timezone

from quant.eda.features.benchmark.research_modes import (
    ResearchMode,
    _prospective_row_temporal_order_valid,
    evaluate_research_mode,
)


class ResearchModeTests(unittest.TestCase):
    def test_descriptive_allows_unknown_pit_with_explicit_descriptive_rights(self):
        result = evaluate_research_mode(ResearchMode(
            mode="DESCRIPTIVE", dataset_id="internal.market", intended_operation="feature_engineering",
            authorization_evidence={"feature_engineering": "AUTHORIZED", "descriptive_research": "AUTHORIZED"},
            pit_evidence="UNKNOWN", output_claim_level="DESCRIPTIVE_ONLY",
        ))
        self.assertTrue(result["eligible"])
        self.assertIn("real-world availability", " ".join(result["limitations"]))

    def test_unknown_descriptive_rights_block(self):
        result = evaluate_research_mode(ResearchMode(
            mode="DESCRIPTIVE", dataset_id="internal.market", intended_operation="feature_engineering",
            authorization_evidence={"feature_engineering": "AUTHORIZED"},
        ))
        self.assertEqual(result["status"], "BLOCKED_RIGHTS")

    def test_retro_ml_requires_all_operation_permissions(self):
        result = evaluate_research_mode(ResearchMode(
            mode="RETROSPECTIVE_EXPLORATORY", dataset_id="internal.market", intended_operation="exploratory_ml",
            authorization_evidence={"exploratory_ml": "AUTHORIZED", "target_generation": "AUTHORIZED",
                                   "model_training": "AUTHORIZED", "model_evaluation": "UNVERIFIED"},
            pit_evidence="UNKNOWN", output_claim_level="EXPLORATORY_MODEL_RESULT",
        ))
        self.assertFalse(result["eligible"])
        self.assertEqual(result["status"], "BLOCKED_RIGHTS")
        self.assertIn("model_evaluation authorization is UNVERIFIED.", result["reasons"])

    def test_retro_mode_allows_unknown_pit_and_exposed_interval_with_assumptions(self):
        result = evaluate_research_mode(ResearchMode(
            mode="RETROSPECTIVE_EXPLORATORY", dataset_id="fixture.market", intended_operation="model_execution",
            authorization_evidence={"model_execution": "AUTHORIZED", "target_generation": "AUTHORIZED",
                                   "model_training": "AUTHORIZED", "model_evaluation": "AUTHORIZED"},
            pit_evidence="UNKNOWN", output_claim_level="EXPLORATORY_MODEL_RESULT",
            evaluation_protocol={"availability_assumptions": {"publication": "Unknown as-of availability."},
                                 "evaluation_interval_integrity": "EXPOSED"},
        ))
        self.assertTrue(result["eligible"])
        self.assertIn("not unbiased historical backtests", " ".join(result["limitations"]))

    def test_retro_mode_requires_explicit_availability_assumptions_and_exposure(self):
        base = dict(mode="RETROSPECTIVE_EXPLORATORY", dataset_id="fixture.market", intended_operation="exploratory_ml",
                    authorization_evidence={"exploratory_ml": "AUTHORIZED", "target_generation": "AUTHORIZED",
                                            "model_training": "AUTHORIZED", "model_evaluation": "AUTHORIZED"},
                    pit_evidence="UNKNOWN", output_claim_level="EXPLORATORY_MODEL_RESULT")
        result = evaluate_research_mode(ResearchMode(**base))
        self.assertFalse(result["eligible"])
        self.assertIn("availability_assumptions", result["reasons"][0])

    def test_prohibited_ml_is_blocked(self):
        result = evaluate_research_mode(ResearchMode(
            mode="RETROSPECTIVE_EXPLORATORY", dataset_id="internal.market", intended_operation="model_training",
            authorization_evidence={"model_training": "PROHIBITED", "target_generation": "AUTHORIZED",
                                   "model_evaluation": "AUTHORIZED"},
            output_claim_level="EXPLORATORY_MODEL_RESULT",
        ))
        self.assertFalse(result["eligible"])

    def test_historical_pit_mode_requires_verified_pit(self):
        result = evaluate_research_mode(ResearchMode(
            mode="HISTORICAL_PIT_VALID", dataset_id="internal.market", intended_operation="historical_backtest",
            authorization_evidence={"historical_backtest": "AUTHORIZED", "target_generation": "AUTHORIZED",
                                   "model_training": "AUTHORIZED", "model_evaluation": "AUTHORIZED"},
            pit_evidence="PARTIAL", output_claim_level="HISTORICAL_PIT_VALID_RESULT",
            evaluation_protocol={"target_valid": True, "evaluation_interval_integrity": "VERIFIED_UNEXPOSED"},
        ))
        self.assertFalse(result["eligible"])
        self.assertIn("VERIFIED is required", result["reasons"][0])

    def test_exposed_interval_blocks_historical_claim(self):
        result = evaluate_research_mode(ResearchMode(
            mode="HISTORICAL_PIT_VALID", dataset_id="internal.market", intended_operation="historical_backtest",
            authorization_evidence={"historical_backtest": "AUTHORIZED", "target_generation": "AUTHORIZED",
                                   "model_training": "AUTHORIZED", "model_evaluation": "AUTHORIZED"},
            pit_evidence="VERIFIED", output_claim_level="HISTORICAL_PIT_VALID_RESULT",
            evaluation_protocol={"target_valid": True, "evaluation_interval_integrity": "EXPOSED"},
        ))
        self.assertFalse(result["eligible"])

    def test_mode_cannot_promote_claim(self):
        result = evaluate_research_mode(ResearchMode(
            mode="DESCRIPTIVE", dataset_id="internal.market", intended_operation="feature_engineering",
            authorization_evidence={"feature_engineering": "AUTHORIZED", "descriptive_research": "AUTHORIZED"},
            output_claim_level="HISTORICAL_PIT_VALID_RESULT",
        ))
        self.assertFalse(result["eligible"])

    def test_descriptive_mode_cannot_run_model_operation_even_with_descriptive_claim(self):
        result = evaluate_research_mode(ResearchMode(
            mode="DESCRIPTIVE", dataset_id="internal.market", intended_operation="model_execution",
            authorization_evidence={"model_execution": "AUTHORIZED", "descriptive_research": "AUTHORIZED"},
            output_claim_level="DESCRIPTIVE_ONLY",
        ))
        self.assertFalse(result["eligible"])
        self.assertIn("cannot perform operation", result["reasons"][0])

    def test_prospective_requires_frozen_preregistered_audited_future_data(self):
        base = dict(mode="PROSPECTIVE_VALIDATION", dataset_id="internal.market", intended_operation="prospective_validation",
                    authorization_evidence={"prospective_validation": "AUTHORIZED", "target_generation": "AUTHORIZED",
                                            "model_training": "AUTHORIZED", "model_evaluation": "AUTHORIZED"},
                    pit_evidence="VERIFIED", output_claim_level="PROSPECTIVE_VALIDATED_RESULT",
                    evaluation_protocol={"target_valid": True, "evaluation_interval_integrity": "VERIFIED_UNEXPOSED",
                                         "preregistered_hypothesis": True, "features_frozen": True,
                                         "evaluation_frozen": True, "independent_audit": True,
                                         "source_availability_capture_verified": True,
                                         "eligible_future_observations": True,
                                         "protocol_id": "frozen-v1", "protocol_sha256": "a" * 64})
        result = evaluate_research_mode(ResearchMode(**base))
        self.assertFalse(result["eligible"])
        self.assertEqual(result["status"], "PROTOCOL_ONLY")
        self.assertIn("hash-verified prospective evidence manifest", result["reasons"][0])

    def test_research_mode_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError, "unsupported research mode"):
            evaluate_research_mode(ResearchMode(
                mode="RETROSPECTIVE_ML", dataset_id="internal.market", intended_operation="exploratory_ml"))

    def test_prospective_outcome_must_mature_after_prediction_cutoff(self):
        cutoff = datetime(2025, 1, 2, tzinfo=timezone.utc)
        before = datetime(2025, 1, 1, tzinfo=timezone.utc)
        after = datetime(2025, 1, 3, tzinfo=timezone.utc)
        self.assertTrue(_prospective_row_temporal_order_valid(
            before, before, before, before, cutoff, after))
        self.assertFalse(_prospective_row_temporal_order_valid(
            before, before, before, before, cutoff, cutoff))


if __name__ == "__main__":
    unittest.main()
