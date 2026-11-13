import unittest

from quant.eda.features.benchmark.eligibility import EligibilityEvidence, evaluate_eligibility
from quant.eda.features.benchmark.specification import benchmark_specification, protocol_by_id
from quant.eda.features.benchmark.validation import make_chronological_split, validate_specification


class BenchmarkSpecificationTests(unittest.TestCase):
    def test_specification_is_json_ready_and_explicitly_not_executed(self):
        spec = benchmark_specification()
        validate_specification(spec)
        self.assertEqual(spec["status"], "BENCHMARK_SPECIFIED")
        self.assertFalse(spec["evaluation_statuses"]["PREDICTIVE_EVALUATION_ELIGIBLE"])
        self.assertFalse(spec["evaluation_statuses"]["PREDICTIVE_EVALUATION_COMPLETED"])
        self.assertTrue(all(p["horizons_native_rows"] for p in spec["candidate_protocols"]))
        self.assertEqual(protocol_by_id("market_forward_log_return")["target_kind"], "CONTINUOUS")
        with self.assertRaises(KeyError):
            protocol_by_id("missing")

    def test_spec_rejects_claim_of_empirical_execution(self):
        spec = benchmark_specification()
        spec["evaluation_completed"] = True
        with self.assertRaisesRegex(ValueError, "cannot claim completed"):
            validate_specification(spec)


class ChronologicalSplitTests(unittest.TestCase):
    def test_split_is_ordered_contiguous_and_purges_overlapping_horizons(self):
        split = make_chronological_split(100, target_horizon_rows=5, embargo_rows=2)
        self.assertEqual(split.train, tuple(range(0, 55)))
        self.assertEqual(split.validation, tuple(range(60, 75)))
        self.assertEqual(split.test, tuple(range(80, 100)))
        self.assertEqual(split.embargoed, ())
        self.assertEqual(split.purged, (55, 56, 57, 58, 59, 75, 76, 77, 78, 79))
        self.assertFalse(set(split.train) & set(split.validation))
        self.assertFalse(set(split.validation) & set(split.test))
        self.assertEqual(split.to_dict()["status"], "PROTOCOL_BOUNDARIES_ONLY; NO_TARGETS_OR_MODELS_COMPUTED")

    def test_larger_embargo_extends_total_gap_without_double_counting(self):
        split = make_chronological_split(100, target_horizon_rows=2, embargo_rows=5)
        self.assertEqual(split.train[-1], 57)
        self.assertEqual(split.validation[0], 63)
        self.assertEqual(split.validation[-1], 77)
        self.assertEqual(split.test[0], 83)
        self.assertEqual(split.embargoed, (60, 61, 62, 80, 81, 82))
        self.assertEqual(split.boundaries["effective_boundary_gap_rows"], 5)

    def test_split_rejects_invalid_horizons_and_fractions(self):
        with self.assertRaisesRegex(ValueError, "positive integer"):
            make_chronological_split(100, target_horizon_rows=0)
        with self.assertRaisesRegex(ValueError, "fractions"):
            make_chronological_split(100, target_horizon_rows=1, train_fraction=.8, validation_fraction=.3)


class EligibilityTests(unittest.TestCase):
    def test_missing_authorization_and_pit_evidence_fail_closed(self):
        evidence = EligibilityEvidence(
            dataset_id="public.market_prices",
            feature_engineering_verified=True,
            source_lineage_verified=True,
            dataset_authorized=True,
            authorization_by_operation={"descriptive_feature_engineering": True},
        )
        descriptive = evaluate_eligibility(evidence, operation="descriptive_feature_engineering")
        target = evaluate_eligibility(evidence, operation="target_generation")
        self.assertEqual(descriptive["status"], "ELIGIBLE")
        self.assertEqual(target["status"], "INELIGIBLE")
        self.assertEqual(target["gates"]["G3_historical_pit_verified"]["status"], "UNKNOWN")
        self.assertEqual(target["gates"]["G4_dataset_and_operation_authorized"]["status"], "UNKNOWN")

    def test_previously_exposed_test_period_fails_integrity_gate(self):
        evidence = EligibilityEvidence(
            dataset_id="public.market_prices",
            feature_engineering_verified=True,
            source_lineage_verified=True,
            historical_pit_verified=True,
            dataset_authorized=True,
            authorization_by_operation={"model_execution": True},
            target_construction_eligible=True,
            evaluation_interval_integrity_verified=True,
            evaluation_interval_previously_exposed=True,
            model_execution_eligible=True,
        )
        result = evaluate_eligibility(evidence, operation="model_execution")
        self.assertEqual(result["status"], "INELIGIBLE")
        self.assertEqual(result["gates"]["G6_evaluation_interval_integrity_verified"]["status"], "FAIL")
        self.assertEqual(result["gates"]["G7_model_execution_eligible"]["status"], "PASS")

    def test_eligibility_is_operation_scoped(self):
        evidence = EligibilityEvidence(
            dataset_id="public.market_prices",
            feature_engineering_verified=True,
            source_lineage_verified=True,
            dataset_authorized=True,
            authorization_by_operation={"descriptive_feature_engineering": True},
        )
        with self.assertRaisesRegex(ValueError, "unsupported research operation"):
            evaluate_eligibility(evidence, operation="all_research")
        result = evaluate_eligibility(evidence, operation="descriptive_feature_engineering")
        self.assertEqual(result["eligibility_state"], "DESCRIPTIVE_OPERATION_ELIGIBLE")
        self.assertEqual(result["gates"]["G3_historical_pit_verified"]["status"], "UNKNOWN")
        self.assertEqual(result["gates"]["G5_target_construction_eligible"]["status"], "NOT_APPLICABLE")

    def test_explicitly_denied_target_authorization_fails_g4(self):
        evidence = EligibilityEvidence(
            dataset_id="public.market_prices",
            dataset_authorized=True,
            feature_engineering_verified=True,
            source_lineage_verified=True,
            historical_pit_verified=True,
            authorization_by_operation={"target_generation": False},
            target_construction_eligible=True,
            evaluation_interval_integrity_verified=True,
        )
        result = evaluate_eligibility(evidence, operation="target_generation")
        self.assertEqual(result["gates"]["G4_dataset_and_operation_authorized"]["status"], "FAIL")
        self.assertEqual(result["gates"]["G4a_dataset_authorized"]["status"], "PASS")
        self.assertEqual(result["gates"]["G4b_operation_authorized"]["status"], "FAIL")
        self.assertEqual(result["status"], "INELIGIBLE")


if __name__ == "__main__":
    unittest.main()
