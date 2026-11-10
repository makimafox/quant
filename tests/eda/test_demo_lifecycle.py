import json
import tempfile
import unittest
from pathlib import Path

from quant.eda.demo import run_engineering_demo


class DemoLifecycleTests(unittest.TestCase):
    def test_complete_demo_is_timestamped_checksummed_and_not_validated(self):
        with tempfile.TemporaryDirectory() as directory:
            first = run_engineering_demo(Path(directory) / "runs", rows=160, seed=7)
            second = run_engineering_demo(Path(directory) / "runs", rows=160, seed=7)
            self.assertNotEqual(first["run_dir"], second["run_dir"])
            self.assertEqual(first["warning"], "NOT VALIDATED / NOT FOR TRADING")
            run_dir = Path(first["run_dir"])
            manifest = json.loads((run_dir / "manifest.json").read_text())
            self.assertEqual(manifest["research_classification"], "SYNTHETIC_TEST")
            self.assertEqual(first["research_classification"], "SYNTHETIC_TEST")
            self.assertIn("synthetic_diagnostics.png", manifest["artifacts"])
            self.assertIn("feature_readiness.json", manifest["artifacts"])
            self.assertIn("nested_ridge_model/parameter_selection.json", manifest["artifacts"])
            self.assertIn("model_comparisons.json", manifest["artifacts"])
            comparisons = json.loads((run_dir / "model_comparisons.json").read_text())
            self.assertEqual(comparisons["status"], "ILLUSTRATIVE_SYNTHETIC_EVALUATION_COMPARISON")
            self.assertEqual(comparisons["research_classification"], "SYNTHETIC_TEST")
            self.assertEqual(len(comparisons["comparisons"]), 4)
            self.assertEqual({item["baseline_model"] for item in comparisons["comparisons"]},
                             {"zero_return", "persistence"})
            self.assertTrue(all(item["evaluation_rows"] > 0 for item in comparisons["comparisons"]))
            self.assertEqual(first["model_comparisons"], comparisons)
            source_audit = json.loads((run_dir / "source_pit_audit.json").read_text())
            self.assertEqual(source_audit["research_classification"], "SYNTHETIC_TEST")
            self.assertEqual(source_audit["pit_status"], "BLOCKED")
            self.assertEqual(source_audit["acquisition_audit"]["status"], "BLOCKED")
            self.assertEqual(source_audit["feature_readiness_status"], "BLOCKED")
            self.assertEqual(source_audit["feature_readiness_blocked_count"], 14)
            feature_readiness = json.loads((run_dir / "feature_readiness.json").read_text())
            self.assertEqual(feature_readiness["source_audit_status"], "BLOCKED")
            self.assertEqual(len(feature_readiness["selected_features"]), 14)
            self.assertTrue(all(item["status"] == "BLOCKED"
                                for item in feature_readiness["features"].values()))
            self.assertTrue(manifest["input_fingerprints"]["synthetic_bars_sha256"])
            self.assertTrue(manifest["code_fingerprints"])
            nested_card = json.loads((run_dir / "nested_ridge_model" / "model_card.json").read_text())
            self.assertEqual(nested_card["parameter_selection"]["method"], "nested_expanding_walk_forward_rmse")
            screening = json.loads((run_dir / "feature_screening.json").read_text())
            self.assertEqual(screening["n_hypotheses_frozen"], len(screening["feature_ids"]))
            self.assertTrue(all(trial["decision"] == "EXPLORATORY" for trial in screening["trials"]))
            registry = {item["feature_id"]: item for item in json.loads(
                (run_dir / "feature_registry.json").read_text())}
            self.assertTrue(all(registry[name]["eligible_for_predictive_screening"]
                                for name in screening["feature_ids"]))
            self.assertIn("volatility_regime_ratio_20_60", screening["feature_ids"])
            self.assertNotIn("ema_gap_20", screening["feature_ids"])
            self.assertNotIn("ewma_volatility_20", screening["feature_ids"])
            persistence_card = json.loads((run_dir / "persistence_baseline" / "model_card.json").read_text())
            self.assertEqual(persistence_card["model"], "persistence")
            self.assertEqual(persistence_card["persistence_feature"], "log_return_1")
            dataset_contract = json.loads((run_dir / "dataset" / "contract.json").read_text())
            provenance = dataset_contract["provenance"]
            self.assertEqual(provenance["status"], "SUPPLIED_UNVERIFIED")
            evidence = provenance["evidence"]
            self.assertEqual(evidence["source"]["input_sha256"], manifest["input_fingerprints"]["synthetic_bars_sha256"])
            processing = evidence["processing_config"]
            self.assertEqual(processing["input_rows"], 160)
            self.assertEqual(processing["exported_rows"], dataset_contract["rows"])
            self.assertEqual(processing["rows_excluded_for_feature_warmup"] +
                             processing["rows_excluded_for_unavailable_target"] +
                             processing["exported_rows"], processing["input_rows"])
            self.assertIn("do not fill", processing["warmup_policy"])
            self.assertEqual(evidence["feature_registry"]["feature_ids"], screening["feature_ids"])
            self.assertEqual(evidence["feature_registry"]["version"], manifest["run_config"]["feature_registry_version"])
            dataset_manifest = json.loads((run_dir / "dataset" / "manifest.json").read_text())
            self.assertEqual(dataset_manifest["provenance"], provenance)
            for relative, details in manifest["artifacts"].items():
                import hashlib
                path = run_dir / relative
                self.assertEqual(path.stat().st_size, details["bytes"])
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), details["sha256"])


if __name__ == "__main__":
    unittest.main()
