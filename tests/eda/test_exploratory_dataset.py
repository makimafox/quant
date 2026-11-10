from __future__ import annotations

import json
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from quant.eda.exploratory import build_exploratory_xauusd_dataset
from quant.eda.exploratory_run import run_exploratory_xauusd
from quant.eda.datasets import inspect_dataset_readiness, load_dataset
from quant.models.baseline import predict_with_artifact, train_baseline


class ExploratoryDatasetTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        dates = pd.bdate_range("2024-01-01", periods=180)
        rng = np.random.default_rng(42)
        close = 2000 * np.exp(np.cumsum(rng.normal(0, 0.005, len(dates))))
        self.input = self.root / "prices.csv"
        pd.DataFrame({"trade_date": dates.strftime("%Y-%m-%d"), "symbol": "XAUUSD",
                      "close": close, "source": "tradingview"}).to_csv(self.input, index=False)

    def test_real_style_export_and_train_keep_observation_labels_out_of_decision_clocks(self):
        dataset = self.root / "dataset"
        contract = build_exploratory_xauusd_dataset(self.input, dataset, horizon=1)
        self.assertEqual(contract["status"], "EXPLORATORY_ONLY")
        self.assertEqual(contract["mode"], "exploratory_unverified")
        self.assertEqual(contract["contract_version"], "1.6.0")
        self.assertEqual(contract["research_classification"], "UNVERIFIED_EXPLORATORY_REAL")
        self.assertEqual(contract["row_metadata_schema"]["event_interval_semantics"],
                         "UNKNOWN; no event timestamps inferred from observation labels")
        self.assertEqual(contract["temporal_semantics"]["observation_date_is_decision_time"], False)
        x, y, metadata, loaded_contract = load_dataset(dataset, mode="exploratory_unverified")
        with self.assertRaises(PermissionError):
            load_dataset(dataset)
        self.assertGreater(len(x), 80)
        self.assertEqual(len(x), len(y))
        self.assertIn("observation_date", metadata)
        self.assertIn("target_start_observation_label", metadata)
        self.assertIn("target_end_observation_label", metadata)
        self.assertTrue(metadata["target_start_observation_label"].equals(metadata["observation_date"]))
        self.assertEqual(metadata["target_end_observation_label"].iloc[0],
                         pd.bdate_range("2024-01-01", periods=180).strftime("%Y-%m-%d")[65])
        self.assertTrue(metadata["feature_known_at_status"].eq(
            "ASSUMED_AFTER_CLOSE_AT_OBSERVATION_LABEL_UNVERIFIED").all())
        self.assertNotIn("decision_time", metadata)
        self.assertTrue(metadata["timing_status"].eq("UNVERIFIED_OBSERVATION_LABEL").all())
        self.assertTrue(metadata["target_horizon_observations"].eq(1).all())
        self.assertEqual(metadata["run_id"].nunique(), 1)
        self.assertTrue(metadata["config_version"].eq("xauusd_exploratory_v1").all())
        self.assertFalse(inspect_dataset_readiness(dataset)["validated_training_ready"])
        frozen = json.loads((dataset / loaded_contract["development_split"]["path"]).read_text())
        boundary = min(frozen["final_development_split"]["evaluation_row_indices"])
        self.assertEqual(frozen["final_development_split"]["purged_row_indices"], [boundary - 1])

        output = self.root / "model"
        card = train_baseline(dataset, output, model="ridge", mode="exploratory_unverified")
        self.assertEqual(card["status"], "EXPLORATORY_UNVERIFIED")
        self.assertEqual(card["research_classification"], "UNVERIFIED_EXPLORATORY_REAL")
        self.assertEqual(card["warning"], "UNVERIFIED_EXPLORATORY_REAL / NOT VALIDATED / NOT FOR TRADING")
        self.assertEqual(card["pit_status"], "BLOCKED_PIT")
        metrics = json.loads((output / "metrics.json").read_text())
        self.assertEqual(metrics["research_classification"], "UNVERIFIED_EXPLORATORY_REAL")
        model_manifest = json.loads((output / "manifest.json").read_text())
        self.assertEqual(model_manifest["research_classification"], "UNVERIFIED_EXPLORATORY_REAL")
        self.assertEqual(metrics["trading_metrics"], "NOT_COMPUTED_NO_VERIFIED_DECISION_OR_EXECUTION_CLOCKS")
        self.assertIn("target_start_observation_label", pd.read_csv(dataset / "metadata.csv").columns)
        self.assertIn("target_end_observation_label", pd.read_csv(dataset / "metadata.csv").columns)
        self.assertIn("observation_date_label", pd.read_csv(output / "predictions.csv"))
        self.assertTrue((output / "walk_forward_predictions.csv").is_file())
        self.assertEqual(metrics["walk_forward_folds"], 3)
        self.assertEqual(pd.read_json(output / "model_artifact.json", typ="series")["warning"], card["warning"])
        replay = predict_with_artifact(output / "model_artifact.json", x.iloc[frozen[
            "final_development_split"]["evaluation_row_indices"]])
        recorded = pd.read_csv(output / "predictions.csv")["predicted"].to_numpy()
        np.testing.assert_allclose(replay, recorded, rtol=0, atol=1e-14)

    def test_exploratory_mode_rejects_missing_or_misrepresented_timing_status(self):
        with self.assertRaisesRegex(ValueError, "target_horizon_observations"):
            from quant.eda.datasets.contract import export_dataset
            export_dataset(pd.DataFrame({"x": [1., 2., 3.]}), pd.Series([0., 0., 0.]),
                           pd.DataFrame({"instrument_id": "XAUUSD", "source_id": "fixture",
                                         "observation_date": ["2024-01-01", "2024-01-02", "2024-01-03"],
                                         "timing_status": "UNVERIFIED_OBSERVATION_LABEL"}),
                           self.root / "missing_horizon", mode="exploratory_unverified")

    def test_complete_run_manifest_fingerprints_code_runtime_and_artifacts(self):
        output_root = self.root / "runs"
        run_dir = run_exploratory_xauusd(self.input, output_root)
        repeat_dir = run_exploratory_xauusd(self.input, output_root)
        self.assertNotEqual(run_dir, repeat_dir)
        manifest = json.loads((run_dir / "run_manifest.json").read_text())
        repeated = json.loads((repeat_dir / "exploratory_summary.json").read_text())
        original = json.loads((run_dir / "exploratory_summary.json").read_text())
        self.assertEqual(original["ridge_metrics"], repeated["ridge_metrics"])
        self.assertEqual(original["zero_return_metrics"], repeated["zero_return_metrics"])
        for dataset_file in ("X.csv", "y.csv", "development_split.json"):
            self.assertEqual((run_dir / "dataset" / dataset_file).read_bytes(),
                             (repeat_dir / "dataset" / dataset_file).read_bytes(),
                             f"same input/config must reproduce {dataset_file}")
        first_metadata = pd.read_csv(run_dir / "dataset" / "metadata.csv")
        second_metadata = pd.read_csv(repeat_dir / "dataset" / "metadata.csv")
        self.assertEqual(first_metadata.drop(columns="run_id").to_dict("list"),
                         second_metadata.drop(columns="run_id").to_dict("list"))
        self.assertEqual(first_metadata["run_id"].unique().tolist(), [run_dir.name])
        self.assertEqual(second_metadata["run_id"].unique().tolist(), [repeat_dir.name])
        self.assertEqual(manifest["status"], "EXPLORATORY_UNVERIFIED")
        self.assertEqual(manifest["research_classification"], "UNVERIFIED_EXPLORATORY_REAL")
        self.assertEqual(manifest["warning"], "UNVERIFIED_EXPLORATORY_REAL / NOT VALIDATED / NOT FOR TRADING")
        self.assertEqual(manifest["execution_path"], "research_sandbox")
        self.assertEqual(manifest["config"]["seed"], 2718)
        summary = json.loads((run_dir / "exploratory_summary.json").read_text())
        self.assertEqual(summary["research_classification"], "UNVERIFIED_EXPLORATORY_REAL")
        self.assertEqual(manifest["pit_status"], "BLOCKED_PIT")
        self.assertFalse(manifest["validated_training"])
        self.assertFalse(manifest["trading_ready"])
        self.assertEqual(manifest["source"]["sha256"], hashlib.sha256(
            self.input.read_bytes()).hexdigest())
        self.assertIn("numpy", manifest["runtime"]["packages"])
        self.assertIn("pandas", manifest["runtime"]["packages"])
        self.assertTrue(manifest["code_sha256"])
        self.assertTrue(manifest["artifacts"])
        for relative, expected in manifest["artifacts"].items():
            artifact = run_dir / relative
            self.assertTrue(artifact.is_file(), relative)
            self.assertEqual(artifact.stat().st_size, expected["bytes"], relative)
            self.assertEqual(hashlib.sha256(artifact.read_bytes()).hexdigest(),
                             expected["sha256"], relative)
        self.assertTrue((run_dir / "ridge_model" / "model_card.json").is_file())
        self.assertTrue((run_dir / "zero_model" / "model_card.json").is_file())
        expected_figures = {
            "feature_diagnostics.png", "prediction_vs_realized.png", "error_distribution.png",
            "fold_stability.png", "availability_audit.png",
        }
        self.assertTrue(expected_figures.issubset({path.name for path in run_dir.glob("*.png")}))
        audit = json.loads((run_dir / "availability_audit.json").read_text())
        self.assertEqual(audit["pit_status"], "BLOCKED_PIT")
        self.assertEqual(audit["decision_time"], "UNKNOWN_NOT_INFERRED")
        self.assertEqual(audit["feature_known_at"], "ASSUMED_UNKNOWN")
        for name in expected_figures:
            first = run_dir / name
            repeated_figure = repeat_dir / name
            self.assertGreater(first.stat().st_size, 0)
            self.assertEqual(first.read_bytes(), repeated_figure.read_bytes(), name)


if __name__ == "__main__":
    unittest.main()
