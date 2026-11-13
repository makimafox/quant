import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from quant.eda.features.matrix_diagnostics import (
    build_matrix_diagnostics,
    write_matrix_diagnostics,
)


def _write_matrix_bundle(root: Path, availability_status="HISTORICAL_DESCRIPTIVE_ONLY"):
    rows = 40
    values = np.arange(rows, dtype=float)
    frame = pd.DataFrame({
        "dataset_id": "public.market_prices",
        "instrument_id": "XAUUSD",
        "observation_timestamp": pd.date_range("2020-01-01", periods=rows),
        "availability_status": availability_status,
        "available_at": None,
        "signal_a@1.0.0": values,
        "signal_b@1.0.0": values * 2,
    })
    frame.loc[0, "signal_b@1.0.0"] = np.nan
    csv_path = root / "market_prices.csv"
    frame.to_csv(csv_path, index=False)
    matrix_hash = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    manifest = {
        "database_snapshot_id": "fixture-snapshot",
        "matrices": {
            "market_prices": {
                "feature_columns": ["signal_a@1.0.0", "signal_b@1.0.0"],
                "availability_status": availability_status,
            },
        },
        "matrix_files": {
            "market_prices": {
                "path": "market_prices.csv",
                "sha256": matrix_hash,
                "rows": rows,
                "columns": list(frame.columns),
            },
        },
    }
    (root / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    return frame


class MatrixDiagnosticsTests(unittest.TestCase):
    def test_descriptive_metrics_redundancy_and_provenance_are_reproducible(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            frame = _write_matrix_bundle(root)
            first = build_matrix_diagnostics(root)
            second = build_matrix_diagnostics(root)
            group = first["groups"]["market_prices"]["instruments"]["XAUUSD"]
            stats = group["feature_stats"]["signal_a@1.0.0"]
            self.assertEqual(stats["finite_count"], 40)
            self.assertEqual(stats["unique_count"], 40)
            self.assertAlmostEqual(stats["mean"], 19.5)
            self.assertEqual(stats["quantiles"]["q50"], 19.5)
            pair = group["within_instrument_feature_correlations"][0]
            self.assertEqual(pair["paired_finite_n"], 39)
            self.assertAlmostEqual(pair["spearman_rho"], 1.0)
            self.assertTrue(pair["high_redundancy_flag"])
            self.assertEqual(first["input_verification"]["status"], "PASS")
            self.assertEqual(first["input_manifest_sha256"], second["input_manifest_sha256"])
            self.assertEqual(first["analysis_code_sha256"], second["analysis_code_sha256"])
            self.assertEqual(len(first["analysis_code_sha256"]), 64)

            path = root / "diagnostics.json"
            write_matrix_diagnostics(root, path)
            before = path.read_bytes()
            write_matrix_diagnostics(root, path)
            self.assertEqual(path.read_bytes(), before)

    def test_rejects_hash_mismatch_predictive_status_and_future_availability(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _write_matrix_bundle(root)
            matrix_path = root / "market_prices.csv"
            matrix_path.write_text(matrix_path.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                build_matrix_diagnostics(root)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            _write_matrix_bundle(root, availability_status="PIT_VERIFIED")
            with self.assertRaisesRegex(ValueError, "HISTORICAL_DESCRIPTIVE_ONLY"):
                build_matrix_diagnostics(root)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            frame = _write_matrix_bundle(root)
            frame.loc[0, "available_at"] = "2020-01-01T00:00:00Z"
            matrix_path = root / "market_prices.csv"
            frame.to_csv(matrix_path, index=False)
            manifest = json.loads((root / "manifest.json").read_text())
            manifest["matrix_files"]["market_prices"]["sha256"] = hashlib.sha256(matrix_path.read_bytes()).hexdigest()
            (root / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "available_at values"):
                build_matrix_diagnostics(root)

    def test_pairwise_correlation_is_omitted_below_minimum_pair_count(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            frame = _write_matrix_bundle(root)
            frame.loc[10:, "signal_b@1.0.0"] = np.nan
            matrix_path = root / "market_prices.csv"
            frame.to_csv(matrix_path, index=False)
            manifest = json.loads((root / "manifest.json").read_text())
            manifest["matrix_files"]["market_prices"]["sha256"] = hashlib.sha256(matrix_path.read_bytes()).hexdigest()
            (root / "manifest.json").write_text(json.dumps(manifest))
            result = build_matrix_diagnostics(root)
            pair = result["groups"]["market_prices"]["instruments"]["XAUUSD"]["within_instrument_feature_correlations"][0]
            self.assertEqual(pair["paired_finite_n"], 9)
            self.assertIsNone(pair["spearman_rho"])
            self.assertFalse(pair["high_redundancy_flag"])


if __name__ == "__main__":
    unittest.main()
