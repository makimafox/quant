import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from quant.models.feature_correlation import (
    HIGH_CORRELATION_THRESHOLD,
    _cluster,
    _correlations,
    _group_summary,
    _pair_table,
    run_analysis,
)


class FeatureCorrelationTest(unittest.TestCase):
    def test_pairwise_counts_missing_and_constant_features(self):
        frame = pd.DataFrame({
            "x": [1.0, 2.0, 3.0, np.nan],
            "y": [2.0, 4.0, 6.0, 8.0],
            "constant": [5.0, 5.0, 5.0, 5.0],
        })
        corr, counts, stats = _correlations(frame)
        self.assertTrue(np.allclose(corr.loc[["x", "y"], ["x", "y"]].to_numpy(), [[1, 1], [1, 1]]))
        self.assertTrue(pd.isna(corr.loc["constant", "x"]))
        self.assertEqual(counts.loc["x", "y"], 3)
        self.assertEqual(counts.loc["x", "x"], 3)
        self.assertTrue(stats.set_index("feature").loc["constant", "constant"])
        self.assertTrue(stats.set_index("feature").loc["x", "missingness_rate"] == 0.25)

    def test_cluster_distance_handles_undefined_correlations(self):
        frame = pd.DataFrame({"a": [1, 2, 3, 4], "b": [2, 4, 6, 8], "c": [4, 3, 2, 1],
                              "constant": [1, 1, 1, 1]})
        corr, _, _ = _correlations(frame)
        distance, tree, order = _cluster(corr)
        self.assertTrue(np.isfinite(distance).all())
        self.assertTrue(np.allclose(distance, distance.T))
        self.assertTrue(np.allclose(np.diag(distance), 0))
        self.assertEqual(tree.shape, (len(frame.columns) - 1, 4))
        self.assertEqual(sorted(order.tolist()), list(range(len(frame.columns))))
        self.assertEqual(distance[0, 1], 0)
        self.assertEqual(distance[0, 3], 1)

    def test_high_correlation_filter_is_unique_and_carries_pair_counts(self):
        frame = pd.DataFrame({"a": np.arange(10, dtype=float), "b": np.arange(10, dtype=float) * 2,
                              "c": np.arange(10, dtype=float)[::-1]})
        corr, counts, _ = _correlations(frame)
        groups = {"one": ["a", "b"], "two": ["c"]}
        pairs = _pair_table(corr, counts, groups)
        self.assertEqual(len(pairs), 3)
        self.assertTrue((pairs.absolute_correlation >= HIGH_CORRELATION_THRESHOLD).all())
        self.assertTrue((pairs.valid_paired_observations == 10).all())
        self.assertEqual(len({frozenset((r.feature_a, r.feature_b)) for r in pairs.itertuples()}), len(pairs))

    def test_group_summary_excludes_self_correlations_and_counts_pairs(self):
        frame = pd.DataFrame({"a": [1, 2, 4], "b": [2, 4, 7], "c": [4, 2, 1]})
        corr, _, _ = _correlations(frame)
        values, counts = _group_summary(corr, {"left": ["a", "b"], "right": ["c"]})
        self.assertEqual(counts.loc["left", "left"], 1)
        self.assertEqual(counts.loc["left", "right"], 2)
        self.assertLess(values.loc["left", "left"], 1.0)

    def test_saved_analysis_split_artifacts_and_manifest_hashes(self):
        repo = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as temporary:
            output = run_analysis(
                repo / "data/processed/gold-model-dataset-all-features",
                repo / "reports/models/gold/research_complete_case_final2_20261118/complete_case_features.csv",
                Path(temporary),
            )
            manifest = json.loads((output / "manifest.json").read_text())
            matrix = pd.read_csv(output / "correlation_matrix.csv", index_col=0)
            clusters = pd.read_csv(output / "feature_clusters.csv")
            comparison = pd.read_csv(output / "correlation_policy_comparison.csv")
            self.assertEqual(matrix.shape, (117, 117))
            self.assertEqual(len(clusters), 117)
            self.assertEqual(manifest["sample_window"]["training_rows"], 2063)
            self.assertEqual(manifest["sample_window"]["complete_case_training_rows"], 1115)
            self.assertEqual(len(comparison), 117 * 116 // 2)
            expected_figures = [f for variants in manifest["figure_files"].values() for f in variants]
            self.assertEqual(len(expected_figures), 21)
            self.assertTrue(all((output / name).is_file() for name in expected_figures))
            for name, digest in manifest["output_sha256"].items():
                actual = hashlib.sha256((output / name).read_bytes()).hexdigest()
                self.assertEqual(actual, digest, name)


if __name__ == "__main__":
    unittest.main()
