"""Synthetic-only software checks; no PostgreSQL or empirical rows are loaded."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np

module_path = Path(__file__).with_name('model_execution.py')
spec = importlib.util.spec_from_file_location('phase28_2_model_execution', module_path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

class FrozenExecutionSyntheticTests(unittest.TestCase):
    def test_qlike_matches_frozen_formula(self):
        y = np.array([0.0, 0.2])
        f = np.array([0.5, 0.1])
        got = mod.qlike(y, f)
        expected = np.log(f) + y/f
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-15)

    def test_fold_local_standardization_and_positive_forecasts(self):
        x_train = np.array([[0., 2.], [1., 4.], [2., 6.], [3., 8.]])
        y_train = np.array([0.02, 0.04, 0.08, 0.16])
        x_eval = np.array([[1000., -1000.], [1200., -1200.]])
        pred, low, high = mod._fit_predict(x_train, y_train, x_eval, 1.0)
        self.assertEqual(pred.shape, (2,))
        self.assertTrue(np.isfinite(pred).all())
        self.assertTrue((pred >= mod.FLOOR).all())
        self.assertTrue((pred <= np.exp(10.0)).all())
        self.assertEqual((low, high), (0, 2))

    def test_circular_block_bootstrap_is_seeded_and_uses_h_floor(self):
        folds = [np.linspace(-.02, .01, 13), np.linspace(-.01, .02, 17), np.linspace(-.03, .01, 11)]
        a = mod._bootstrap_upper(folds, np.random.default_rng(mod.BOOTSTRAP_SEED), 5)
        b = mod._bootstrap_upper(folds, np.random.default_rng(mod.BOOTSTRAP_SEED), 5)
        self.assertEqual(a, b)
        self.assertEqual(a['block_lengths_by_fold'], [5, 5, 5])
        self.assertEqual(a['fold_weights'], [13, 17, 11])
        self.assertTrue(np.isfinite(a['one_sided_bonferroni_98_333333_percent_upper']))

    def test_frozen_model_grid_and_budget(self):
        self.assertEqual(mod.ALPHAS, (0.1, 1.0, 10.0))
        self.assertEqual(mod.HORIZONS, (1, 5, 20))
        self.assertEqual(mod.BOOTSTRAP_REPLICATES, 10000)
        self.assertEqual(mod.BOOTSTRAP_SEED, 2701)

if __name__ == '__main__':
    unittest.main()
