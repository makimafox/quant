"""Software-only Phase 19.1 checks; all data here are synthetic fixtures."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from quant.eda.phase15_3_fair_cutoff import build_fair_cutoff_features
from quant.eda.phase19_offline_training import (
    _circular_bootstrap, run_warehouse, synthetic_verification,
)
from quant.models.evaluation import FROZEN_DEVELOPMENT_CUTOFF, create_nested_evaluation
from quant.models.offline_volatility_training import _pipeline, candidate_grid


class Phase191SyntheticTrainingTests(unittest.TestCase):
    def test_source_gate_blocks_before_warehouse_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mission = root / "EDA_MISSION.md"
            mission.write_text("TradingView XAUUSD permission unresolved; no separate authorization.\n")
            run_dir = root / "run"
            with patch("quant.data.warehouse.load_market_prices", side_effect=AssertionError("must not load")):
                summary = run_warehouse(run_dir=run_dir, mission_path=mission,
                                        authorization_path=root / "missing-auth.json")
            self.assertEqual(summary["status"], "EMPIRICAL_TUNING_BLOCKED_SOURCE_USE")
            self.assertFalse(summary["observations_loaded"])
            gate = json.loads((run_dir / "source_gate.json").read_text())
            self.assertEqual(gate["status"], "EMPIRICAL_TUNING_BLOCKED_SOURCE_USE")
            self.assertFalse(gate["permission_record_found"])

    def test_grid_is_fixed_and_fold_transform_uses_train_rows_only(self):
        self.assertEqual(len(candidate_grid()), 20)
        model = _pipeline("ridge", 1.0, None)
        model.fit(np.array([[1.0], [3.0]]), np.array([0.0, 1.0]))
        imputer = model.named_steps["simpleimputer"]
        self.assertEqual(float(imputer.statistics_[0]), 2.0)
        transformed = model.named_steps["standardscaler"].transform(
            imputer.transform(np.array([[100.0]])))
        self.assertGreater(float(transformed[0, 0]), 1.0)

    def test_fold_purge_removes_overlapping_label_intervals(self):
        dates = pd.date_range("2018-01-01", periods=300, tz="UTC")
        ends = dates + pd.Timedelta(days=5)
        nested = create_nested_evaluation(
            dates, dates, ends, horizon=5, development_cutoff=FROZEN_DEVELOPMENT_CUTOFF,
            minimums={"outer_train": 50, "outer_eval": 20, "inner_train": 25, "inner_eval": 10},
        )
        for outer in nested.outer_folds:
            first_eval_start = dates[min(outer.evaluation_indices)]
            self.assertTrue(all(ends[i] < first_eval_start for i in outer.train_indices))
            for inner in nested.inner_folds[outer.fold - 1]:
                inner_start = dates[min(inner.evaluation_indices)]
                self.assertTrue(all(ends[i] < inner_start for i in inner.train_indices))

    def test_feature_builder_is_invariant_to_future_bar_perturbation(self):
        dates = pd.date_range("2020-01-01", periods=45, freq="B")
        close = 1800 * np.exp(np.cumsum(np.linspace(-.001, .001, len(dates))))
        frame = pd.DataFrame({"trade_date": dates, "open": close*.999, "high": close*1.002,
                              "low": close*.997, "close": close})
        base, _ = build_fair_cutoff_features(frame)
        changed = frame.copy()
        changed.loc[35:, ["open", "high", "low", "close"]] *= 1.7
        after, _ = build_fair_cutoff_features(changed)
        pd.testing.assert_frame_equal(base.iloc[:35], after.iloc[:35])

    def test_end_to_end_synthetic_fixture_preserves_matched_keys_and_alignment(self):
        outcome = synthetic_verification(bootstrap_replicates=20)
        self.assertEqual(outcome["fixture_label"], "SYNTHETIC_TEST")
        self.assertTrue(outcome["pipeline_executed"])
        self.assertFalse(outcome["market_metrics_reported"])
        self.assertIn("unique matched keys", outcome["assertions_passed"])

    def test_paired_block_bootstrap_is_reproducible(self):
        values = [np.linspace(-.2, .3, 37), np.linspace(.1, -.1, 41)]
        first = _circular_bootstrap(values, 5, np.random.default_rng(19101), 100)
        second = _circular_bootstrap(values, 5, np.random.default_rng(19101), 100)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
