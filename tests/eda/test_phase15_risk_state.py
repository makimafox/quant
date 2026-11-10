from __future__ import annotations

import tempfile
import unittest
import json
import contextlib
import io
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from quant.eda.phase15_risk_state import (
    _block_bootstrap,
    _freeze_protocol,
    _holm,
    _load_xau,
    build_targets_and_features,
    eligible_rows,
    main,
    run_phase15_risk_state,
)
from quant.models.evaluation import FROZEN_DEVELOPMENT_CUTOFF


class Phase15RiskStateTests(unittest.TestCase):
    def test_future_risk_uses_next_five_returns_and_threshold_is_past_only(self):
        returns = np.array([0.001 * ((i % 7) - 3) for i in range(340)], dtype=float)
        returns[300:305] = [0.02, -0.01, 0.015, -0.025, 0.005]
        close = 100 * np.exp(np.cumsum(returns))
        dates = pd.date_range("2020-01-01", periods=len(close), tz="UTC")
        features, targets, _ = build_targets_and_features(dates, close)
        t = 300
        expected_future = np.sqrt(np.square(returns[t + 1:t + 6]).sum())
        self.assertAlmostEqual(float(targets.future_rv5.iloc[t]), expected_future, places=12)
        history = features.rv5.iloc[t - 252:t].to_numpy()
        expected_threshold = np.quantile(history, 0.75, method="linear")
        self.assertAlmostEqual(float(features.threshold_q75_past252.iloc[t]), expected_threshold, places=12)

    def test_future_price_perturbation_does_not_change_origin_features_or_threshold(self):
        prices = 100 * np.exp(np.cumsum(np.sin(np.arange(360)) * 0.002))
        dates = pd.date_range("2020-01-01", periods=len(prices), tz="UTC")
        first_features, first_targets, _ = build_targets_and_features(dates, prices)
        changed = prices.copy()
        changed[312:] *= np.exp(0.4)
        second_features, second_targets, _ = build_targets_and_features(dates, changed)
        t = 310
        for name in ("log_rv5", "log_rv20", "downside_share20", "threshold_q75_past252"):
            self.assertEqual(first_features[name].iloc[t], second_features[name].iloc[t])
        self.assertNotEqual(first_targets.future_rv5.iloc[t], second_targets.future_rv5.iloc[t])

    def test_cutoff_is_applied_before_return_and_target_construction(self):
        cutoff = pd.Timestamp(FROZEN_DEVELOPMENT_CUTOFF).tz_localize(None)
        dates = pd.date_range(end=cutoff + pd.Timedelta(days=2), periods=340, freq="D")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "XAUUSD_raw.csv"
            pd.DataFrame({"date": dates, "symbol": "XAUUSD", "close": np.arange(100, 440),
                          "source": "synthetic"}).to_csv(path, index=False)
            frame, loaded_path = _load_xau(Path(tmp), path)
            self.assertEqual(loaded_path, path)
            self.assertTrue((frame.date < cutoff).all())
            self.assertEqual(frame.date.max(), dates[dates < cutoff].max())

    def test_bootstrap_and_holm_are_deterministic_and_bounded(self):
        a = _block_bootstrap([np.array([0.1, -0.1, 0.2]), np.array([0.0, 0.3])], seed=99, replicates=100)
        b = _block_bootstrap([np.array([0.1, -0.1, 0.2]), np.array([0.0, 0.3])], seed=99, replicates=100)
        self.assertEqual(a, b)
        self.assertGreaterEqual(a["bootstrap_p_value"], 1 / 101)
        self.assertLessEqual(a["bootstrap_p_value"], 1.0)
        self.assertEqual(_holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

    def test_protocol_freeze_writes_read_only_bytes_and_matching_checksum(self):
        import hashlib

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            protocol = {"classification": "UNVERIFIED_EXPLORATORY_REAL", "seed": 2718,
                        "holdout": "No protected holdout read or scored."}
            digest = _freeze_protocol(run_dir, protocol)
            path = run_dir / "protocol.json"
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
            self.assertEqual((run_dir / "protocol.sha256").read_text().split()[0], digest)
            self.assertEqual(path.stat().st_mode & 0o222, 0)
            self.assertIn("UNVERIFIED_EXPLORATORY_REAL", path.read_text())

    def test_class_minimum_failure_stops_before_any_candidate_fit(self):
        import quant.eda.phase15_risk_state as phase15

        n = 600
        dates = pd.date_range("2020-01-01", periods=n, freq="D")
        labels = pd.DatetimeIndex(dates, tz="UTC")
        features = pd.DataFrame({"log_rv5": np.zeros(n), "log_rv20": np.zeros(n),
                                 "downside_share20": np.full(n, 0.5), "rv5": np.ones(n),
                                 "threshold_q75_past252": np.ones(n)})
        targets = pd.DataFrame({"future_rv5": np.ones(n),
                                "risk_state": pd.array(np.zeros(n), dtype="Int64"),
                                "label_end": pd.Series(labels).shift(-5)})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "XAUUSD_raw.csv"
            pd.DataFrame({"date": dates, "symbol": "XAUUSD", "close": np.arange(100, 100 + n),
                          "source": "synthetic"}).to_csv(source, index=False)
            with patch.object(phase15, "build_targets_and_features", return_value=(features, targets, labels)), \
                    patch.object(phase15, "_run_models", side_effect=AssertionError("candidate fit must not run")) as fit:
                run_dir = run_phase15_risk_state(root, root / "runs", input_path=source)
            fit.assert_not_called()
            summary = json.loads((run_dir / "run_summary.json").read_text())
            self.assertEqual(summary["decision"], "BLOCKED_RESOURCE_OR_DEPENDENCY")
            self.assertEqual(summary["scored_configurations"], 0)
            self.assertTrue((run_dir / "manifest.json").exists())

    def test_cli_has_no_holdout_input_option(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), self.assertRaises(SystemExit) as raised:
            main(["--help"])
        self.assertEqual(raised.exception.code, 0)
        self.assertIn("--repo-root", output.getvalue())
        self.assertNotIn("--holdout", output.getvalue().lower())

    def test_eligibility_excludes_decisions_or_label_ends_at_cutoff(self):
        cutoff = pd.Timestamp(FROZEN_DEVELOPMENT_CUTOFF)
        labels = pd.date_range("2024-11-10", periods=4, tz="UTC")
        features = pd.DataFrame({"log_rv5": [1.0] * 4, "log_rv20": [1.0] * 4,
                                 "downside_share20": [0.5] * 4})
        targets = pd.DataFrame({"risk_state": pd.array([0, 1, 0, 1], dtype="Int64"),
                                "label_end": [labels[0], cutoff - pd.Timedelta(days=1), cutoff, cutoff + pd.Timedelta(days=1)]})
        np.testing.assert_array_equal(eligible_rows(features, targets, labels), np.array([0, 1]))


if __name__ == "__main__":
    unittest.main()
