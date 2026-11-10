from __future__ import annotations

import json
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from quant.eda import phase19_5_gate_replay as replay
from quant.models.evaluation import EvaluationFold, NestedEvaluation


def _protocol():
    return {"candidate_scope": {"candidate_ids": list(replay.G1_IDS),
                                "parent_features": list(replay.PARENT_FEATURES)},
            "families": list(replay.FAMILIES),
            "target_horizons_cutoff_folds": {"horizons": list(replay.HORIZONS),
                                             "outer_folds": 3, "inner_folds": 2},
            "gate": {"threshold": .95},
            "inner_bootstrap": {"family_size": 108},
            "outer_inference": {"status": "FROZEN", "family_size": 108}}


def _prepared(*, constant_candidates=True):
    n = 100
    rng = np.random.default_rng(195)
    t = np.arange(n, dtype=float)
    x = rng.normal(size=(n, len(replay.PARENT_FEATURES)))
    candidates = {}
    for i, feature_id in enumerate(replay.G1_IDS):
        candidates[feature_id] = (np.zeros(n) if constant_candidates else rng.normal(size=n))
    nested = {}
    eligible = {}
    targets = {}
    ewmav = {}
    for h in replay.HORIZONS:
        m = n-h
        eligible[h] = np.arange(m)
        target = np.full(n, np.nan)
        target[:m] = .01 + (np.sin(t[:m]*.09)**2)*.02
        targets[h] = target
        ewmav[h] = np.full(n, .02)
        start = m-30
        outer = tuple(EvaluationFold(
            fold=k, train_indices=tuple(range(start+10*(k-1))),
            evaluation_indices=tuple(range(start+10*(k-1), start+10*k)),
            purged_indices=(), embargoed_indices=()) for k in (1, 2, 3))
        inner_by_outer = []
        for outer_fold in outer:
            size = len(outer_fold.train_indices)
            first_start, first_end = size//2, (3*size)//4
            second_start = first_end
            inner_by_outer.append((
                EvaluationFold(1, tuple(range(first_start)), tuple(range(first_start, first_end)), (), ()),
                EvaluationFold(2, tuple(range(second_start)), tuple(range(second_start, size)), (), ()),
            ))
        nested[h] = NestedEvaluation(h, outer, tuple(inner_by_outer))
    dates = pd.date_range("2020-01-01", periods=n, freq="D", tz="UTC")
    return {"eligible": eligible,
            "nested": nested, "x": x,
            "target": targets,
            "ewma": ewmav,
            "candidate_values": candidates, "dates": dates}


class Phase195GateReplayTests(unittest.TestCase):
    def test_not_comparable_gate_skips_every_candidate_fit_and_is_g1_only(self):
        prepared = _prepared(constant_candidates=True)
        evaluator = Mock(side_effect=AssertionError("candidate evaluator must not run"))
        with patch.object(replay, "_pipeline", side_effect=AssertionError("no model fit")):
            result = replay.run_replay(prepared, _protocol(), evaluator=evaluator)
        self.assertEqual(result["gate_ledger_identity_count"], 54)
        self.assertEqual(result["status"], "SYNTHETIC_UNIT_COMPLETE")
        self.assertEqual(len(result["gate_ledger"]), 54)
        self.assertEqual({row["candidate_id"] for row in result["gate_ledger"]}, set(replay.G1_IDS))
        self.assertTrue(all(row["gate_status"] == "NOT_COMPARABLE" for row in result["gate_ledger"]))
        self.assertTrue(all(row["status"] == "SKIPPED_BEFORE_MODEL_FIT" for row in result["gate_ledger"]))
        self.assertEqual(len(result["outer_fold_scores"]), 9)
        self.assertTrue(all(row["candidate_id"] is None for row in result["outer_fold_scores"]))
        evaluator.assert_not_called()
        self.assertEqual(result["counts"]["model_fit_calls"], 0)

    def test_comparable_but_failed_inner_criteria_has_no_outer_candidate_rows_or_ci(self):
        prepared = _prepared(constant_candidates=False)
        def evaluator(x,c,y,ewma,folds,**kwargs):
            return {"generation": 1, "feature_id": kwargs["feature_id"],
                    "model_family": kwargs["model_family"], "coverage": 1.0,
                    "max_abs_train_correlation": .4, "correlation_gate_status": "COMPARABLE",
                    "mean_delta_parent": .1, "mean_delta_ewma": .1,
                    "familywise_upper": {"parent": .2, "ewma": .2},
                    "fold_deltas": [{"parent": .1, "ewma": .1}]*2,
                    "selected_alpha": {"candidate": {"alpha": .1, "l1_ratio": None},
                                       "parent": {"alpha": .1, "l1_ratio": None}}}
        with patch.object(replay, "_pipeline", side_effect=AssertionError("no outer model fit")), \
             patch.object(replay.p192, "fit_selected_outer_model",
                          side_effect=AssertionError("no outer candidate fit")):
            result = replay.run_replay(prepared, _protocol(), evaluator=evaluator,
                                       bootstrap_replicates=1)
        self.assertTrue(all(row["gate_status"] == "COMPARABLE" for row in result["gate_ledger"]))
        self.assertTrue(all(not row["inner_criteria_pass"] for row in result["gate_ledger"]))
        self.assertTrue(all(row["status"] == "NO_G1_CANDIDATE_SELECTED" and row["n_matched"] == 0
                            for row in result["outer_fold_scores"]))
        self.assertEqual(result["decision"], "FIX_VALIDATED_G1_REPLAY_NEGATIVE")
        self.assertFalse(result["predictive_claim"])
        self.assertTrue(all(row["status"] == "NO_OUTER_CANDIDATE_SCORES"
                            for row in result["outer_inference"]))
        self.assertEqual(result["counts"]["outer_model_fit_calls"], 0)
        self.assertEqual(result["counts"]["outer_reference_comparisons"], 0)
        self.assertEqual(result["counts"]["outer_origin_keys_hashed"], 0)

    def test_run_cli_rejects_protocol_before_database_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            protocol_path = Path(tmp) / "protocol.json"
            protocol_path.write_text("{}\n")
            protocol_path.with_suffix(".sha256").write_text("deadbeef  protocol.json\n")
            with patch.object(replay.p193, "load_postgres_snapshot",
                              side_effect=AssertionError("protocol failure must precede DB")) as loader:
                with self.assertRaisesRegex(ValueError, "checksum"):
                    replay.run_cli(protocol_path)
                loader.assert_not_called()

    def test_comparable_gate_calls_frozen_evaluator_and_records_all_pair_counts(self):
        prepared = _prepared(constant_candidates=False)
        calls = []

        def evaluator(x, c, y, ewma, folds, **kwargs):
            calls.append(kwargs)
            return {"generation": 1, "feature_id": kwargs["feature_id"],
                    "model_family": kwargs["model_family"], "coverage": 1.0,
                    "max_abs_train_correlation": .4, "correlation_gate_status": "COMPARABLE",
                    "mean_delta_parent": -.1, "mean_delta_ewma": -.1,
                    "familywise_upper": {"parent": -.01, "ewma": -.01},
                    "fold_deltas": [{"parent": -.1, "ewma": -.1}]*2,
                    "selected_alpha": {"candidate": {"alpha": .1, "l1_ratio": None},
                                       "parent": {"alpha": .1, "l1_ratio": None}}}
        class DummyModel:
            def fit(self, x, y): return self
            def predict(self, x): return np.full(len(x), np.log(.02))
        with patch.object(replay, "_pipeline", return_value=DummyModel()), \
             patch.object(replay.p192, "fit_selected_outer_model",
                          side_effect=lambda xtr,y,xev,fam,cfg: np.full(len(xev), .021)):
            result = replay.run_replay_reproducibly(prepared, _protocol(), evaluator=evaluator,
                                                   bootstrap_replicates=1)
        self.assertEqual(result["gate_ledger_identity_count"], 54)
        self.assertEqual(len(calls), 108)
        self.assertTrue(result["reproducibility"]["identical"])
        self.assertEqual(result["reproducibility"]["first_result_sha256"],
                         result["reproducibility"]["second_result_sha256"])
        counts = result["counts"]
        self.assertEqual(counts["gate_identities"], 54)
        self.assertEqual(counts["eligible_model_evaluations"], 54)
        self.assertEqual(counts["inner_reference_comparisons"], 216)
        self.assertEqual(counts["outer_reference_comparisons"], 18)
        self.assertEqual(counts["model_fit_calls"], 2178)
        for row in result["gate_ledger"]:
            self.assertEqual(row["gate_status"], "COMPARABLE")
            self.assertEqual(row["gate"]["comparable_pair_count"] + row["gate"]["undefined_pair_count"], 10)
            self.assertEqual(row["status"], "INNER_EVALUATED")
            self.assertTrue(row["inner_criteria_pass"])
        self.assertTrue(all(row["status"] == "PAIRED_DIAGNOSTIC_ONLY_NOT_PREDICTIVE"
                            for row in result["outer_fold_scores"]))
        self.assertEqual(result["decision"], "ELIGIBLE_FOR_NEW_FROZEN_EVOLUTION_PROTOCOL")
        self.assertFalse(result["predictive_claim"])
        self.assertTrue(all(row["n_matched"] == 10 for row in result["outer_fold_scores"]))
        for row in result["outer_fold_scores"]:
            first = 100-row["horizon"]-30 + 10*(row["outer_fold"]-1)
            expected_keys = replay._canonical_sha([[i, i+row["horizon"]] for i in range(first, first+10)])
            self.assertEqual(row["origin_keys_sha256"], expected_keys)
        scored_inference = [row for row in result["outer_inference"] if row["status"] == "OK"]
        self.assertEqual(len(scored_inference), 3)
        self.assertTrue(all(row["references"]["parent"]["interval"] is not None
                            for row in scored_inference))

    def test_gate_is_training_only_and_strict_at_threshold(self):
        parent = np.column_stack([np.arange(12, dtype=float), np.ones(12), np.arange(12)**2,
                                  np.arange(12)**3, np.arange(12)**4])
        candidate = np.arange(12, dtype=float)
        folds = [(np.arange(8), np.arange(8, 10)), (np.arange(10), np.arange(10, 12))]
        gate = replay.repaired_gate(parent, candidate, folds)
        self.assertEqual(gate["status"], "REDUNDANT")
        self.assertEqual(gate["max_correlation_attribution"],
                         {"inner_fold": 1, "parent_feature": replay.PARENT_FEATURES[0]})
        self.assertEqual(gate["comparable_pair_count"] + gate["undefined_pair_count"], 10)

    def test_qlike_matches_frozen_formula(self):
        actual = np.asarray([.02, .04])
        forecast = np.asarray([.03, .05])
        observed = replay.qlike_row_losses(actual, forecast)
        expected = np.log(forecast) + actual/forecast
        np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-14)

    def test_integrity_rejects_misaligned_candidate_and_target_arrays(self):
        prepared = _prepared()
        broken_candidate = dict(prepared)
        broken_candidate["candidate_values"] = dict(prepared["candidate_values"])
        broken_candidate["candidate_values"][replay.G1_IDS[0]] = prepared["candidate_values"][replay.G1_IDS[0]][:-1]
        with self.assertRaisesRegex(ValueError, "candidate array"):
            replay.validate_prepared_integrity(broken_candidate, execution_mode="SYNTHETIC_UNIT")
        broken_target = dict(prepared)
        broken_target["target"] = dict(prepared["target"])
        broken_target["target"][1] = prepared["target"][1][:-1]
        with self.assertRaisesRegex(ValueError, "target/EWMA"):
            replay.validate_prepared_integrity(broken_target, execution_mode="SYNTHETIC_UNIT")

    def test_outer_forecast_target_must_match_origin_horizon_mapping(self):
        prepared = _prepared()
        h = 5
        outer = prepared["nested"][h].outer_folds[0]
        origins = prepared["eligible"][h][np.asarray(outer.evaluation_indices)]
        actual = prepared["target"][h][origins]
        forecast = {"origins": origins, "actual": actual}
        checked_origins, checked_actual = replay._validate_outer_forecast_keys(prepared, h, outer, forecast)
        np.testing.assert_array_equal(checked_origins, origins)
        np.testing.assert_array_equal(checked_actual, actual)
        forecast["actual"] = actual + 1e-4
        with self.assertRaisesRegex(ValueError, "origin-to-label-end"):
            replay._validate_outer_forecast_keys(prepared, h, outer, forecast)

    def test_invalid_execution_mode_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "execution_mode"):
            replay.validate_prepared_integrity(_prepared(), execution_mode="EMPIRICAL-ish")

    def test_pairwise_nan_gate_and_model_evaluator_keep_the_same_rows(self):
        prepared = _prepared(constant_candidates=False)
        prepared["x"][0, 0] = np.nan
        training = np.arange(20)
        candidate = prepared["candidate_values"][replay.G1_IDS[0]][:20]
        pair = replay.p192._pairwise_pearson(prepared["x"][training, 0], candidate)
        self.assertEqual(pair["n_valid"], 19)
        inner_folds = [(np.arange(15), np.arange(15, 22)),
                       (np.arange(22), np.arange(22, 30))]
        x = prepared["x"][:30]
        c = prepared["candidate_values"][replay.G1_IDS[0]][:30]
        y = prepared["target"][1][:30]
        ewma = prepared["ewma"][1][:30]
        seen_train_sizes = []
        original_pipeline = replay.p192._pipeline

        def recording_pipeline(*args, **kwargs):
            model = original_pipeline(*args, **kwargs)
            class RecordingModel:
                def fit(self, features, labels):
                    seen_train_sizes.append(len(features))
                    model.fit(features, labels)
                    return self
                def predict(self, features):
                    return model.predict(features)
            return RecordingModel()

        with patch.object(replay.p192, "_pipeline", side_effect=recording_pipeline):
            result = replay.p192.evaluate_candidate_inner(
                x, c, y, ewma, inner_folds, generation=1, feature_id=replay.G1_IDS[0],
                model_family="ridge", horizon=1, bootstrap_replicates=1)
        self.assertEqual(result["correlation_gate_status"], "COMPARABLE")
        self.assertEqual(len(seen_train_sizes), 20)
        self.assertEqual(set(seen_train_sizes), {15, 22})


    def test_manifest_is_collision_safe_and_contains_no_row_level_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            protocol_path = Path(tmp) / "protocol.json"
            protocol_path.write_text("{}\n")
            result = {"phase": "19.5", "gate_ledger": [], "outer_fold_scores": [],
                      "outer_inference": [],
                      "row_level_predictions_persisted": False,
                      "outer_inference_limitation": {"status": "NOT_SPECIFIED"}}
            first = replay.write_artifacts(result, Path(tmp) / "runs", protocol_path)
            second = replay.write_artifacts(result, Path(tmp) / "runs", protocol_path)
            self.assertNotEqual(first, second)
            manifest = json.loads((first / "manifest.json").read_text())
            self.assertFalse(manifest["raw_observations_persisted"])
            self.assertFalse(manifest["row_level_predictions_persisted"])
            self.assertEqual(manifest["git_head"], replay._git_head())
            self.assertIn("source_snapshot_sha256", manifest)
            self.assertIn("gate_ledger.json", manifest["artifacts"])
            self.assertFalse(any("prediction" in p.name for p in first.iterdir()))
            for name, metadata in manifest["artifacts"].items():
                artifact = first / name
                self.assertEqual(replay._sha(artifact.read_bytes()), metadata["sha256"])
                self.assertEqual(artifact.stat().st_size, metadata["size_bytes"])
            self.assertEqual(replay.verify_manifest(first)["verified_files"], 5)
            summary = json.loads((first / "summary.json").read_text())
            self.assertIsNone(summary["plots"]["qlike_plot"])
            self.assertIn("NO_SELECTED", summary["plots"]["qlike_plot_reason"])

    def test_cli_help_does_not_touch_postgres(self):
        output = io.StringIO()
        with patch.object(replay.p193, "load_postgres_snapshot",
                          side_effect=AssertionError("help must not query")):
            with contextlib.redirect_stdout(output), self.assertRaises(SystemExit) as ctx:
                replay.main(["--help"])
        self.assertEqual(ctx.exception.code, 0)
        self.assertIn("--freeze", output.getvalue())
        self.assertIn("--run", output.getvalue())

    def test_frozen_protocol_checksum_and_code_fingerprint_checked_before_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "protocol.json"
            protocol = {"status": "FROZEN_BEFORE_EMPIRICAL_REPLAY",
                        "code_fingerprints": replay._code_fingerprints(),
                        "parent_protocol_sha256": replay._sha(
                            (replay.P193_DIR / "protocol.json").read_bytes())}
            raw = (json.dumps(protocol, sort_keys=True) + "\n").encode()
            path.write_bytes(raw)
            path.with_suffix(".sha256").write_text(f"{replay._sha(raw)}  protocol.json\n")
            loaded = replay.load_frozen_protocol(path)
            self.assertEqual(loaded, protocol)
            path.write_text(path.read_text()+" ")
            with self.assertRaisesRegex(ValueError, "checksum"):
                replay.load_frozen_protocol(path)


if __name__ == "__main__":
    unittest.main()
