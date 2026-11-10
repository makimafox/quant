from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
import os
import pickle
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from quant.eda.experiments.contracts import (
    DatasetSnapshotContract, ExperimentPlan, FeatureSetContract, MetricSpec, ModelSpec,
    SplitContract, TargetContract, canonical_json, content_sha256,
)
from quant.eda.experiments.examples import run_synthetic_example
from quant.eda.experiments.legacy_index import build_legacy_index
from quant.eda.experiments.registry import (
    ExperimentRegistry, RegistryConflict, aggregate_trusted_fixture_runs,
    verify_artifact_manifest, write_artifact_manifest,
)
from quant.eda.experiments.replay_audit import compare_keyed_scores, write_replay_audit
from quant.eda.experiments.synthetic import (
    FixtureGateFailure, execute_approved_synthetic_ridge, _fit_fixed_synthetic_ridge, fixture_key_digest,
    fixture_value_digest, _replay_synthetic_fixture,
)
from quant.models.offline_volatility_training import qlike


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def fixture_rows():
    return [
        {"key": {"origin": "2020-01-01", "horizon": 1}, "target": 0.04,
         "predictions": {"ewma_fixture": 0.05, "candidate_fixture": 0.06}},
        {"key": {"origin": "2020-01-02", "horizon": 1}, "target": 0.09,
         "predictions": {"ewma_fixture": 0.08, "candidate_fixture": 0.1}},
        {"key": {"origin": "2020-01-03", "horizon": 1}, "target": 0.01,
         "predictions": {"ewma_fixture": 0.02, "candidate_fixture": 0.03}},
    ]


def fixture_and_plan(created_at="2026-01-01T00:00:00Z", *, source_type="SYNTHETIC",
                     provenance_status="UNVERIFIED", target_units="variance"):
    rows = fixture_rows()
    fixture = {"classification": "SYNTHETIC_SOFTWARE_TEST", "rows": rows}
    features = FeatureSetContract(
        feature_ids=("synthetic_lagged_variance",), registry_digest=_sha("registry"),
        definitions=({"feature_id": "synthetic_lagged_variance", "formula": "fixture input",
                      "version": "1.0.0", "formula_sha256": _sha("fixture input"), "lookback": 1,
                      "lag": 1, "availability_assumption": "synthetic prior row", "source_lineage": ["fixture"],
                      "fold_local_transform": "none", "missing_policy": "reject", "clipping_policy": "none"},),
        applicable_assets=("SYNTHETIC",), source_lineage=("synthetic fixture",),
        fold_local_transformations=("none",), missing_data_policy="reject", clipping_policy="none")
    dataset = DatasetSnapshotContract(
        source_type=source_type, source_identity="synthetic_fixture_v1", namespace="tests",
        instrument_id="SYNTHETIC_ASSET", interval="1D", observation_semantics="ordered synthetic rows",
        schema_signature=_sha("schema"), ordered_key_digest=fixture_key_digest(rows),
        ordered_value_digest=fixture_value_digest(rows), adapter_digest=_sha("fixture-generator"),
        snapshot_id="fixture-001", row_count=len(rows), date_bounds=("2020-01-01", "2020-01-03"),
        acquisition_time=None, acquisition_time_provenance="UNKNOWN", acquisition_time_confidence=None,
        access_time=None, access_time_provenance="UNKNOWN", access_time_confidence=None,
        provenance_status=provenance_status,
        provenance_confidence=None)
    target = TargetContract(
        task="variance_fixture", target_id="forward_variance_1", formula="fixture y",
        target_kind="variance", units=target_units, horizons=(1,), horizon_unit="native_observations",
        origin_semantics="synthetic key origin", target_interval_semantics="next synthetic row",
        native_observation_order="fixture order", maturity_rule="all labels supplied in fixture",
        leakage_constraints=("fixture-only",), source_fingerprint=_sha("synthetic target"))
    split = SplitContract(split_id="fixture-split-v1", folds=({
        "fold_id": "fold-0", "train_start": "2019-12-01", "train_end": "2019-12-31",
        "validation_start": "2020-01-01", "validation_end": "2020-01-03",
        "train_key_digest": _sha("train"), "validation_key_digest": _sha("valid")},),
        fold_membership_digest=_sha("fold membership"), purge_observations=1,
        embargo_observations=0, provenance="synthetic fixture split")
    model_digest = content_sha256(features)
    models = tuple(ModelSpec(model_id=name, role=role, feature_contract_sha256=model_digest,
                             configuration={"fixture_forecasts": True}, random_seeds=(1,),
                             environment_fingerprint=_sha("environment"), fit_restrictions=("no real data",),
                             code_digest=_sha("scorer"))
                   for name, role in (("ewma_fixture", "baseline"), ("candidate_fixture", "synthetic_fixture")))
    metric = MetricSpec(metric_id="QLIKE_FIXTURE", formula="log(prediction)+target/prediction",
                        target_only_constant="omitted; common across model comparisons",
                        target_units=target_units, prediction_units=target_units, variance_floor=1e-12,
                        clipping_rule="max(prediction, floor); inputs must be finite and positive",
                        key_columns=("origin", "horizon"), row_or_aggregate="row", fold_weighting="not pooled",
                        paired_comparison="same composite keys only", uncertainty_method="none")
    plan = ExperimentPlan(dataset=dataset, target=target, features=features, split=split,
                          models=models, metric=metric, hypothesis="validate deterministic fixture replay",
                          research_budget={"max_fits": 0, "fixture_rows": len(rows)}, research_phase="synthetic_test",
                          permitted_operations=("synthetic_fixture_score_replay",),
                          stop_conditions=("source fingerprint mismatch", "duplicate keys", "unsupported values"),
                          author_id="plan-author", created_at=created_at)
    return plan, fixture


def approved_registry(root, plan):
    registry = ExperimentRegistry(root)
    registered = registry.register(plan)
    digest = registered["plan_sha256"]
    registry.transition(digest, "FROZEN", actor_id="plan-author")
    registry.record_review(digest, reviewer_id="independent-reviewer", verdict="PASS",
                           evidence_reference="synthetic fixture contract review",
                           scope=("contracts", "keys", "metric replay"))
    registry.transition(digest, "APPROVED_FOR_SEPARATE_EXECUTION", actor_id="independent-approver",
                        approval_reference="SYNTHETIC_TEST_HARNESS_ONLY")
    return registry, digest


def _concurrent_execute_worker(registry_root, plan, rows, output_root, barrier, result_queue):
    from quant.eda.experiments import synthetic
    from quant.eda.experiments.registry import ExperimentRegistry
    calls = {"fit": 0}
    original = synthetic._fit_fixed_synthetic_ridge
    def counted_fit(*args, **kwargs):
        calls["fit"] += 1
        return original(*args, **kwargs)
    synthetic._fit_fixed_synthetic_ridge = counted_fit
    barrier.wait(timeout=20)
    try:
        result = synthetic.execute_approved_synthetic_ridge(
            plan, plan.plan_sha256, rows, ExperimentRegistry(registry_root), output_root)
        result_queue.put({"status": result["results"]["status"],
                          "fit_calls": result["results"]["fit_result"]["fit_calls"],
                          "fitter_invocations": calls["fit"]})
    except Exception as exc:
        result_queue.put({"status": type(exc).__name__, "fit_calls": calls["fit"], "error": str(exc)})


def _concurrent_archive_worker(registry_root, plan_sha256, manifest_digest, barrier, result_queue):
    from quant.eda.experiments.registry import ExperimentRegistry
    registry = ExperimentRegistry(registry_root)
    barrier.wait(timeout=20)
    try:
        registry.transition(plan_sha256, "ARCHIVED", actor_id=f"archiver-{os.getpid()}",
                            decision=f"MANIFEST_SHA256:{manifest_digest}")
        result_queue.put("ARCHIVED")
    except Exception as exc:
        result_queue.put(type(exc).__name__)


def causal_rows(count=50, *, future_available_at_index=None):
    rows = []
    for i in range(count):
        stamp = f"2020-01-{(i // 24) + 1:02d}T{i % 24:02d}:00:00Z"
        available = "2021-01-01T00:00:00Z" if i == future_available_at_index else stamp
        rows.append({"key": {"observation_index": i}, "observed_at": stamp,
                     "available_at": available, "return": 0.01 * ((i % 7) - 3)})
    return rows


def causal_plan(rows):
    from quant.eda.experiments.causal import (
        FEATURE_FORMULA, FOLD_MEMBERSHIP_DIGEST_SCHEMA, SYNTHETIC_RAW_SCHEMA_SHA256, TARGET_FORMULA,
    )
    features = FeatureSetContract(
        feature_ids=("rolling_mean_squared_return",), registry_digest=_sha("causal-registry"),
        definitions=({"feature_id": "rolling_mean_squared_return", "formula": FEATURE_FORMULA,
                     "version": "1.0.0", "formula_sha256": _sha(FEATURE_FORMULA), "lookback": 3,
                     "lag": 0, "availability_assumption": "available_at<=origin_time",
                     "source_lineage": ["synthetic raw returns"], "fold_local_transform": "none",
                     "missing_policy": "reject", "clipping_policy": "none"},),
        applicable_assets=("SYNTHETIC",), source_lineage=("synthetic fixture",),
        fold_local_transformations=("none",), missing_data_policy="reject", clipping_policy="none")
    fold = {"fold_id": "causal-fold-1", "train_start": rows[2]["observed_at"],
            "train_end": rows[27]["observed_at"], "validation_start": rows[31]["observed_at"],
            "validation_end": rows[40]["observed_at"],
            "train_key_digest": content_sha256([rows[i]["key"] for i in range(2, 28)]),
            "validation_key_digest": content_sha256([rows[i]["key"] for i in range(31, 41)]),
            "train_origin_indices": list(range(2, 28)),
            "purge_origin_indices": [28, 29, 30], "validation_origin_indices": list(range(31, 41)),
            "inner_train_origin_indices": list(range(2, 15)), "inner_purge_origin_indices": [15, 16, 17],
            "inner_validation_origin_indices": list(range(18, 27))}
    outer_membership = {"fold_id": fold["fold_id"],
                        "train_keys": [rows[i]["key"] for i in fold["train_origin_indices"]],
                        "purge_keys": [rows[i]["key"] for i in fold["purge_origin_indices"]],
                        "validation_keys": [rows[i]["key"] for i in fold["validation_origin_indices"]]}
    inner_membership = {"fold_id": fold["fold_id"],
                        "train_keys": [rows[i]["key"] for i in fold["inner_train_origin_indices"]],
                        "purge_keys": [rows[i]["key"] for i in fold["inner_purge_origin_indices"]],
                        "validation_keys": [rows[i]["key"] for i in fold["inner_validation_origin_indices"]]}
    membership_digest = content_sha256({"schema": FOLD_MEMBERSHIP_DIGEST_SCHEMA,
                                        "folds": [{"fold_id": fold["fold_id"],
                                                   "outer": outer_membership,
                                                   "inner": inner_membership}]})
    split = SplitContract("causal-split-v1", (fold,), membership_digest,
                          purge_observations=3, embargo_observations=0, provenance="frozen synthetic indices")
    dataset = DatasetSnapshotContract(
        source_type="SYNTHETIC", source_identity="synthetic-causal-fixture-v1", namespace="tests",
        instrument_id="SYNTHETIC", interval="1h", observation_semantics="ordered synthetic returns",
        schema_signature=SYNTHETIC_RAW_SCHEMA_SHA256,
        ordered_key_digest=content_sha256([row["key"] for row in rows]),
        ordered_value_digest=content_sha256(rows), adapter_digest=_sha("causal-adapter"),
        snapshot_id="causal-fixture-50", row_count=len(rows),
        date_bounds=(rows[0]["observed_at"], rows[-1]["observed_at"]),
        acquisition_time=None, acquisition_time_provenance="UNKNOWN", acquisition_time_confidence=None,
        access_time=None, access_time_provenance="UNKNOWN", access_time_confidence=None,
        provenance_status="UNVERIFIED")
    target = TargetContract("synthetic_variance", "forward_variance_1", TARGET_FORMULA, "variance",
                            "synthetic_variance", (1,), "native_observations", "row t",
                            "next h returns", "ordered observations", "all next rows available",
                            ("strictly future target",), dataset.ordered_value_digest)
    metric = MetricSpec("QLIKE", "log(prediction)+target/prediction", "none", "synthetic_variance",
                        "synthetic_variance", 1e-12, "positive predictions", ("observation_index",),
                        "row", "per row", "same key", "none")
    model = ModelSpec("ridge", "candidate", content_sha256(features), {"family": "ridge", "alpha": 1.0}, (1,),
                      _sha("environment"), ("synthetic only",), _sha("ridge-code"))
    return ExperimentPlan(dataset, target, features, split, (model,), metric,
                          "synthetic causal runner boundary", {"max_fits": 1}, "synthetic_test",
                          ("synthetic_causal_ridge_fit",), ("invalid raw fixture",), "causal-author",
                          "2026-01-01T00:00:00Z")


class Phase35ContractTests(unittest.TestCase):
    def test_canonicalization_stable_for_key_order_and_timezone_equivalence(self):
        self.assertEqual(canonical_json({"b": 2, "a": 1}), canonical_json({"a": 1, "b": 2}))
        self.assertEqual(canonical_json(datetime.fromisoformat("2026-01-01T08:00:00+08:00")),
                         canonical_json(datetime.fromisoformat("2026-01-01T00:00:00+00:00")))
        self.assertNotEqual(content_sha256({"x": 1}), content_sha256({"x": 2}))
        with self.assertRaises(ValueError):
            canonical_json(float("nan"))

    def test_plan_identity_normalizes_timezone_offset(self):
        p1, _ = fixture_and_plan("2026-01-01T08:00:00+08:00")
        p2, _ = fixture_and_plan("2026-01-01T00:00:00Z")
        self.assertEqual(p1.plan_sha256, p2.plan_sha256)

    def test_snapshot_identity_normalizes_clock_timezone_representation(self):
        from dataclasses import replace
        plan, _ = fixture_and_plan()
        a = replace(plan.dataset, acquisition_time="2026-01-01T08:00:00+08:00",
                    acquisition_time_provenance="UNVERIFIED", acquisition_time_confidence=0.5)
        b = replace(plan.dataset, acquisition_time="2026-01-01T00:00:00Z",
                    acquisition_time_provenance="UNVERIFIED", acquisition_time_confidence=0.5)
        self.assertEqual(a.input_signature, b.input_signature)

    def test_feature_unique_ids_not_readiness_rows_and_digest_bound(self):
        plan, _ = fixture_and_plan()
        with self.assertRaises(ValueError):
            FeatureSetContract(**{**plan.features.__dict__, "feature_ids": ("x", "x")})

    def test_synthetic_clock_status_cannot_upgrade_from_unverified(self):
        plan, _ = fixture_and_plan(provenance_status="UNVERIFIED")
        self.assertEqual(plan.dataset.provenance_status, "UNVERIFIED")
        with self.assertRaises(ValueError):
            fixture_and_plan(provenance_status="VERIFIED")

    def test_target_variance_volatility_units_must_match_metric(self):
        plan, _ = fixture_and_plan()
        wrong_metric = MetricSpec(**{**plan.metric.__dict__, "prediction_units": "volatility"})
        with self.assertRaisesRegex(ValueError, "units"):
            ExperimentPlan(**{**plan.__dict__, "metric": wrong_metric})

    def test_frozen_qlike_floor_and_support_rules(self):
        import math
        self.assertAlmostEqual(float(qlike(__import__("numpy").array([0.0]),
                                           __import__("numpy").array([1e-20]))[0]), math.log(1e-12))
        for prediction in (0.0, -1.0, float("inf")):
            with self.subTest(prediction=prediction), self.assertRaises(ValueError):
                qlike(__import__("numpy").array([0.1]), __import__("numpy").array([prediction]))

    def test_uncertainty_contract_requires_rng_and_resampling_details(self):
        plan, _ = fixture_and_plan()
        with self.assertRaisesRegex(ValueError, "freeze RNG"):
            MetricSpec(**{**plan.metric.__dict__, "uncertainty_method": "moving_block_bootstrap"})

    def test_fold_boundary_overlap_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            SplitContract("bad", ({"fold_id": "f", "train_start": "2020-01-01", "train_end": "2020-01-02",
                                   "validation_start": "2020-01-02", "validation_end": "2020-01-03",
                                   "train_key_digest": _sha("a"), "validation_key_digest": _sha("b")},),
                          _sha("f"), 0, 0, "test")


class Phase35RegistryTests(unittest.TestCase):
    def test_two_processes_execute_one_approved_attempt_once(self):
        ctx = multiprocessing.get_context("fork")
        with tempfile.TemporaryDirectory() as td:
            rows = causal_rows(); plan = causal_plan(rows)
            registry_root, runs_root = Path(td) / "registry", Path(td) / "runs"
            reg, digest = approved_registry(registry_root, plan)
            barrier, queue = ctx.Barrier(2), ctx.Queue()
            workers = [ctx.Process(target=_concurrent_execute_worker,
                                   args=(registry_root, plan, rows, runs_root, barrier, queue))
                       for _ in range(2)]
            for worker in workers: worker.start()
            for worker in workers: worker.join(30)
            self.assertTrue(all(not worker.is_alive() for worker in workers))
            results = [queue.get(timeout=5) for _ in workers]
            self.assertEqual(sum(result["status"] == "COMPLETED" for result in results), 1)
            self.assertEqual(sum(result["fit_calls"] for result in results), 1)
            self.assertEqual(reg.state(digest), "COMPLETED")
            self.assertEqual(len([path for path in runs_root.iterdir() if path.is_dir()]), 1)

    def test_two_processes_archive_one_verified_identity(self):
        ctx = multiprocessing.get_context("fork")
        with tempfile.TemporaryDirectory() as td:
            plan, fixture = fixture_and_plan()
            registry_root = Path(td) / "registry"
            reg, digest = approved_registry(registry_root, plan)
            replay = _replay_synthetic_fixture(plan, digest, fixture, reg, Path(td) / "runs")
            run_dir = Path(replay["run_dir"])
            manifest_digest = hashlib.sha256((run_dir / "manifest.json").read_bytes()).hexdigest()
            reg.record_run_review(digest, reviewer_id="post-run-reviewer", verdict="PASS",
                                  evidence_reference="cross-process archive test",
                                  manifest_sha256=manifest_digest, run_directory=run_dir)
            barrier, queue = ctx.Barrier(2), ctx.Queue()
            workers = [ctx.Process(target=_concurrent_archive_worker,
                                   args=(registry_root, digest, manifest_digest, barrier, queue))
                       for _ in range(2)]
            for worker in workers: worker.start()
            for worker in workers: worker.join(30)
            self.assertTrue(all(not worker.is_alive() for worker in workers))
            results = [queue.get(timeout=5) for _ in workers]
            self.assertEqual(results.count("ARCHIVED"), 1)
            self.assertEqual(reg.state(digest), "ARCHIVED")
            events = reg._verify_events(reg._plan_dir(digest))
            self.assertEqual(sum(event.get("state") == "ARCHIVED" for event in events), 1)

    def test_registration_crash_after_plan_write_recovers_in_fresh_process(self):
        with tempfile.TemporaryDirectory() as td:
            plan, _ = fixture_and_plan(); frozen = Path(td) / "plan.pickle"
            frozen.write_bytes(pickle.dumps(plan))
            child = r'''import os, sys, pickle
from pathlib import Path
from quant.eda.experiments.registry import ExperimentRegistry
plan = pickle.loads(Path(sys.argv[2]).read_bytes())
registry = ExperimentRegistry(sys.argv[1])
registry._append_event = lambda *_args, **_kwargs: os._exit(81)
registry.register(plan)
'''
            proc = subprocess.run([sys.executable, "-c", child, td, str(frozen)], cwd=Path.cwd(),
                                  env={**os.environ, "PYTHONPATH": "src:."}, capture_output=True,
                                  text=True, timeout=30)
            self.assertEqual(proc.returncode, 81, proc.stderr)
            reopened = ExperimentRegistry(td)
            recovered = reopened.register(plan)
            self.assertEqual(recovered["status"], "RECOVERED_REGISTRATION")
            self.assertEqual(reopened.state(plan.plan_sha256), "DRAFT")

    def test_crash_after_approval_before_validation_retries_approved_plan(self):
        with tempfile.TemporaryDirectory() as td:
            rows = causal_rows(); plan = causal_plan(rows)
            registry_root, runs_root = Path(td) / "registry", Path(td) / "runs"
            reg = ExperimentRegistry(registry_root)
            digest = reg.register(plan)["plan_sha256"]
            reg.transition(digest, "FROZEN", actor_id=plan.author_id)
            reg.record_review(digest, reviewer_id="independent-reviewer", verdict="PASS",
                              evidence_reference="frozen synthetic plan", scope=("causal",))
            child = r'''import os, sys
from quant.eda.experiments.registry import ExperimentRegistry
registry = ExperimentRegistry(sys.argv[1])
registry.transition(sys.argv[2], "APPROVED_FOR_SEPARATE_EXECUTION", actor_id="independent-approver",
    approval_reference="crash-boundary-test")
os._exit(82)
'''
            proc = subprocess.run([sys.executable, "-c", child, str(registry_root), digest],
                                  cwd=Path.cwd(), env={**os.environ, "PYTHONPATH": "src:."},
                                  capture_output=True, text=True, timeout=30)
            self.assertEqual(proc.returncode, 82, proc.stderr)
            reopened = ExperimentRegistry(registry_root)
            self.assertEqual(reopened.state(digest), "APPROVED_FOR_SEPARATE_EXECUTION")
            run = execute_approved_synthetic_ridge(plan, digest, rows, reopened, runs_root)
            self.assertEqual(run["results"]["fit_result"]["fit_calls"], 1)
            self.assertEqual(reopened.state(digest), "COMPLETED")

    def test_idempotent_registration_and_content_addressed_amendment(self):
        with tempfile.TemporaryDirectory() as td:
            plan, _ = fixture_and_plan()
            reg = ExperimentRegistry(td)
            self.assertEqual(reg.register(plan)["status"], "REGISTERED")
            self.assertEqual(reg.register(plan)["status"], "IDEMPOTENT_REPLAY")
            amended, _ = fixture_and_plan("2026-01-02T00:00:00Z")
            from dataclasses import replace
            amended = replace(amended, supersedes_plan_sha256=plan.plan_sha256)
            self.assertNotEqual(reg.register(amended)["plan_sha256"], plan.plan_sha256)

    def test_stopped_negative_state_is_retained_and_terminal(self):
        with tempfile.TemporaryDirectory() as td:
            plan, _ = fixture_and_plan(); reg = ExperimentRegistry(td)
            digest = reg.register(plan)["plan_sha256"]
            reg.transition(digest, "STOPPED", actor_id=plan.author_id, decision="frozen stop condition")
            self.assertEqual(reg.register(plan)["state"], "STOPPED")
            with self.assertRaises(RegistryConflict):
                reg.transition(digest, "DRAFT", actor_id=plan.author_id)

    def test_approval_requires_distinct_reviewer_and_explicit_reference(self):
        with tempfile.TemporaryDirectory() as td:
            plan, _ = fixture_and_plan()
            reg = ExperimentRegistry(td); digest = reg.register(plan)["plan_sha256"]
            reg.transition(digest, "FROZEN", actor_id=plan.author_id)
            with self.assertRaises(PermissionError):
                reg.transition(digest, "APPROVED_FOR_SEPARATE_EXECUTION", actor_id=plan.author_id,
                               approval_reference="same-person")
            with self.assertRaises(ValueError):
                reg.transition(digest, "APPROVED_FOR_SEPARATE_EXECUTION", actor_id="different")
            reg.record_review(digest, reviewer_id="reviewer", verdict="PASS",
                              evidence_reference="review evidence", scope=("contracts",))
            with self.assertRaises(PermissionError):
                reg.transition(digest, "APPROVED_FOR_SEPARATE_EXECUTION", actor_id="reviewer",
                               approval_reference="reviewer cannot self-approve")

    def test_illegal_transition_and_event_tamper_are_detected(self):
        with tempfile.TemporaryDirectory() as td:
            plan, _ = fixture_and_plan(); reg = ExperimentRegistry(td)
            digest = reg.register(plan)["plan_sha256"]
            with self.assertRaises(RegistryConflict):
                reg.transition(digest, "RUNNING", actor_id="runner")
            event_path = Path(td) / "plans" / digest / "events.jsonl"
            event_path.write_text(event_path.read_text().replace("DRAFT", "FAILED"))
            with self.assertRaises(RegistryConflict):
                reg.state(digest)

    def test_concurrent_identical_registration_is_idempotent(self):
        with tempfile.TemporaryDirectory() as td:
            plan, _ = fixture_and_plan(); reg = ExperimentRegistry(td)
            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(lambda _: reg.register(plan), range(8)))
            self.assertEqual({result["plan_sha256"] for result in results}, {plan.plan_sha256})
            self.assertEqual({result["status"] for result in results}, {"REGISTERED", "IDEMPOTENT_REPLAY"})

    def test_archive_digest_must_match_post_run_review(self):
        with tempfile.TemporaryDirectory() as td:
            plan, fixture = fixture_and_plan()
            reg, digest = approved_registry(Path(td) / "registry", plan)
            replay = _replay_synthetic_fixture(plan, digest, fixture, reg, Path(td) / "runs")
            manifest_bytes = (Path(replay["run_dir"]) / "manifest.json").read_bytes()
            manifest_digest = hashlib.sha256(manifest_bytes).hexdigest()
            reg.record_run_review(digest, reviewer_id="post-run-reviewer", verdict="PASS",
                                  evidence_reference="isolated synthetic bundle review",
                                  manifest_sha256=manifest_digest, run_directory=replay["run_dir"])
            with self.assertRaisesRegex(RegistryConflict, "differs from the passing run review"):
                reg.transition(digest, "ARCHIVED", actor_id="independent-archiver",
                               decision=f"MANIFEST_SHA256:{_sha('unrelated manifest')}")
            reg.transition(digest, "ARCHIVED", actor_id="independent-archiver",
                           decision=f"MANIFEST_SHA256:{manifest_digest}")
            self.assertEqual(reg.state(digest), "ARCHIVED")
            with self.assertRaises(RegistryConflict):
                reg.transition(digest, "ARCHIVED", actor_id="independent-archiver",
                               decision=f"MANIFEST_SHA256:{manifest_digest}")

    def test_archive_promotes_immutable_verified_copy_across_source_race(self):
        with tempfile.TemporaryDirectory() as td:
            plan, fixture = fixture_and_plan()
            reg, digest = approved_registry(Path(td) / "registry", plan)
            replay = _replay_synthetic_fixture(plan, digest, fixture, reg, Path(td) / "runs")
            source = Path(replay["run_dir"])
            reviewed_result = (source / "results.json").read_bytes()
            manifest_bytes = (source / "manifest.json").read_bytes()
            manifest_digest = hashlib.sha256(manifest_bytes).hexdigest()
            reg.record_run_review(digest, reviewer_id="post-run-reviewer", verdict="PASS",
                                  evidence_reference="immutable synthetic archive check",
                                  manifest_sha256=manifest_digest, run_directory=source)
            original_rename = __import__("os").rename
            raced = {"done": False}
            def mutate_source_at_atomic_promotion(src, dst):
                if not raced["done"]:
                    (source / "results.json").write_text("source changed after verified staging")
                    raced["done"] = True
                return original_rename(src, dst)
            with patch("quant.eda.experiments.registry.os.rename", side_effect=mutate_source_at_atomic_promotion):
                reg.transition(digest, "ARCHIVED", actor_id="independent-archiver",
                               decision=f"MANIFEST_SHA256:{manifest_digest}")
            self.assertTrue(raced["done"])
            events = reg._verify_events(reg._plan_dir(digest))
            archive_event = [event for event in events if event.get("state") == "ARCHIVED"][-1]
            archived = Path(archive_event["archive_directory"])
            self.assertEqual((archived / "results.json").read_bytes(), reviewed_result)
            self.assertTrue((archived.stat().st_mode & 0o222) == 0)
            self.assertEqual(reg.state(digest), "ARCHIVED")

    def test_archived_copy_drift_invalidates_registry_state(self):
        with tempfile.TemporaryDirectory() as td:
            plan, fixture = fixture_and_plan()
            reg, digest = approved_registry(Path(td) / "registry", plan)
            replay = _replay_synthetic_fixture(plan, digest, fixture, reg, Path(td) / "runs")
            source = Path(replay["run_dir"])
            manifest_digest = hashlib.sha256((source / "manifest.json").read_bytes()).hexdigest()
            reg.record_run_review(digest, reviewer_id="post-run-reviewer", verdict="PASS",
                                  evidence_reference="archived copy integrity", manifest_sha256=manifest_digest,
                                  run_directory=source)
            reg.transition(digest, "ARCHIVED", actor_id="independent-archiver",
                           decision=f"MANIFEST_SHA256:{manifest_digest}")
            archive_event = [event for event in reg._verify_events(reg._plan_dir(digest))
                             if event.get("state") == "ARCHIVED"][-1]
            archived = Path(archive_event["archive_directory"])
            result_path = archived / "results.json"
            result_path.chmod(0o644); result_path.write_text("tampered after archive")
            with self.assertRaisesRegex(RegistryConflict, "archived run"):
                reg.state(digest)

    def test_archive_promotion_crash_before_event_commit_recovers_from_copy(self):
        with tempfile.TemporaryDirectory() as td:
            plan, fixture = fixture_and_plan()
            registry_root = Path(td) / "registry"
            reg, digest = approved_registry(registry_root, plan)
            replay = _replay_synthetic_fixture(plan, digest, fixture, reg, Path(td) / "runs")
            run_dir = Path(replay["run_dir"])
            manifest_digest = hashlib.sha256((run_dir / "manifest.json").read_bytes()).hexdigest()
            reg.record_run_review(digest, reviewer_id="post-run-reviewer", verdict="PASS",
                                  evidence_reference="archive crash recovery fixture",
                                  manifest_sha256=manifest_digest, run_directory=run_dir)
            child = r'''import os, sys
from quant.eda.experiments.registry import ExperimentRegistry
root, digest, manifest = sys.argv[1:]
registry = ExperimentRegistry(root)
original = registry._append_event
def crash_before_archive_event(plan_dir, fields):
    if fields.get("state") == "ARCHIVED": os._exit(79)
    original(plan_dir, fields)
registry._append_event = crash_before_archive_event
registry.transition(digest, "ARCHIVED", actor_id="independent-archiver",
                    decision=f"MANIFEST_SHA256:{manifest}")
'''
            proc = subprocess.run([sys.executable, "-c", child, str(registry_root), digest, manifest_digest],
                                  cwd=Path.cwd(), env={**os.environ, "PYTHONPATH": "src:."},
                                  capture_output=True, text=True, timeout=30)
            self.assertEqual(proc.returncode, 79, proc.stderr)
            reopened = ExperimentRegistry(registry_root)
            self.assertEqual(reopened.state(digest), "COMPLETED")
            archive_copy = registry_root / "archives" / digest / manifest_digest
            self.assertTrue((archive_copy / "manifest.json").is_file())
            reopened.transition(digest, "ARCHIVED", actor_id="independent-archiver",
                                decision=f"MANIFEST_SHA256:{manifest_digest}")
            self.assertEqual(reopened.state(digest), "ARCHIVED")
            events = reopened._verify_events(reopened._plan_dir(digest))
            self.assertEqual(sum(event.get("state") == "ARCHIVED" for event in events), 1)

    def test_run_review_binds_actual_directory_and_rechecks_before_archive(self):
        with tempfile.TemporaryDirectory() as td:
            plan, fixture = fixture_and_plan()
            reg, digest = approved_registry(Path(td) / "registry", plan)
            replay = _replay_synthetic_fixture(plan, digest, fixture, reg, Path(td) / "runs")
            run_dir = Path(replay["run_dir"])
            manifest_bytes = (run_dir / "manifest.json").read_bytes()
            manifest_digest = hashlib.sha256(manifest_bytes).hexdigest()
            mismatched_dir = run_dir.with_name(run_dir.name + "-foreign")
            run_dir.rename(mismatched_dir)
            with self.assertRaisesRegex(RegistryConflict, "results, directory identity"):
                reg.record_run_review(digest, reviewer_id="post-run-reviewer", verdict="PASS",
                                      evidence_reference="foreign run directory",
                                      manifest_sha256=manifest_digest, run_directory=mismatched_dir)
            mismatched_dir.rename(run_dir)
            with self.assertRaisesRegex(RegistryConflict, "actual run directory"):
                reg.record_run_review(digest, reviewer_id="post-run-reviewer", verdict="PASS",
                                      evidence_reference="stale producer assertion",
                                      manifest_sha256=_sha("stale"), run_directory=run_dir)
            reg.record_run_review(digest, reviewer_id="post-run-reviewer", verdict="PASS",
                                  evidence_reference="independent synthetic bundle review",
                                  manifest_sha256=manifest_digest, run_directory=run_dir)
            (run_dir / "results.json").write_text("edited after review", encoding="utf-8")
            with self.assertRaisesRegex(RegistryConflict, "no longer verifies"):
                reg.transition(digest, "ARCHIVED", actor_id="independent-archiver",
                               decision=f"MANIFEST_SHA256:{manifest_digest}")
            self.assertEqual(reg.state(digest), "COMPLETED")

    def test_manifest_rejects_noncanonical_bytes_and_unsafe_path_forms(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "payload.txt").write_text("payload", encoding="utf-8")
            manifest = write_artifact_manifest(root)
            (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not canonical"):
                verify_artifact_manifest(root, manifest)
            with self.assertRaisesRegex(ValueError, "unsafe artifact path"):
                verify_artifact_manifest(root, {**manifest, "artifacts": {"../payload.txt": {"bytes": 7,
                    "sha256": hashlib.sha256(b"payload").hexdigest()}}})

    def test_manifest_rejects_symlink_escape_and_symlink_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td); root = base / "bundle"; root.mkdir()
            outside = base / "outside.txt"; outside.write_text("outside", encoding="utf-8")
            link = root / "payload.txt"; link.symlink_to(outside)
            manifest = {"schema_version":"1.0.0", "manifest_excludes_itself":True,
                        "artifacts":{"payload.txt":{"bytes":7,
                        "sha256":hashlib.sha256(b"outside").hexdigest()}}}
            from quant.eda.experiments.contracts import canonical_json
            (root / "manifest.json").write_text(canonical_json(manifest) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "escapes or links outside root"):
                verify_artifact_manifest(root, manifest)
            link.unlink(); (root / "payload.txt").write_text("inside", encoding="utf-8")
            outside_manifest = base / "outside_manifest.json"
            outside_manifest.write_text(canonical_json(manifest) + "\n", encoding="utf-8")
            (root / "manifest.json").unlink(); (root / "manifest.json").symlink_to(outside_manifest)
            with self.assertRaisesRegex(ValueError, "manifest file cannot be a symlink"):
                verify_artifact_manifest(root, manifest)

    def test_process_crash_leaves_running_partial_run_without_fresh_process_recovery(self):
        with tempfile.TemporaryDirectory() as td:
            plan, fixture = fixture_and_plan()
            registry_root, runs_root = Path(td) / "registry", Path(td) / "runs"
            reg, digest = approved_registry(registry_root, plan)
            fixture_path = Path(td) / "frozen_fixture.pickle"
            fixture_path.write_bytes(pickle.dumps((plan, fixture)))
            child = r'''import os, sys
from pathlib import Path
import pickle
from quant.eda.experiments import synthetic
from quant.eda.experiments.registry import ExperimentRegistry
root = Path(sys.argv[1]); runs = Path(sys.argv[2])
plan, fixture = pickle.loads(Path(sys.argv[3]).read_bytes())
registry = ExperimentRegistry(root)
original = synthetic._write
def crash_on_fixture(path, value):
    if path.name == "fixture.json":
        os._exit(77)
    original(path, value)
synthetic._write = crash_on_fixture
synthetic._replay_synthetic_fixture(plan, plan.plan_sha256, fixture, registry, runs)
'''
            proc = subprocess.run([sys.executable, "-c", child, str(registry_root), str(runs_root), str(fixture_path)],
                                  cwd=Path.cwd(), env={**os.environ, "PYTHONPATH": "src:."},
                                  capture_output=True, text=True, timeout=30)
            self.assertEqual(proc.returncode, 77, proc.stderr)
            reopened = ExperimentRegistry(registry_root)
            self.assertEqual(reopened.state(digest), "RUNNING")
            run_dirs = [path for path in runs_root.iterdir() if path.is_dir()]
            self.assertEqual(len(run_dirs), 1)
            self.assertTrue((run_dirs[0] / "plan.json").is_file())
            self.assertFalse((run_dirs[0] / "manifest.json").exists())
            recovery = reopened.recover_interrupted_attempt(digest)
            self.assertEqual(recovery["status"], "QUARANTINED")
            with self.assertRaisesRegex(FixtureGateFailure, "not explicitly approved"):
                _replay_synthetic_fixture(plan, digest, fixture, reopened, runs_root)
            self.assertEqual(reopened.state(digest), "QUARANTINED")


class Phase35SyntheticRunnerTests(unittest.TestCase):
    def test_only_approved_raw_runner_is_public_execution_api(self):
        from quant.eda.experiments import synthetic
        self.assertIn("execute_approved_synthetic_ridge", synthetic.__all__)
        self.assertNotIn("_replay_synthetic_fixture", synthetic.__all__)
        self.assertNotIn("_fit_fixed_synthetic_ridge", synthetic.__all__)
        self.assertFalse(hasattr(synthetic, "replay_synthetic_fixture"))
        self.assertFalse(hasattr(synthetic, "fit_synthetic_ridge_fixture"))

    def test_approved_causal_runner_process_crash_leaves_unresolved_running_attempt(self):
        with tempfile.TemporaryDirectory() as td:
            rows = causal_rows(); plan = causal_plan(rows)
            registry_root, runs_root = Path(td) / "registry", Path(td) / "runs"
            reg, digest = approved_registry(registry_root, plan)
            frozen_inputs = Path(td) / "inputs.pickle"
            frozen_inputs.write_bytes(pickle.dumps((plan, rows)))
            child = r'''import os, sys, pickle
from pathlib import Path
from quant.eda.experiments import synthetic
from quant.eda.experiments.registry import ExperimentRegistry
plan, rows = pickle.loads(Path(sys.argv[3]).read_bytes())
original = synthetic._write
def crash(path, value):
    if path.name == "causality_trace.json": os._exit(78)
    original(path, value)
synthetic._write = crash
synthetic.execute_approved_synthetic_ridge(plan, plan.plan_sha256, rows,
    ExperimentRegistry(sys.argv[1]), sys.argv[2])
'''
            proc = subprocess.run([sys.executable, "-c", child, str(registry_root), str(runs_root), str(frozen_inputs)],
                                  cwd=Path.cwd(), env={**os.environ, "PYTHONPATH": "src:."},
                                  capture_output=True, text=True, timeout=30)
            self.assertEqual(proc.returncode, 78, proc.stderr)
            reopened = ExperimentRegistry(registry_root)
            self.assertEqual(reopened.state(digest), "RUNNING")
            attempts = [path for path in runs_root.iterdir() if path.is_dir()]
            self.assertEqual(len(attempts), 1)
            self.assertTrue((attempts[0] / "raw_fixture.json").is_file())
            self.assertFalse((attempts[0] / "results.json").exists())
            self.assertFalse((attempts[0] / "manifest.json").exists())
            recovery = reopened.recover_interrupted_attempt(digest)
            self.assertEqual(recovery["status"], "QUARANTINED")
            with self.assertRaisesRegex(FixtureGateFailure, "not explicitly approved"):
                execute_approved_synthetic_ridge(plan, digest, rows, reopened, runs_root)
            self.assertEqual(reopened.state(digest), "QUARANTINED")

    def test_approved_causal_runner_crash_after_result_persist_quarantines_attempt(self):
        with tempfile.TemporaryDirectory() as td:
            rows = causal_rows(); plan = causal_plan(rows)
            registry_root, runs_root = Path(td) / "registry", Path(td) / "runs"
            reg, digest = approved_registry(registry_root, plan)
            frozen_inputs = Path(td) / "inputs.pickle"
            frozen_inputs.write_bytes(pickle.dumps((plan, rows)))
            child = r'''import os, sys, pickle
from pathlib import Path
from quant.eda.experiments import synthetic
from quant.eda.experiments.registry import ExperimentRegistry
plan, rows = pickle.loads(Path(sys.argv[3]).read_bytes())
registry = ExperimentRegistry(sys.argv[1]); original = registry.transition
def crash_after_result(plan_sha256, new_state, **kwargs):
    if new_state == "COMPLETED": os._exit(80)
    return original(plan_sha256, new_state, **kwargs)
registry.transition = crash_after_result
synthetic.execute_approved_synthetic_ridge(plan, plan.plan_sha256, rows, registry, sys.argv[2])
'''
            proc = subprocess.run([sys.executable, "-c", child, str(registry_root), str(runs_root), str(frozen_inputs)],
                                  cwd=Path.cwd(), env={**os.environ, "PYTHONPATH": "src:."},
                                  capture_output=True, text=True, timeout=30)
            self.assertEqual(proc.returncode, 80, proc.stderr)
            reopened = ExperimentRegistry(registry_root)
            self.assertEqual(reopened.state(digest), "RUNNING")
            attempts = [path for path in runs_root.iterdir() if path.is_dir()]
            self.assertEqual(len(attempts), 1)
            self.assertTrue((attempts[0] / "results.json").is_file())
            self.assertTrue((attempts[0] / "manifest.json").is_file())
            recovery = reopened.recover_interrupted_attempt(digest)
            self.assertEqual(recovery["status"], "QUARANTINED")
            self.assertEqual(reopened.state(digest), "QUARANTINED")

    def test_approved_causal_runner_partial_result_write_is_quarantined(self):
        with tempfile.TemporaryDirectory() as td:
            rows = causal_rows(); plan = causal_plan(rows)
            registry_root, runs_root = Path(td) / "registry", Path(td) / "runs"
            reg, digest = approved_registry(registry_root, plan)
            frozen_inputs = Path(td) / "inputs.pickle"
            frozen_inputs.write_bytes(pickle.dumps((plan, rows)))
            child = r'''import os, sys, pickle
from pathlib import Path
from quant.eda.experiments import synthetic
from quant.eda.experiments.registry import ExperimentRegistry
plan, rows = pickle.loads(Path(sys.argv[3]).read_bytes())
original = synthetic._write
def crash_during_result(path, value):
    if path.name == "results.json":
        path.write_text('{"partial":')
        os._exit(83)
    original(path, value)
synthetic._write = crash_during_result
synthetic.execute_approved_synthetic_ridge(plan, plan.plan_sha256, rows,
    ExperimentRegistry(sys.argv[1]), sys.argv[2])
'''
            proc = subprocess.run([sys.executable, "-c", child, str(registry_root), str(runs_root), str(frozen_inputs)],
                                  cwd=Path.cwd(), env={**os.environ, "PYTHONPATH": "src:."},
                                  capture_output=True, text=True, timeout=30)
            self.assertEqual(proc.returncode, 83, proc.stderr)
            reopened = ExperimentRegistry(registry_root)
            self.assertEqual(reopened.state(digest), "RUNNING")
            attempt = next(path for path in runs_root.iterdir() if path.is_dir())
            self.assertEqual((attempt / "results.json").read_text(), '{"partial":')
            self.assertFalse((attempt / "manifest.json").exists())
            reopened.recover_interrupted_attempt(digest)
            self.assertEqual(reopened.state(digest), "QUARANTINED")

    def test_approved_causal_runner_validates_before_fit_and_persists_trace(self):
        with tempfile.TemporaryDirectory() as td:
            rows = causal_rows(); plan = causal_plan(rows)
            reg, digest = approved_registry(Path(td) / "registry", plan)
            run = execute_approved_synthetic_ridge(plan, digest, rows, reg, Path(td) / "runs")
            self.assertEqual(reg.state(digest), "COMPLETED")
            self.assertEqual(run["verification"]["status"], "PASS")
            trace = json.loads((Path(run["run_dir"]) / "causality_trace.json").read_text())
            result = run["results"]["fit_result"]
            self.assertEqual(trace["outer_validation_origins"], list(range(31, 41)))
            self.assertEqual(result["evaluation_row_count"], 10)
            self.assertEqual(result["fit_calls"], 1)

    def test_approved_causal_runner_rejects_injected_score_mismatch_before_results_write(self):
        with tempfile.TemporaryDirectory() as td:
            rows = causal_rows(); plan = causal_plan(rows)
            reg, digest = approved_registry(Path(td) / "registry", plan)
            original_fit = _fit_fixed_synthetic_ridge

            def corrupt_score(*args, **kwargs):
                result = original_fit(*args, **kwargs)
                result["row_scores"][0]["qlike"] += 0.01
                return result

            with patch("quant.eda.experiments.synthetic._fit_fixed_synthetic_ridge",
                       side_effect=corrupt_score):
                with self.assertRaisesRegex(FixtureGateFailure, "QLIKE differs"):
                    execute_approved_synthetic_ridge(plan, digest, rows, reg, Path(td) / "runs")
            self.assertEqual(reg.state(digest), "FAILED")
            attempts = list((Path(td) / "runs").iterdir())
            self.assertEqual(len(attempts), 1)
            self.assertFalse((attempts[0] / "results.json").exists())
            events = reg._verify_events(reg._plan_dir(digest))
            self.assertTrue(any("QLIKE differs" in (event.get("decision") or "") for event in events))

    def test_approved_causal_runner_rejects_future_feature_before_fit_or_score(self):
        with tempfile.TemporaryDirectory() as td:
            rows = causal_rows(future_available_at_index=20); plan = causal_plan(rows)
            reg, digest = approved_registry(Path(td) / "registry", plan)
            with patch("quant.eda.experiments.synthetic._fit_fixed_synthetic_ridge") as fit_spy, \
                    patch("quant.eda.experiments.synthetic.qlike") as score_spy:
                with self.assertRaisesRegex(FixtureGateFailure, "unavailable"):
                    execute_approved_synthetic_ridge(plan, digest, rows, reg, Path(td) / "runs")
            fit_spy.assert_not_called()
            score_spy.assert_not_called()
            self.assertEqual(reg.state(digest), "STOPPED")
            self.assertFalse((Path(td) / "runs").exists())

    def test_approved_causal_runner_rejects_raw_source_fingerprint_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            rows = causal_rows(); plan = causal_plan(rows)
            mutated = [dict(row) for row in rows]
            mutated[5] = {**mutated[5], "return": float(mutated[5]["return"]) + 0.001}
            reg, digest = approved_registry(Path(td) / "registry", plan)
            with patch("quant.eda.experiments.synthetic._fit_fixed_synthetic_ridge") as fit_spy, \
                    patch("quant.eda.experiments.synthetic.qlike") as score_spy:
                with self.assertRaisesRegex(FixtureGateFailure, "frozen dataset digest"):
                    execute_approved_synthetic_ridge(plan, digest, mutated, reg, Path(td) / "runs")
            fit_spy.assert_not_called()
            score_spy.assert_not_called()
            self.assertEqual(reg.state(digest), "STOPPED")
            self.assertFalse((Path(td) / "runs").exists())

    def test_approved_causal_runner_rejects_changed_fold_before_fit_or_score(self):
        from dataclasses import replace
        with tempfile.TemporaryDirectory() as td:
            rows = causal_rows(); plan = causal_plan(rows)
            changed_fold = dict(plan.split.folds[0]); changed_fold["validation_end"] = rows[41]["observed_at"]
            changed_split = replace(plan.split, folds=(changed_fold,))
            plan = replace(plan, split=changed_split)
            reg, digest = approved_registry(Path(td) / "registry", plan)
            with patch("quant.eda.experiments.synthetic._fit_fixed_synthetic_ridge") as fit_spy, \
                    patch("quant.eda.experiments.synthetic.qlike") as score_spy:
                with self.assertRaisesRegex(FixtureGateFailure, "does not match fold origin"):
                    execute_approved_synthetic_ridge(plan, digest, rows, reg, Path(td) / "runs")
            fit_spy.assert_not_called()
            score_spy.assert_not_called()
            self.assertEqual(reg.state(digest), "STOPPED")

    def test_approved_causal_runner_rejects_corrupt_purge_keys_and_unsupported_embargo(self):
        from dataclasses import replace
        cases = ("purge", "inner_purge", "duplicate_index", "out_of_order", "key_digest", "membership_digest",
                 "outer_digest", "inner_digest", "embargo")
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as td:
                rows = causal_rows(); plan = causal_plan(rows)
                fold = dict(plan.split.folds[0]); embargo = 0
                message = "outer purge indices"
                if case == "purge":
                    fold["purge_origin_indices"] = [28, 30]
                elif case == "inner_purge":
                    fold["inner_purge_origin_indices"] = [15, 17]
                    message = "inner purge indices"
                elif case == "duplicate_index":
                    fold["train_origin_indices"] = [2, 2] + list(range(4, 28))
                    message = "unique, integer and strictly ordered"
                elif case == "out_of_order":
                    fold["inner_train_origin_indices"] = list(reversed(fold["inner_train_origin_indices"]))
                    message = "unique, integer and strictly ordered"
                elif case == "key_digest":
                    fold["train_key_digest"] = _sha("wrong train keys")
                    message = "training key digest"
                elif case == "embargo":
                    embargo = 1
                    message = "nonzero embargo"
                split_kwargs = {"folds": (fold,), "embargo_observations": embargo}
                if case == "membership_digest":
                    split_kwargs["fold_membership_digest"] = _sha("stale membership")
                    message = "aggregate fold membership digest"
                elif case == "outer_digest":
                    split_kwargs["outer_split_contract_digest"] = _sha("stale outer split")
                    message = "outer split contract digest"
                elif case == "inner_digest":
                    split_kwargs["inner_split_contract_digest"] = _sha("stale inner split")
                    message = "inner split contract digest"
                split = replace(plan.split, **split_kwargs)
                plan = replace(plan, split=split)
                reg, digest = approved_registry(Path(td) / "registry", plan)
                with patch("quant.eda.experiments.synthetic._fit_fixed_synthetic_ridge") as fit_spy, \
                        patch("quant.eda.experiments.synthetic.qlike") as score_spy:
                    with self.assertRaisesRegex(FixtureGateFailure, message):
                        execute_approved_synthetic_ridge(plan, digest, rows, reg, Path(td) / "runs")
                fit_spy.assert_not_called()
                score_spy.assert_not_called()
                self.assertEqual(reg.state(digest), "STOPPED")

    def test_approved_causal_runner_denies_unapproved_direct_invocation(self):
        with tempfile.TemporaryDirectory() as td:
            rows = causal_rows(); plan = causal_plan(rows)
            reg = ExperimentRegistry(Path(td) / "registry")
            digest = reg.register(plan)["plan_sha256"]
            reg.transition(digest, "FROZEN", actor_id=plan.author_id)
            reg.record_review(digest, reviewer_id="independent-reviewer", verdict="PASS",
                              evidence_reference="synthetic plan review", scope=("causal contract",))
            with patch("quant.eda.experiments.synthetic._fit_fixed_synthetic_ridge") as fit_spy, \
                    patch("quant.eda.experiments.synthetic.qlike") as score_spy:
                with self.assertRaisesRegex(FixtureGateFailure, "not explicitly approved"):
                    execute_approved_synthetic_ridge(plan, digest, rows, reg, Path(td) / "runs")
            fit_spy.assert_not_called()
            score_spy.assert_not_called()
            self.assertFalse((Path(td) / "runs").exists())

    def test_approved_causal_runner_denies_plan_mutation_after_approval(self):
        from dataclasses import replace
        with tempfile.TemporaryDirectory() as td:
            rows = causal_rows(); plan = causal_plan(rows)
            reg, digest = approved_registry(Path(td) / "registry", plan)
            altered_target = replace(plan.target, units="changed_units")
            altered_metric = replace(plan.metric, target_units="changed_units", prediction_units="changed_units")
            altered_plan = replace(plan, target=altered_target, metric=altered_metric)
            with patch("quant.eda.experiments.synthetic._fit_fixed_synthetic_ridge") as fit_spy, \
                    patch("quant.eda.experiments.synthetic.qlike") as score_spy:
                with self.assertRaisesRegex(FixtureGateFailure, "registered frozen identity"):
                    execute_approved_synthetic_ridge(altered_plan, digest, rows, reg, Path(td) / "runs")
            fit_spy.assert_not_called()
            score_spy.assert_not_called()
            self.assertEqual(reg.state(digest), "APPROVED_FOR_SEPARATE_EXECUTION")
            self.assertFalse((Path(td) / "runs").exists())

    def test_fold_local_ridge_adapter_fits_only_explicit_synthetic_arrays(self):
        import numpy as np
        x = np.linspace(-1.0, 1.0, 40).reshape(-1, 1)
        y = 0.01 + 0.02 * (x[:, 0] + 1.0) / 2.0
        keys = [{"origin": f"synthetic-{i}", "horizon": 1} for i in range(len(y))]
        result = _fit_fixed_synthetic_ridge(
            x, y, keys, inner_folds=[(list(range(20)), list(range(20, 30)))],
            outer_train_indices=list(range(30)), outer_eval_indices=list(range(30, 40)),
            alpha=1.0, classification="SYNTHETIC_SOFTWARE_TEST", fit_budget=1)
        self.assertEqual(result["fit_calls"], 1)
        self.assertEqual(result["inner_trial_count"], 0)
        self.assertEqual(result["evaluation_row_count"], 10)
        self.assertTrue(all(row["prediction"] > 0 for row in result["row_scores"]))
        with self.assertRaises(FixtureGateFailure):
            _fit_fixed_synthetic_ridge(
                x, y, keys, inner_folds=[(list(range(20)), list(range(20, 30)))],
                outer_train_indices=list(range(30)), outer_eval_indices=list(range(30, 40)),
                alpha=1.0, classification="EXPLORATORY_DEVELOPMENT", fit_budget=1)
        with self.assertRaises(FixtureGateFailure):
            _fit_fixed_synthetic_ridge(
                x, y, keys, inner_folds=[(list(range(20)), list(range(20, 30)))],
                outer_train_indices=list(range(30)), outer_eval_indices=list(range(30, 40)),
                alpha=1.0, classification="SYNTHETIC_SOFTWARE_TEST", fit_budget=5)
        with self.assertRaisesRegex(FixtureGateFailure, "precede"):
            _fit_fixed_synthetic_ridge(
                x, y, keys, inner_folds=[(list(range(20)), list(range(20, 30)))],
                outer_train_indices=list(range(30, 40)), outer_eval_indices=list(range(20, 30)),
                alpha=1.0, classification="SYNTHETIC_SOFTWARE_TEST", fit_budget=1)

    def test_packaged_example_uses_approved_raw_causal_runner_and_event_trail(self):
        with tempfile.TemporaryDirectory() as td:
            example = run_synthetic_example(Path(td) / "example")
            run_dir = Path(example["run"]["run_dir"])
            results = json.loads((run_dir / "results.json").read_text())
            trace = json.loads((run_dir / "causality_trace.json").read_text())
            events = (Path(td) / "example" / "registry_events.jsonl").read_text().splitlines()
            self.assertEqual(results["classification"], "SYNTHETIC_SOFTWARE_VALIDATION")
            self.assertEqual(results["fit_result"]["fit_calls"], 1)
            self.assertEqual(results["fit_result"]["evaluation_row_count"], 10)
            self.assertEqual(trace["classification"], "SYNTHETIC_SOFTWARE_VALIDATION")
            self.assertEqual(json.loads((run_dir / "manifest.json").read_text())["schema_version"], "1.0.0")
            self.assertGreaterEqual(len(events), 5)
            self.assertIn("LOCAL_IDENTITY_UNVERIFIED", "\n".join(events))

    def test_complete_fixture_lifecycle_manifest_and_replay(self):
        with tempfile.TemporaryDirectory() as td:
            plan, fixture = fixture_and_plan(); reg, digest = approved_registry(Path(td) / "registry", plan)
            result = _replay_synthetic_fixture(plan, digest, fixture, reg, Path(td) / "runs")
            self.assertEqual(result["results"]["classification"], "SYNTHETIC_SOFTWARE_TEST")
            self.assertEqual(result["results"]["row_score_count"], 6)
            self.assertEqual(result["verification"]["status"], "PASS")
            manifest = json.loads((Path(result["run_dir"]) / "manifest.json").read_text())
            self.assertEqual(verify_artifact_manifest(result["run_dir"], manifest)["status"], "PASS")
            scores = json.loads((Path(result["run_dir"]) / "row_scores.json").read_text())
            # Independent literal formula, not the production qlike helper.
            for row in scores:
                expected = __import__("math").log(row["prediction"]) + row["target"] / row["prediction"]
                self.assertAlmostEqual(row["qlike"], expected, places=14)
            self.assertEqual(reg.state(digest), "COMPLETED")

    def test_same_plan_run_replay_is_idempotent_and_tampering_quarantines(self):
        with tempfile.TemporaryDirectory() as td:
            plan, fixture = fixture_and_plan(); reg, digest = approved_registry(Path(td) / "registry", plan)
            first = _replay_synthetic_fixture(plan, digest, fixture, reg, Path(td) / "runs")
            second = _replay_synthetic_fixture(plan, digest, fixture, reg, Path(td) / "runs")
            self.assertEqual(second["status"], "IDEMPOTENT_REPLAY")
            self.assertEqual(first["results"], second["results"])
            (Path(first["run_dir"]) / "results.json").write_text("tampered")
            with self.assertRaises(FixtureGateFailure):
                _replay_synthetic_fixture(plan, digest, fixture, reg, Path(td) / "runs")
            self.assertEqual(reg.state(digest), "QUARANTINED")

    def test_real_source_or_fingerprint_mismatch_stops_before_output(self):
        with tempfile.TemporaryDirectory() as td:
            plan, fixture = fixture_and_plan(source_type="POSTGRESQL")
            reg, digest = approved_registry(Path(td) / "registry", plan)
            with self.assertRaises(FixtureGateFailure):
                _replay_synthetic_fixture(plan, digest, fixture, reg, Path(td) / "runs")
            self.assertFalse((Path(td) / "runs").exists())
            self.assertEqual(reg.state(digest), "STOPPED")
            events = (Path(td) / "registry" / "plans" / digest / "events.jsonl").read_text()
            self.assertIn("STOPPED_AT_GATE::SYNTHETIC_SOURCE", events)

    def test_supplied_score_replay_denies_unapproved_plan_before_scoring(self):
        with tempfile.TemporaryDirectory() as td:
            plan, fixture = fixture_and_plan()
            reg = ExperimentRegistry(Path(td) / "registry")
            digest = reg.register(plan)["plan_sha256"]
            with patch("quant.eda.experiments.synthetic.qlike") as score_spy:
                with self.assertRaisesRegex(FixtureGateFailure, "not explicitly approved"):
                    _replay_synthetic_fixture(plan, digest, fixture, reg, Path(td) / "runs")
            score_spy.assert_not_called()
            self.assertFalse((Path(td) / "runs").exists())

    def test_duplicate_and_missing_keys_stop_before_numerical_outputs(self):
        for failure in ("duplicate", "missing"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as td:
                plan, fixture = fixture_and_plan()
                if failure == "duplicate":
                    fixture["rows"][1]["key"] = fixture["rows"][0]["key"]
                else:
                    fixture["rows"][1]["key"].pop("horizon")
                plan = _plan_for_fixture_rows(plan, fixture["rows"])
                reg, digest = approved_registry(Path(td) / "registry", plan)
                with self.assertRaises(FixtureGateFailure):
                    _replay_synthetic_fixture(plan, digest, fixture, reg, Path(td) / "runs")
                self.assertFalse((Path(td) / "runs").exists())
                self.assertEqual(reg.state(digest), "STOPPED")

    def test_nonpositive_or_nonfinite_forecast_stops_before_score(self):
        for prediction in (0.0, -1.0):
            with self.subTest(prediction=prediction), tempfile.TemporaryDirectory() as td:
                plan, fixture = fixture_and_plan(); fixture["rows"][0]["predictions"]["ewma_fixture"] = prediction
                # Freeze this exact malformed fixture so the support gate, not its hash gate, is exercised.
                plan = _plan_for_fixture_rows(plan, fixture["rows"])
                reg, digest = approved_registry(Path(td) / "registry", plan)
                with self.assertRaises(FixtureGateFailure):
                    _replay_synthetic_fixture(plan, digest, fixture, reg, Path(td) / "runs")
                self.assertFalse((Path(td) / "runs").exists())
        # Nonfinite values cannot be represented in the frozen canonical input fingerprint.
        with self.assertRaisesRegex(ValueError, "NaN or infinity"):
            fixture_value_digest([{"prediction": float("inf")}])

    def test_negative_target_stops_before_score(self):
        with tempfile.TemporaryDirectory() as td:
            plan, fixture = fixture_and_plan()
            fixture["rows"][0]["target"] = -0.01
            plan = _plan_for_fixture_rows(plan, fixture["rows"])
            reg, digest = approved_registry(Path(td) / "registry", plan)
            with self.assertRaises(FixtureGateFailure):
                _replay_synthetic_fixture(plan, digest, fixture, reg, Path(td) / "runs")
            self.assertFalse((Path(td) / "runs").exists())
            self.assertEqual(reg.state(digest), "STOPPED")

    def test_no_postgres_airflow_or_sqlite_import_in_fixture_mode(self):
        with tempfile.TemporaryDirectory() as td:
            plan, fixture = fixture_and_plan(); reg, digest = approved_registry(Path(td) / "registry", plan)
            original = __import__
            blocked = ("psycopg2", "airflow", "sqlite3")
            def guard(name, *args, **kwargs):
                if name.split(".")[0] in blocked:
                    raise AssertionError(f"forbidden module import in fixture mode: {name}")
                return original(name, *args, **kwargs)
            with patch("builtins.__import__", side_effect=guard):
                result = _replay_synthetic_fixture(plan, digest, fixture, reg, Path(td) / "runs")
            self.assertEqual(result["results"]["classification"], "SYNTHETIC_SOFTWARE_TEST")


def _plan_for_fixture_rows(plan, rows):
    from dataclasses import replace
    dataset = replace(plan.dataset, row_count=len(rows), ordered_key_digest=fixture_key_digest(rows),
                      ordered_value_digest=fixture_value_digest(rows))
    return replace(plan, dataset=dataset)


class Phase35ArtifactAuditTests(unittest.TestCase):
    def test_manifest_tamper_missing_and_unexpected_behavior(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); (root / "a.txt").write_text("alpha")
            (root / "nested").mkdir(); (root / "nested" / "manifest.json").write_text('{"nested":true}')
            manifest = write_artifact_manifest(root)
            self.assertEqual(verify_artifact_manifest(root, manifest)["status"], "PASS")
            self.assertIn("nested/manifest.json", manifest["artifacts"])
            (root / "a.txt").write_text("changed")
            self.assertIn("a.txt", verify_artifact_manifest(root, manifest)["mismatches"])
            (root / "a.txt").unlink(); (root / "other.txt").write_text("extra")
            status = verify_artifact_manifest(root, manifest)
            self.assertEqual(status["missing"], ["a.txt"])
            self.assertEqual(status["unexpected"], ["other.txt"])

    def test_quarantine_and_placeholder_never_aggregate(self):
        runs = [
            {"status": "COMPLETED", "classification": "SYNTHETIC_SOFTWARE_VALIDATION", "metrics": {"m": 1},
             "numerical_certification_status": "SYNTHETIC_VERIFIED", "manifest_verification": "PASS",
             "independent_review_verdict": "PASS_WITH_LIMITATIONS"},
            {"status": "COMPLETED", "classification": "EXPLORATORY_DEVELOPMENT", "metrics": {"m": 2}, "quarantined": True},
            {"status": "COMPLETED", "classification": "SYNTHETIC_SOFTWARE_TEST", "metrics": {"m": 0}, "placeholder": True},
            {"status": "STOPPED", "classification": "SYNTHETIC_SOFTWARE_TEST", "metrics": {"m": 1}},
            {"status": "COMPLETED", "classification": "SYNTHETIC_SOFTWARE_VALIDATION", "metrics": {"m": 5}},
        ]
        self.assertEqual(aggregate_trusted_fixture_runs(runs), [runs[0]])

    def test_legacy_index_is_metadata_only_and_preserves_source(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); file = root / "legacy.json"
            file.write_text('{"classification":"EXPLORATORY_DEVELOPMENT","metric":123}')
            before = file.read_bytes()
            idx = build_legacy_index(root, ["legacy.json"], quarantined_paths=["legacy.json"])
            self.assertEqual(file.read_bytes(), before)
            self.assertEqual(idx["entries"][0]["classification"], "QUARANTINED_HASH_UNVERIFIED")
            self.assertNotIn("metric", idx["entries"][0])
            self.assertFalse(idx["entries"][0]["mutated"])

    def test_same_filename_different_content_has_distinct_identity(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); (root / "one").mkdir(); (root / "two").mkdir()
            (root / "one" / "manifest.json").write_text('{"run":"one"}')
            (root / "two" / "manifest.json").write_text('{"run":"two"}')
            index = build_legacy_index(root, ["one/manifest.json", "two/manifest.json"])
            entries = {item["path"]: item for item in index["entries"]}
            self.assertNotEqual(entries["one/manifest.json"]["sha256"], entries["two/manifest.json"]["sha256"])

    def test_keyed_replay_pass_and_divergence_details(self):
        expected = [{"origin": "o1", "horizon": 1, "qlike": 2.0}]
        actual = [{"horizon": 1, "origin": "o1", "qlike": 2.1}]
        result = compare_keyed_scores(expected, actual, key_columns=("origin", "horizon"),
                                      tolerance=1e-12, scorer_digest=_sha("s"),
                                      environment_fingerprint=_sha("e"))
        self.assertEqual(result["status"], "DIVERGED")
        self.assertEqual(result["key"], ["o1", 1])
        self.assertAlmostEqual(result["absolute_error"], 0.1)
        self.assertEqual(len(result["scorer_digest"]), 64)
        with tempfile.TemporaryDirectory() as td:
            path = write_replay_audit(Path(td) / "incident.json", result)
            self.assertEqual(json.loads(path.read_text())["expected"], 2.0)
            with self.assertRaises(FileExistsError):
                write_replay_audit(path, result)

    def test_duplicate_missing_key_and_key_order_are_explicit(self):
        row = {"origin": "o1", "horizon": 1, "qlike": 2.0}
        kwargs = dict(key_columns=("origin", "horizon"), tolerance=0,
                      scorer_digest=_sha("s"), environment_fingerprint=_sha("e"))
        duplicate = compare_keyed_scores([row, row], [row], **kwargs)
        self.assertEqual(duplicate["status"], "ERROR")
        mismatch = compare_keyed_scores([row], [{"origin": "o2", "horizon": 1, "qlike": 2.0}], **kwargs)
        self.assertEqual(mismatch["status"], "KEY_MISMATCH")
        error = compare_keyed_scores([row], [{"origin": "o1", "horizon": 1}], **kwargs)
        self.assertEqual(error["status"], "ERROR")
        self.assertEqual(error["exception_type"], "ValueError")
        self.assertIn("Traceback", error["traceback"])


if __name__ == "__main__":
    unittest.main()
