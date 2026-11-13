"""Phase 85 ablation orchestration contracts; no market evidence."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from quant.eda.features.benchmark import ablation
from quant.eda.features.benchmark.eligibility import EligibilityEvidence
from quant.eda.features.benchmark.runner import _evaluation_design_sha256


def _families():
    return {"market": ["m1", "m2"], "macro": ["a1"], "cot": ["c1"], "crossasset": ["x1"]}


def _allow_fixture_gate_records(monkeypatch):
    monkeypatch.setattr(ablation, "_missing_gate_records", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(ablation, "_missing_research_authorization_records", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(ablation, "_protocol_evidence_errors", lambda *_args, **_kwargs: [])


def test_plan_contains_family_combinations_and_full_library():
    plan = ablation.build_ablation_plan(_families())
    assert plan["market_only"] == ["m1", "m2"]
    assert plan["macro_only"] == ["a1"]
    assert plan["cot_only"] == ["c1"]
    assert plan["crossasset_only"] == ["x1"]
    assert plan["market_macro"] == ["m1", "m2", "a1"]
    assert set(plan["full_library"]) == {"m1", "m2", "a1", "c1", "x1"}
    assert plan["development_selected"] == []


@pytest.mark.parametrize("kwargs", [
    {"iteration": 4}, {"new_candidates": ["m1", "m2", "a1", "c1"]},
])
def test_plan_bounds_iterations_and_new_candidates(kwargs):
    with pytest.raises(ValueError):
        ablation.build_ablation_plan(_families(), **kwargs)


def test_ablation_plan_rejects_untagged_development_selection():
    with pytest.raises(ValueError, match="validation-only empirical selection record"):
        ablation.build_ablation_plan(_families(), development_selection={
            "selected_feature_ids":["m1"], "selection_scope":"FINAL_TEST",
        })


def test_ablation_plan_rejects_forged_tag_without_runner_manifest_refs():
    with pytest.raises(ValueError, match="source-manifest references"):
        ablation.build_ablation_plan(_families(), development_selection={
            "status":"EMPIRICAL_DEVELOPMENT_SELECTION", "selection_scope":"VALIDATION_ONLY",
            "selected_feature_ids":["m1"],
        })


def test_development_selection_reads_only_verified_validation_fold_scores(tmp_path: Path, monkeypatch):
    _allow_fixture_gate_records(monkeypatch)
    runs = {
        "m1": {"status":"RETROSPECTIVE_EXPLORATORY_EXECUTION_COMPLETED", "mode":"empirical", "feature_ids": ["m1"], "artifacts": _fake_arm_artifacts(
            tmp_path / "m1", feature_ids=["m1"], validation_score=0.2, final_test_score=0.0,
        )},
        "a1": {"status":"RETROSPECTIVE_EXPLORATORY_EXECUTION_COMPLETED", "mode":"empirical", "feature_ids": ["a1"], "artifacts": _fake_arm_artifacts(
            tmp_path / "a1", feature_ids=["a1"], validation_score=0.1, final_test_score=99.0,
        )},
    }
    selection = ablation.select_development_features(runs, max_features=1)
    assert selection["status"] == "EMPIRICAL_DEVELOPMENT_SELECTION"
    assert selection["selection_scope"] == "VALIDATION_ONLY"
    assert selection["selected_feature_ids"] == ["a1"]
    assert set(selection["source_manifest_sha256_by_feature"]) == {"m1", "a1"}
    plan = ablation.build_ablation_plan(_families(), development_selection=selection)
    assert plan["development_selected"] == ["a1"]
    source_manifest = Path(selection["source_artifact_dir_by_feature"]["a1"]) / "experiment_manifest.json"
    source_manifest.write_bytes(source_manifest.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="manifest hash changed"):
        ablation.build_ablation_plan(_families(), development_selection=selection)


def test_development_selection_rejects_mismatched_runner_origins(tmp_path: Path, monkeypatch):
    _allow_fixture_gate_records(monkeypatch)
    runs = {
        "m1": {"status":"RETROSPECTIVE_EXPLORATORY_EXECUTION_COMPLETED", "mode":"empirical", "feature_ids": ["m1"], "artifacts": _fake_arm_artifacts(
            tmp_path / "m1", feature_ids=["m1"], validation_score=0.2, final_test_score=0.0,
        )},
        "a1": {"status":"RETROSPECTIVE_EXPLORATORY_EXECUTION_COMPLETED", "mode":"empirical", "feature_ids": ["a1"], "artifacts": _fake_arm_artifacts(
            tmp_path / "a1", feature_ids=["a1"], validation_score=0.1, final_test_score=0.0,
            row_position=6,
        )},
    }
    with pytest.raises(ValueError, match="identical evaluation origins"):
        ablation.select_development_features(runs)


def test_development_selection_rejects_self_consistent_manifest_tampering(tmp_path: Path, monkeypatch):
    _allow_fixture_gate_records(monkeypatch)
    artifacts = _fake_arm_artifacts(
        tmp_path / "m1", feature_ids=["m1"], validation_score=0.2, final_test_score=0.0,
    )
    path = Path(artifacts["manifest_path"])
    manifest = json.loads(path.read_text())
    manifest["evaluation_design_sha256"] = "0" * 64
    payload = json.dumps(manifest).encode()
    path.write_bytes(payload)
    artifacts["manifest_sha256"] = hashlib.sha256(payload).hexdigest()
    result = {"status":"RETROSPECTIVE_EXPLORATORY_EXECUTION_COMPLETED", "mode":"empirical",
              "feature_ids":["m1"], "artifacts":artifacts}
    with pytest.raises(ValueError, match="fingerprint does not match"):
        ablation.select_development_features({"m1": result})


def test_ablation_rejects_target_artifact_path_escape(tmp_path: Path, monkeypatch):
    _allow_fixture_gate_records(monkeypatch)
    artifacts = _fake_arm_artifacts(
        tmp_path / "m1", feature_ids=["m1"], validation_score=0.2, final_test_score=0.0,
    )
    outside_target = tmp_path / "targets.csv"
    outside_target.write_text("target\n0.1\n")
    path = Path(artifacts["manifest_path"])
    manifest = json.loads(path.read_text())
    manifest["target_artifact"]["path"] = "../targets.csv"
    payload = json.dumps(manifest).encode()
    path.write_bytes(payload)
    artifacts["manifest_sha256"] = hashlib.sha256(payload).hexdigest()
    result = {"status":"RETROSPECTIVE_EXPLORATORY_EXECUTION_COMPLETED",
              "feature_ids":["m1"], "artifacts":artifacts}
    with pytest.raises(ValueError, match="inside its arm directory"):
        ablation._verified_arm_artifacts(result)


def test_run_ablation_reuses_matched_design_and_marks_software_only(monkeypatch):
    calls = []

    def fake_run(spec, _evidence, **kwargs):
        calls.append((spec, kwargs))
        return {"status": "SOFTWARE_TEST_ONLY", "feature_ids": spec["feature_ids"]}

    monkeypatch.setattr(ablation, "run_experiment", fake_run)
    spec = {"experiment_id": "fixture", "dataset_id": "synthetic", "split": {"test_size": 4}}
    output = ablation.run_ablation(
        spec, EligibilityEvidence(dataset_id="synthetic"),
        groups={"market_only": ["m1"], "macro_only": ["a1"]}, mode="software_test",
    )
    assert output["status"] == output["claim_level"] == "SOFTWARE_TEST_ONLY"
    assert len(calls) == 2
    assert calls[0][0]["split"] == calls[1][0]["split"] == spec["split"]
    assert calls[0][0]["experiment_id"] != calls[1][0]["experiment_id"]
    assert all(call[1]["mode"] == "software_test" for call in calls)
    assert spec["experiment_id"] == "fixture"


def test_empty_family_is_reported_unavailable_instead_of_failing():
    plan = ablation.build_ablation_plan({"market": ["m1"]})
    assert plan["macro_only"] == []
    # A family without registered features is not a meaningful arm; it should
    # be recorded unavailable instead of aborting the remaining comparisons.
    def fake_run(spec, _evidence, **kwargs):
        return {"status": "DRY_RUN", "feature_ids": spec["feature_ids"]}

    original = ablation.run_experiment
    ablation.run_experiment = fake_run
    try:
        result = ablation.run_ablation(
            {"experiment_id":"fixture","dataset_id":"fixture"},
            EligibilityEvidence(dataset_id="fixture"), groups=plan,
        )
    finally:
        ablation.run_experiment = original
    assert result["arms"]["macro_only"]["status"] == "UNAVAILABLE_NOT_MEANINGFUL"


def _fake_arm_artifacts(
    artifact_dir: Path, *, row_position: int = 5, feature_ids=None,
    validation_score: float = 0.2, final_test_score: float = 0.0,
):
    artifact_dir.mkdir(parents=True)
    target_path = artifact_dir / "targets.csv"
    target_path.write_text("target\n0.1\n")
    predictions_path = artifact_dir / "predictions.csv"
    rows = []
    for partition, offset in (("VALIDATION", 0), ("FINAL_TEST", 10)):
        rows.append({
            "partition": partition, "fold": 1, "row_position": row_position + offset,
            "prediction_cutoff": f"2026-01-{1 + offset:02d}T00:00:00+00:00",
            "target_interval_start": f"2026-01-{2 + offset:02d}T00:00:00+00:00",
            "target_realization_time": f"2026-01-{2 + offset:02d}T00:00:00+00:00",
            "label_available_at": f"2026-01-{2 + offset:02d}T00:01:00+00:00", "y_true": 0.1, "y_pred": 0.0,
            "price_actual": 100.0 + (validation_score if partition == "VALIDATION" else final_test_score),
            "price_predicted": 100.0,
        })
    pd.DataFrame(rows).to_csv(predictions_path, index=False)
    target_hash = hashlib.sha256(target_path.read_bytes()).hexdigest()
    manifest_path = artifact_dir / "experiment_manifest.json"
    prediction_hash = hashlib.sha256(predictions_path.read_bytes()).hexdigest()
    spec = {
        "feature_ids": list(feature_ids or ["m1"]),
        "split": {"n_splits": 1, "test_size": 1},
        "target": {"target_type": "continuous", "horizon_rows": 1},
        "temporal_columns": {}, "model": {"adapter_id": "ridge"},
        "preprocessing": {"scale": True},
        "research_mode": {"authorization_evidence": {
            "target_generation":"AUTHORIZED", "model_training":"AUTHORIZED",
            "model_evaluation":"AUTHORIZED",
        }},
    }
    runner_path = Path("src/quant/eda/features/benchmark/runner.py")
    runner_hash = hashlib.sha256((Path(__file__).resolve().parents[2] / runner_path).read_bytes()).hexdigest()
    manifest_bytes = json.dumps({
        "status": "RETROSPECTIVE_EXPLORATORY_EXECUTION_COMPLETED",
        "mode": "empirical", "research_mode": "RETROSPECTIVE_EXPLORATORY",
        "source_classification": "AUTHORIZED_INTERNAL_WAREHOUSE",
        "research_mode_decision": {"eligible": True},
        "gate_evidence_refs": {}, "gate_evidence_sha256": {},
        "gate_evidence_records": {
            "G4_operation_target_generation": {}, "G4_operation_model_training": {},
            "G4_operation_model_evaluation": {},
        },
        "dataset_id": "synthetic", "instrument_id": "SYNTHETIC_X",
        "source_snapshot_id": "synthetic-snapshot",
        "target_artifact": {"path": "targets.csv", "sha256": target_hash},
        "outputs": {"predictions.csv": {"sha256": prediction_hash}},
        "specification": spec,
        "evaluation_design_sha256": _evaluation_design_sha256(spec),
        "code_sha256": {str(runner_path): runner_hash},
        "folds": [
            {"partition":"VALIDATION","fold":1,"metrics":{"price_mae":validation_score}},
            {"partition":"FINAL_TEST","fold":1,"metrics":{"price_mae":final_test_score}},
        ],
    }).encode()
    manifest_path.write_bytes(manifest_bytes)
    return {
        "artifact_dir": str(artifact_dir.resolve()),
        "manifest_path": str(manifest_path),
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "predictions_path": str(predictions_path),
    }


@pytest.mark.parametrize(("second_position", "expected_status"), [
    (5, "EMPIRICAL_ABLATION_COMPLETED"),
    (6, "EMPIRICAL_ABLATION_BLOCKED"),
])
def test_empirical_arms_require_matching_saved_origins_and_targets(
    tmp_path: Path, monkeypatch, second_position: int, expected_status: str,
):
    _allow_fixture_gate_records(monkeypatch)
    def fake_run(spec, _evidence, **kwargs):
        position = 5 if spec["feature_ids"] == ["m1"] else second_position
        artifacts = _fake_arm_artifacts(Path(kwargs["artifact_dir"]), row_position=position)
        return {
            "status": "RETROSPECTIVE_EXPLORATORY_EXECUTION_COMPLETED",
            "mode": kwargs["mode"],
            "feature_ids": spec["feature_ids"],
            "artifacts": artifacts,
        }

    monkeypatch.setattr(ablation, "run_experiment", fake_run)
    result = ablation.run_ablation(
        {"experiment_id": "authorized-fixture", "research_mode": {"mode": "RETROSPECTIVE_EXPLORATORY"}},
        EligibilityEvidence(dataset_id="synthetic"),
        groups={"market_only": ["m1"], "macro_only": ["a1"]},
        mode="empirical", artifact_dir=tmp_path / "ablation",
    )
    assert result["status"] == expected_status
    assert result["comparison"]["matched_evaluation_origins_verified"] == (second_position == 5)


def test_empirical_ablation_requires_non_overwriting_artifact_root(tmp_path: Path):
    with pytest.raises(ValueError, match="requires an artifact_dir"):
        ablation.run_ablation(
            {"experiment_id": "fixture"}, EligibilityEvidence(dataset_id="fixture"),
            groups={"market_only": ["m1"]}, mode="empirical",
        )
    root = tmp_path / "existing"
    root.mkdir()
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        ablation.run_ablation(
            {"experiment_id": "fixture"}, EligibilityEvidence(dataset_id="fixture"),
            groups={"market_only": ["m1"]}, mode="empirical", artifact_dir=root,
        )


def test_real_runner_software_ablation_writes_matched_arms_and_selects_from_validation(tmp_path: Path):
    protocol_path = Path("research/benchmarks/phase72/benchmark_runner_specification.json")
    protocol_bytes = (Path(__file__).resolve().parents[2] / protocol_path).read_bytes()
    spec = {
        "schema_version": 1, "experiment_id": "phase85-software-ablation",
        "dataset_id": "software_test.synthetic_market_prices", "instrument_id": "SYNTHETIC_X",
        "source_snapshot_id": "synthetic-phase85-fixture", "source_snapshot_dir": "unused",
        "source_classification": "SOFTWARE_TEST_ONLY", "source_id": "synthetic-phase85",
        "research_mode": {"mode": "SOFTWARE_TEST_ONLY"},
        "feature_ids": ["m1"],
        "target": {
            "protocol_id":"market_forward_log_return", "protocol_path":str(protocol_path),
            "protocol_sha256":hashlib.sha256(protocol_bytes).hexdigest(),
            "target_type":"continuous", "target_column":"target", "horizon_rows":1,
            "metrics":["mae","rmse"], "price_metrics":["price_mae","price_rmse"],
            "origin_close_column":"origin_close", "price_reconstruction":"origin_close_times_exp_target",
        },
        "temporal_columns": {
            "observation_time":"observation_timestamp", "feature_available_at":"available_at",
            "prediction_cutoff":"prediction_cutoff", "target_interval_start":"target_interval_start",
            "target_realization":"target_realization_time", "label_available_at":"label_available_at",
        },
        "split":{"n_splits":1,"min_train_size":12,"test_size":5,
                 "embargo_observations":1,"test_exposure_status":"SOFTWARE_TEST_ONLY"},
        "model":{"adapter_id":"training_mean","config":{}},
        "preprocessing":{"scale":True}, "execution_default":"dry_run",
    }
    output = ablation.run_ablation(
        spec, EligibilityEvidence(dataset_id=spec["dataset_id"]),
        groups={"single_m1":["m1"],"single_a1":["a1"]}, mode="software_test",
        artifact_dir=tmp_path / "ablation",
    )
    assert output["status"] == "SOFTWARE_TEST_ONLY"
    assert output["comparison"]["matched_evaluation_origins_verified"] is True
    with pytest.raises(ValueError, match="software fixtures are not selectable evidence"):
        ablation.select_development_features(output["arms"], max_features=1)
