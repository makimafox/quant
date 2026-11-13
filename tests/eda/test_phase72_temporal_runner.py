"""SOFTWARE_TEST_ONLY coverage for temporal runner safety contracts."""
from __future__ import annotations

from hashlib import sha256
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant.eda.features.benchmark.eligibility import EligibilityEvidence
from quant.eda.features.benchmark.runner import (
    _missing_gate_records,
    _missing_gate_refs,
    _missing_research_authorization_records,
    _evaluation_interval_fingerprint,
    _evaluation_design_sha256,
    _expected_test_interval,
    _protocol_evidence_errors,
    _source_matches_dataset_inventory,
    _verify_actual_test_interval,
    assert_empirical_rows_match_source,
    run_experiment,
    validate_empirical_matrix_verification,
    validate_runner_specification,
)
from quant.eda.features.benchmark.splits import (
    TemporalColumns,
    assert_no_train_evaluation_label_overlap,
    train_validation_test_splits,
    validate_feature_timing,
    validate_target_timing,
)


def _times(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2020-01-01", periods=n, freq="D", tz="UTC")


def _spec(*, n: int = 30, exposure: str = "SOFTWARE_TEST_ONLY") -> dict:
    protocol_path = Path("research/benchmarks/phase72/benchmark_runner_specification.json")
    protocol_hash = hashlib.sha256((Path(__file__).resolve().parents[2] / protocol_path).read_bytes()).hexdigest()
    return {
        "schema_version": 1,
        "experiment_id": "software-fixture",
        "dataset_id": "public.market_prices",
        "instrument_id": "SYNTHETIC_X",
        "source_snapshot_id": "synthetic-snapshot",
        "source_snapshot_dir": "not-used-in-software-test",
        "source_classification": "SOFTWARE_TEST_ONLY",
        "source_id": "synthetic-source",
        "research_mode": {"mode": "SOFTWARE_TEST_ONLY"},
        "feature_ids": ["x"],
        "target": {"protocol_id": "market_forward_log_return", "protocol_path": str(protocol_path),
                   "protocol_sha256": protocol_hash, "target_column": "target",
                   "target_type": "continuous", "horizon_rows": 1,
                   "metrics": ["mae", "rmse"]},
        "temporal_columns": {
            "observation_time": "observation_timestamp",
            "feature_available_at": "available_at",
            "prediction_cutoff": "prediction_cutoff",
            "target_interval_start": "target_interval_start",
            "target_realization": "target_realization_time",
            "label_available_at": "label_available_at",
        },
        "split": {"n_splits": 2, "min_train_size": 8, "test_size": 5,
                  "embargo_observations": 1, "test_exposure_status": exposure},
        "preprocessing": {"scale": True},
        "model": {"adapter_id": "training_mean", "config": {"random_seed": 7}},
        "execution_default": "dry_run",
    }


def _features(n: int = 30) -> pd.DataFrame:
    times = _times(n)
    cutoff = times + pd.Timedelta(minutes=1)
    frame = pd.DataFrame({
        "dataset_id": "public.market_prices",
        "instrument_id": "SYNTHETIC_X",
        "source_snapshot_id": "synthetic-snapshot",
        "observation_timestamp": times,
        "availability_status": "HISTORICAL_DESCRIPTIVE_ONLY",
        "available_at": cutoff,
        "prediction_cutoff": cutoff,
        "x": np.arange(n, dtype=float),
    })
    frame.attrs.update({"source_classification": "SOFTWARE_TEST_ONLY",
                        "database_snapshot_id": "synthetic-snapshot"})
    return frame


def _targets(frame: pd.DataFrame, _spec: dict) -> pd.DataFrame:
    cutoff = pd.DatetimeIndex(frame["prediction_cutoff"])
    result = pd.DataFrame({
        "prediction_cutoff": cutoff,
        "target_interval_start": cutoff + pd.Timedelta(hours=1),
        "target_realization_time": cutoff + pd.Timedelta(hours=2),
        "label_available_at": cutoff + pd.Timedelta(hours=3),
        "target": np.arange(len(frame), dtype=float) * 0.1,
    }, index=frame.index)
    result.attrs["source_classification"] = "SOFTWARE_TEST_ONLY"
    return result


def test_empirical_loader_rows_must_match_verified_source_content() -> None:
    loaded = _features(4)
    expected = loaded.drop(columns=["prediction_cutoff"]).copy()
    expected = expected.rename(columns={"x": "x@1.0.0"})
    spec = _spec()
    assert_empirical_rows_match_source(loaded, expected, spec)

    tampered = loaded.copy()
    tampered.loc[0, "x"] += 1000
    with pytest.raises(ValueError, match="do not match verified source matrix content"):
        assert_empirical_rows_match_source(tampered, expected, spec)


def test_dry_run_never_invokes_data_target_or_model_suppliers(tmp_path: Path) -> None:
    calls = {"features": 0, "targets": 0}

    def load(_):
        calls["features"] += 1
        raise AssertionError("dry-run loaded features")

    def build(*_):
        calls["targets"] += 1
        raise AssertionError("dry-run built targets")

    result = run_experiment(
        _spec(), EligibilityEvidence(dataset_id="public.market_prices"),
        load_features=load, build_targets=build, artifact_dir=tmp_path / "should-not-exist",
    )
    assert result["status"] == "EMPIRICAL_EXECUTION_BLOCKED"
    assert result["target_construction_performed"] is False
    assert result["model_fit_performed"] is False
    assert result["data_supplier_invoked"] is False
    assert calls == {"features": 0, "targets": 0}
    assert not (tmp_path / "should-not-exist").exists()
    assert result["eligibility"]["gates"]["G8_independent_research_audit"]["status"] == "NOT_APPLICABLE"


def test_runner_requires_explicit_research_mode_contract():
    spec = _spec()
    del spec["research_mode"]
    with pytest.raises(ValueError, match="research_mode contract is required"):
        validate_runner_specification(spec)


def test_exploratory_dry_run_keeps_unknown_pit_and_exposure_visible_without_calling_them_passes():
    spec = _spec(exposure="EXPOSED")
    spec["research_mode"] = {
        "mode": "RETROSPECTIVE_EXPLORATORY", "intended_operation": "model_execution",
        "authorization_evidence": {key: "AUTHORIZED" for key in (
            "model_execution", "target_generation", "model_training", "model_evaluation")},
        "pit_evidence": "UNKNOWN",
        "evaluation_protocol": {"availability_assumptions": {"publication": "Unknown."},
                                "evaluation_interval_integrity": "EXPOSED"},
        "output_claim_level": "EXPLORATORY_MODEL_RESULT",
    }
    result = run_experiment(spec, EligibilityEvidence(
        dataset_id=spec["dataset_id"], feature_engineering_verified=True, source_lineage_verified=True,
        historical_pit_verified=None, dataset_authorized=True,
        authorization_by_operation={"model_execution": True}, target_construction_eligible=True,
        evaluation_interval_integrity_verified=False, evaluation_interval_previously_exposed=True,
        model_execution_eligible=True,
    ))
    assert result["eligibility"]["status"] == "ELIGIBLE"
    assert result["eligibility"]["gates"]["G3_historical_pit_verified"]["status"] == "UNKNOWN"
    assert result["eligibility"]["gates"]["G6_evaluation_interval_integrity_verified"]["status"] == "FAIL"
    assert result["status"] == "EMPIRICAL_EXECUTION_BLOCKED"
    assert result["missing_evidence_refs"]
    assert result["data_supplier_invoked"] is False


def test_source_identity_is_bound_to_internal_dataset_and_instrument():
    assert _source_matches_dataset_inventory("public.market_prices", "XAUUSD", "tradingview")
    assert not _source_matches_dataset_inventory("public.market_prices", "XAUUSD", "yfinance")
    assert _source_matches_dataset_inventory("public.market_prices", "^GSPC", "yfinance")
    assert _source_matches_dataset_inventory("public.macro_indicators", "CPIAUCSL", "fred")
    assert _source_matches_dataset_inventory("public.cot_positioning", "GOLD", "cftc")


def test_frozen_protocol_hash_and_id_are_verified_before_empirical_execution():
    spec = _spec()
    assert _protocol_evidence_errors(spec) == []
    spec["target"]["protocol_sha256"] = "0" * 64
    assert _protocol_evidence_errors(spec) == ["target.protocol_sha256"]


def test_g6_attestation_is_bound_to_actual_final_test_boundaries():
    spec = _spec(exposure="VERIFIED_UNEXPOSED")
    features = _features()
    interval = _expected_test_interval(spec, features)
    fingerprint = _evaluation_interval_fingerprint(interval)
    evidence = EligibilityEvidence(
        dataset_id=spec["dataset_id"],
        evidence_records={"G6": {"test_exposure_status": "VERIFIED_UNEXPOSED",
                                 "evaluation_interval": {**interval, "fingerprint_sha256": fingerprint},
                                 "evaluation_interval_id": fingerprint}},
    )
    assert _verify_actual_test_interval(spec, evidence, features)
    changed = features.copy()
    changed.loc[changed.index[-1], "prediction_cutoff"] += pd.Timedelta(days=1)
    assert not _verify_actual_test_interval(spec, evidence, changed)


def test_prospective_evaluation_scope_changes_with_model_preprocessing_metrics_and_split():
    spec = _spec()
    baseline = _evaluation_design_sha256(spec)
    for key, value in (
        ("model", {**spec["model"], "adapter_id": "different-adapter"}),
        ("preprocessing", {**spec["preprocessing"], "scale": False}),
        ("metrics", ["mae"]),
        ("split", {**spec["split"], "test_size": spec["split"]["test_size"] + 1}),
    ):
        changed = {**spec, key: value}
        assert _evaluation_design_sha256(changed) != baseline


def test_descriptive_contract_cannot_enter_empirical_model_runner():
    spec = _spec(exposure="VERIFIED_UNEXPOSED")
    spec["source_classification"] = "AUTHORIZED_INTERNAL_WAREHOUSE"
    spec["source_id"] = "tradingview"
    spec["research_mode"] = {
        "mode": "DESCRIPTIVE", "intended_operation": "feature_engineering",
        "authorization_evidence": {
            "feature_engineering": "AUTHORIZED", "descriptive_research": "AUTHORIZED",
        },
        "pit_evidence": "UNKNOWN", "evaluation_protocol": {},
        "output_claim_level": "DESCRIPTIVE_ONLY",
    }
    calls = []
    result = run_experiment(
        spec, EligibilityEvidence(dataset_id="public.market_prices"), mode="empirical",
        load_features=lambda _: calls.append("features"),
        build_targets=lambda *_: calls.append("targets"),
    )
    assert result["status"] == "EMPIRICAL_EXECUTION_BLOCKED"
    assert result["research_mode_decision"]["status"] == "RESEARCH_MODE_MISMATCH"
    assert calls == []


def test_caller_mode_label_cannot_replace_operation_authorization_records():
    spec = _spec(exposure="VERIFIED_UNEXPOSED")
    spec["source_classification"] = "AUTHORIZED_INTERNAL_WAREHOUSE"
    spec["source_id"] = "tradingview"
    spec["research_mode"] = {
        "mode": "RETROSPECTIVE_EXPLORATORY",
        "intended_operation": "model_execution",
        "authorization_evidence": {
            "model_execution": "AUTHORIZED", "target_generation": "AUTHORIZED",
            "model_training": "AUTHORIZED", "model_evaluation": "AUTHORIZED",
        },
        "pit_evidence": "UNKNOWN",
        "evaluation_protocol": {"availability_assumptions": {"source_availability": "Historical publication and ingestion times are not verified."},
                              "evaluation_interval_integrity": "VERIFIED_UNEXPOSED"},
        "output_claim_level": "EXPLORATORY_MODEL_RESULT",
    }
    evidence = EligibilityEvidence(
        dataset_id="public.market_prices", feature_engineering_verified=True,
        source_lineage_verified=True, historical_pit_verified=True, dataset_authorized=True,
        authorization_by_operation={"model_execution": True}, target_construction_eligible=True,
        evaluation_interval_integrity_verified=True, evaluation_interval_previously_exposed=False,
        model_execution_eligible=True,
    )
    calls = []
    result = run_experiment(spec, evidence, mode="empirical",
                            load_features=lambda _: calls.append("features"),
                            build_targets=lambda *_: calls.append("targets"))
    assert result["status"] == "EMPIRICAL_EXECUTION_BLOCKED"
    assert "record:G4_operation_target_generation" in result["missing_evidence_refs"]
    assert "record:G4_operation_model_training" in result["missing_evidence_refs"]
    assert "record:G4_operation_model_evaluation" in result["missing_evidence_refs"]
    assert calls == []


def test_operation_grant_requires_scoped_reviewed_manifest_and_exact_evidence_hash():
    spec = _spec(exposure="VERIFIED_UNEXPOSED")
    spec["source_classification"] = "AUTHORIZED_INTERNAL_WAREHOUSE"
    spec["source_id"] = "tradingview"
    spec["research_mode"] = {
        "mode": "RETROSPECTIVE_EXPLORATORY", "intended_operation": "model_execution",
        "authorization_evidence": {op: "AUTHORIZED" for op in (
            "model_execution", "target_generation", "model_training", "model_evaluation")},
        "pit_evidence": "UNKNOWN", "evaluation_protocol": {"availability_assumptions": {"source_availability": "Historical publication and ingestion times are not verified."},
                              "evaluation_interval_integrity": "VERIFIED_UNEXPOSED"},
        "output_claim_level": "EXPLORATORY_MODEL_RESULT",
    }
    artifact = Path("docs/source_use/README.md")
    digest = hashlib.sha256((Path(__file__).resolve().parents[2] / artifact).read_bytes()).hexdigest()
    operations = ["model_execution", "target_generation", "model_training", "model_evaluation"]
    records = {}
    refs, hashes = {}, {}
    for operation in operations:
        key = f"G4_operation_{operation}"
        records[key] = {
            "gate_id": key, "dataset_id": spec["dataset_id"], "operation": operation,
            "status": "VERIFIED", "reviewer": "reviewer", "authorization_owner": "owner",
            "verified_at_utc": "2026-11-13T00:00:00Z",
            "source_artifact": str(artifact), "source_sha256": digest,
        }
        refs[key], hashes[key] = str(artifact), digest
    evidence = EligibilityEvidence(
        dataset_id=spec["dataset_id"], evidence_records=records,
        evidence_refs=refs, evidence_hashes=hashes,
    )
    decision = {"mode": "RETROSPECTIVE_EXPLORATORY", "required_authorizations": operations}
    missing = _missing_research_authorization_records(spec, evidence, decision)
    assert missing == [f"G4_operation_{operation}" for operation in operations]


def test_empirical_request_blocks_before_any_supplier_when_gates_or_refs_are_missing() -> None:
    calls = []
    evidence = EligibilityEvidence(
        dataset_id="public.market_prices", feature_engineering_verified=True,
        source_lineage_verified=True, historical_pit_verified=True,
        dataset_authorized=True,
        authorization_by_operation={"model_execution": True},
        target_construction_eligible=True,
        evaluation_interval_integrity_verified=True,
        evaluation_interval_previously_exposed=False,
        model_execution_eligible=True,
    )
    result = run_experiment(
        {**_spec(exposure="VERIFIED_UNEXPOSED"),
         "source_classification": "AUTHORIZED_INTERNAL_WAREHOUSE",
         "source_id": "tradingview",
         "research_mode": {
             "mode": "RETROSPECTIVE_EXPLORATORY",
             "intended_operation": "model_execution",
             "authorization_evidence": {
                 "model_execution": "UNVERIFIED", "target_generation": "UNVERIFIED",
                 "model_training": "UNVERIFIED", "model_evaluation": "UNVERIFIED",
             },
             "pit_evidence": "UNKNOWN",
             "evaluation_protocol": {"availability_assumptions": {"availability": "Unknown publication timing."},
                                     "evaluation_interval_integrity": "VERIFIED_UNEXPOSED"},
             "output_claim_level": "EXPLORATORY_MODEL_RESULT",
         }},
        evidence, mode="empirical", load_features=lambda _: calls.append("features"),
        build_targets=lambda *_: calls.append("targets"),
    )
    assert result["status"] == "EMPIRICAL_EXECUTION_BLOCKED"
    assert set(result["missing_evidence_refs"]) >= {
        "G1_feature_engineering_verified|G1", "G4a_dataset_authorized", "G4b_operation_authorized"
    }
    assert calls == []


def test_walk_forward_has_distinct_final_test_and_purges_before_it() -> None:
    decision = _times(30)
    labels = decision + pd.Timedelta(days=2)
    design = train_validation_test_splits(
        decision, labels, n_validation_splits=2, min_train_size=8,
        test_size=5, embargo_observations=1,
        test_exposure_status="SOFTWARE_TEST_ONLY",
    )
    test = design.final_test_fold
    assert test.validation_indices == tuple(range(25, 30))
    assert max(test.train_indices) < min(test.validation_indices)
    assert not (set(test.train_indices) & set(test.validation_indices))
    assert test.purged_indices
    assert len(design.validation_folds) == 2
    assert all(max(fold.train_indices) < min(fold.validation_indices) for fold in design.validation_folds)


def test_cross_partition_overlapping_labels_are_rejected() -> None:
    starts = _times(4)
    ends = starts + pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="overlaps evaluation"):
        assert_no_train_evaluation_label_overlap([0], [1], starts, ends)


def test_feature_and_target_clocks_are_explicit_and_strict() -> None:
    frame = _features(3)
    assert len(validate_feature_timing(frame)) == 3
    naive = frame.copy()
    naive["available_at"] = naive["available_at"].dt.tz_localize(None)
    with pytest.raises(ValueError, match="timezone-aware"):
        validate_feature_timing(naive)
    late = frame.copy()
    late["available_at"] = late["prediction_cutoff"] + pd.Timedelta(seconds=1)
    with pytest.raises(ValueError, match="exceeds prediction cutoff"):
        validate_feature_timing(late)

    targets = _targets(frame, {})
    assert len(validate_target_timing(targets)) == 3
    missing_cutoff = targets.drop(columns="prediction_cutoff")
    with pytest.raises(ValueError, match="missing explicit target timing"):
        validate_target_timing(missing_cutoff)


def test_software_test_rejects_caller_suppliers_even_when_they_claim_fixture_provenance() -> None:
    frame = _features(30)
    expected = _targets(frame, {})
    shuffled = expected.iloc[::-1].reset_index(drop=True)
    spec = _spec()
    spec["dataset_id"] = "software_test.synthetic_market_prices"
    # Caller-controlled source labels cannot make arbitrary suppliers safe.
    with pytest.raises(ValueError, match="does not accept caller-provided data suppliers"):
        run_experiment(
            spec, EligibilityEvidence(dataset_id=spec["dataset_id"]), mode="software_test",
            load_features=lambda _: frame,
            build_targets=lambda *_: shuffled,
        )


def test_software_fixture_run_writes_hashed_test_only_artifacts(tmp_path: Path) -> None:
    spec = _spec()
    spec["dataset_id"] = "software_test.synthetic_market_prices"
    result = run_experiment(
        spec, EligibilityEvidence(dataset_id=spec["dataset_id"]), mode="software_test",
        artifact_dir=tmp_path / "experiment",
    )
    assert result["status"] == "SOFTWARE_TEST_ONLY"
    assert result["model_validated"] is False
    assert result["test_exposure_status"] == "SOFTWARE_TEST_ONLY"
    assert {fold["partition"] for fold in result["folds"]} == {"VALIDATION", "FINAL_TEST"}
    artifact_dir = Path(result["artifacts"]["artifact_dir"])
    manifest = json.loads((artifact_dir / "experiment_manifest.json").read_text())
    predictions = artifact_dir / "predictions.csv"
    assert manifest["status"] == "SOFTWARE_TEST_ONLY"
    assert manifest["source_classification"] == "SOFTWARE_TEST_ONLY"
    assert manifest["outputs"]["predictions.csv"]["sha256"] == sha256(predictions.read_bytes()).hexdigest()
    assert len(pd.read_csv(predictions)) > 0
    targets = artifact_dir / "targets.csv"
    assert manifest["target_artifact"]["classification"] == "SOFTWARE_TEST_ONLY"
    assert manifest["target_artifact"]["sha256"] == sha256(targets.read_bytes()).hexdigest()
    assert manifest["outputs"]["targets.csv"]["sha256"] == sha256(targets.read_bytes()).hexdigest()
    assert {"target_interval_start", "target_realization_time", "label_available_at"}.issubset(
        pd.read_csv(targets).columns
    )
    assert {"evaluation.py", "eligibility.py", "matrix.py", "matrix_builder.py"}.issubset(
        {Path(path).name for path in manifest["code_sha256"]}
    )
    with pytest.raises(FileExistsError):
        run_experiment(
            spec, EligibilityEvidence(dataset_id=spec["dataset_id"]), mode="software_test",
            artifact_dir=artifact_dir,
        )


def test_empirical_matrix_verification_rejects_missing_stale_and_mixed_metadata() -> None:
    frame = _features(3)
    specification = _spec()
    specification["source_snapshot_id"] = "783:783:"
    specification["source_snapshot_dir"] = "research/features/matrices/2026-11-13_snapshot_783"
    frame.attrs["database_snapshot_id"] = "783:783:"
    with pytest.raises(ValueError, match="requires verified"):
        validate_empirical_matrix_verification(frame, specification)
    frame.attrs["verification"] = {
        "database_snapshot_id": "wrong-snapshot",
        "manifest_sha256": "a" * 64,
        "matrix_sha256": {"market_prices": "b" * 64},
    }
    with pytest.raises(ValueError, match="snapshot"):
        validate_empirical_matrix_verification(frame, specification)
    from quant.eda.features.quality.diagnostics import verify_matrix_bundle

    actual = verify_matrix_bundle(specification["source_snapshot_dir"])
    frame.attrs["verification"].update({
        "database_snapshot_id": actual["database_snapshot_id"],
        "manifest_sha256": actual["manifest_sha256"],
        "matrix_sha256": actual["matrix_sha256"],
    })
    frame.attrs["verification"]["matrix_sha256"] = {}
    with pytest.raises(ValueError, match="matrix hash does not match"):
        validate_empirical_matrix_verification(frame, specification)


def test_empirical_evidence_refs_require_hashes_and_separate_g4_scopes() -> None:
    eligibility = {"required_gates": [
        "G1_feature_engineering_verified", "G2_source_lineage_verified",
        "G3_historical_pit_verified", "G4_dataset_and_operation_authorized",
        "G5_target_construction_eligible", "G6_evaluation_interval_integrity_verified",
        "G7_model_execution_eligible",
    ]}
    path = "research/features/quality/feature_quality_registry.json"
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    keys = ["G1", "G2", "G3", "G5", "G6", "G7", "G4a_dataset_authorized", "G4b_operation_authorized"]
    refs = {key: path for key in keys}
    hashes = {key: digest for key in keys}
    valid = EligibilityEvidence(dataset_id="public.market_prices", evidence_refs=refs, evidence_hashes=hashes)
    assert _missing_gate_refs(eligibility, valid) == []
    stale = EligibilityEvidence(dataset_id="public.market_prices", evidence_refs=refs,
                                evidence_hashes={**hashes, "G2": "0" * 64})
    assert "G2_source_lineage_verified|G2" in _missing_gate_refs(eligibility, stale)
    combined_refs = {key: value for key, value in refs.items()
                     if key not in {"G4a_dataset_authorized", "G4b_operation_authorized"}}
    combined_hashes = {key: value for key, value in hashes.items()
                       if key not in {"G4a_dataset_authorized", "G4b_operation_authorized"}}
    combined_g4 = EligibilityEvidence(dataset_id="public.market_prices",
                                      evidence_refs={**combined_refs, "G4": path},
                                      evidence_hashes={**combined_hashes, "G4": digest})
    missing = _missing_gate_refs(eligibility, combined_g4)
    assert "G4a_dataset_authorized" in missing
    assert "G4b_operation_authorized" in missing


def test_empirical_execution_requires_gate_scoped_independent_records() -> None:
    spec = _spec()
    evidence = EligibilityEvidence(dataset_id=spec["dataset_id"])
    missing = _missing_gate_records(spec, evidence)
    assert set(missing) == {"G1", "G2", "G3", "G4a", "G4b", "G5", "G6", "G7"}

    path = "research/features/quality/feature_quality_registry.json"
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    records = {
        gate: {"gate_id": gate, "dataset_id": spec["dataset_id"], "status": "VERIFIED",
               "reviewer": "independent-reviewer", "verified_at_utc": "2026-11-01T12:00:00Z",
               "source_artifact": path, "source_sha256": digest}
        for gate in ("G1", "G2", "G3", "G4a", "G4b", "G5", "G6", "G7")
    }
    records["G4a"]["authorization_basis"] = "INDEPENDENT_DATASET_RIGHTS_VERIFICATION"
    records["G4b"].update(authorization_basis="INDEPENDENT_OPERATION_AUTHORIZATION",
                           operation="model_execution")
    records["G6"].update(test_exposure_status="VERIFIED_UNEXPOSED", evaluation_interval_id="sealed-test-1")
    refs = {"G4a_dataset_authorized": path, "G4b_operation_authorized": path}
    hashes = {"G4a_dataset_authorized": digest, "G4b_operation_authorized": digest}
    for gate in ("G1", "G2", "G3", "G5", "G6", "G7"):
        refs[gate], hashes[gate] = path, digest
    # A record for one dataset cannot authorize another dataset.
    forged = EligibilityEvidence(dataset_id=spec["dataset_id"], evidence_refs=refs,
                                evidence_hashes=hashes, evidence_records=records)
    assert "G4a" not in _missing_gate_records(spec, forged)
    records["G4b"]["operation"] = "descriptive_feature_engineering"
    wrong_scope = EligibilityEvidence(dataset_id=spec["dataset_id"], evidence_refs=refs,
                                     evidence_hashes=hashes, evidence_records=records)
    assert "G4b" in _missing_gate_records(spec, wrong_scope)


def test_g8_is_not_passed_before_completed_experiment_and_audit() -> None:
    from quant.eda.features.benchmark.eligibility import evaluate_eligibility

    pre = EligibilityEvidence(dataset_id="public.market_prices", evaluation_completed=False,
                              independent_research_audit_completed=True)
    assert evaluate_eligibility(pre, operation="model_execution")["gates"][
        "G8_independent_research_audit"]["status"] == "NOT_APPLICABLE"
    post = EligibilityEvidence(dataset_id="public.market_prices", evaluation_completed=True,
                               independent_research_audit_completed=None)
    assert evaluate_eligibility(post, operation="research_acceptance")["gates"][
        "G8_independent_research_audit"]["status"] == "UNKNOWN"


def test_phase72_runner_specification_is_valid() -> None:
    validate_runner_specification(_spec())


def test_volatility_qlike_scores_implied_variance() -> None:
    from quant.eda.features.benchmark.evaluation import compute_metrics

    scores = compute_metrics(np.array([2.0, 4.0]), np.array([1.0, 2.0]), "continuous_nonnegative")
    expected = np.mean(np.log(np.array([1.0, 4.0])) + np.array([4.0, 16.0]) / np.array([1.0, 4.0]))
    assert scores["qlike"] == pytest.approx(expected)
    with pytest.raises(ValueError, match="strictly positive"):
        compute_metrics(np.array([1.0]), np.array([0.0]), "continuous_nonnegative")
