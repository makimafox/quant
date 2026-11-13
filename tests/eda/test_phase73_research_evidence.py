from __future__ import annotations

import pytest
import hashlib
import json
import re
from pathlib import Path
import matplotlib.pyplot as plt
from quant.eda.features.benchmark.figure_export import export_figure
from quant.eda.features.benchmark.eligibility import EligibilityEvidence, evaluate_eligibility

from quant.eda.features.benchmark.research_evidence import (
    EvidenceStatus,
    evaluate_prospective_readiness,
    require_single_snapshot,
    verify_pit_record,
)


def _pit(**updates):
    record = {
        "observation_time": "2024-01-01T00:00:00Z",
        "source_publication_time": "2024-01-01T01:00:00Z",
        "source_available_at": "2024-01-01T01:00:00Z",
        "warehouse_ingested_at": "2024-01-01T02:00:00Z",
        "prediction_cutoff": "2024-01-01T03:00:00Z",
        "snapshot_id": "snapshot-1",
        "revised": False,
    }
    record.update(updates)
    return record


def test_missing_publication_time_is_unverified_not_inferred():
    result = verify_pit_record(_pit(source_publication_time=None))
    assert result["status"] == EvidenceStatus.UNVERIFIED
    assert "source_publication_time" in result["missing_clocks"]


def test_timestamp_conflict_and_late_ingestion_fail_pit():
    conflict = verify_pit_record(_pit(source_available_at="2024-01-01T00:30:00Z"))
    late = verify_pit_record(_pit(warehouse_ingested_at="2024-01-01T04:00:00Z"))
    assert conflict["status"] == EvidenceStatus.CONTRADICTED
    assert late["status"] == EvidenceStatus.CONTRADICTED


def test_revised_observation_cannot_pass_historical_pit():
    assert verify_pit_record(_pit(revised=True))["status"] == EvidenceStatus.CONTRADICTED


def test_mixed_snapshots_are_rejected():
    with pytest.raises(ValueError, match="one non-empty source snapshot"):
        require_single_snapshot([{"snapshot_id": "a"}, {"snapshot_id": "b"}])


def test_prospective_readiness_requires_authorization_and_frozen_protocol():
    result = evaluate_prospective_readiness({"prospective_observations": 0})
    assert result["status"] == "BLOCKED"
    assert "written_predictive_authorization_ref" in result["missing_requirements"]
    assert result["evaluation_completed"] is False


def _ready_evidence(tmp_path: Path):
    files = {
        "authorization.json": b"reviewed authorization bytes",
        "protocol.json": b"frozen protocol bytes",
        "provenance.json": b"source provenance contract",
        "access.jsonl": b"",
    }
    hashes = {}
    for name, content in files.items():
        (tmp_path / name).write_bytes(content)
        hashes[name] = hashlib.sha256(content).hexdigest()
    return {
        "written_predictive_authorization_ref": "authorization.json",
        "authorization_status": "VERIFIED",
        "authorization_evidence_sha256": hashes["authorization.json"],
        "reviewed_authorization_evidence_sha256": hashes["authorization.json"],
        "protocol_ref": "protocol.json",
        "protocol_sha256": hashes["protocol.json"],
        "frozen_protocol_sha256": hashes["protocol.json"],
        "source_provenance_contract_ref": "provenance.json",
        "source_provenance_contract_sha256": hashes["provenance.json"],
        "holdout_access_log_ref": "access.jsonl",
        "holdout_access_log_sha256": hashes["access.jsonl"],
        "protocol_preregistered_at": "2026-01-01T00:00:00Z",
        "feature_definitions_frozen_at": "2026-01-02T00:00:00Z",
        "target_definition_frozen_at": "2026-01-03T00:00:00Z",
        "model_configuration_frozen_at": "2026-01-04T00:00:00Z",
        "evaluation_interval_sealed_at": "2026-01-05T00:00:00Z",
        "prospective_observations": 0,
    }


def test_prospective_readiness_requires_hash_binding_and_ordered_freezes(tmp_path):
    from quant.eda.features.benchmark.research_evidence import evaluate_prospective_readiness

    evidence = _ready_evidence(tmp_path)
    assert evaluate_prospective_readiness(evidence, base_directory=tmp_path)["status"] == "READY_FOR_FUTURE_COLLECTION"
    evidence["frozen_protocol_sha256"] = "0" * 64
    assert "frozen_protocol_hash:mismatch" in evaluate_prospective_readiness(evidence, base_directory=tmp_path)["missing_requirements"]
    evidence = _ready_evidence(tmp_path)
    evidence["evaluation_interval_sealed_at"] = "2026-01-01T00:00:00Z"
    assert "freeze_chronology:invalid" in evaluate_prospective_readiness(evidence, base_directory=tmp_path)["missing_requirements"]


def test_prospective_placeholder_refs_and_pre_freeze_observations_are_blocked(tmp_path):
    from quant.eda.features.benchmark.research_evidence import evaluate_prospective_readiness

    evidence = _ready_evidence(tmp_path)
    evidence["written_predictive_authorization_ref"] = "yes"
    evidence["prospective_observations"] = 1
    evidence["prospective_observation_started_at"] = "2026-01-04T00:00:00Z"
    result = evaluate_prospective_readiness(evidence, base_directory=tmp_path)
    assert result["status"] == "BLOCKED"
    assert "written_predictive_authorization_ref:unresolved" in result["missing_requirements"]
    assert "prospective_observation_started_at:before_freeze" in result["missing_requirements"]


def test_unauthorized_target_generation_fails_closed_and_decision_is_deterministic():
    evidence = EligibilityEvidence(
        dataset_id="public.market_prices",
        feature_engineering_verified=True,
        source_lineage_verified=True,
        dataset_authorized=True,
        authorization_by_operation={"target_generation": False},
        target_construction_eligible=True,
    )
    first = evaluate_eligibility(evidence, operation="target_generation")
    second = evaluate_eligibility(evidence, operation="target_generation")
    assert first == second
    assert first["status"] == "INELIGIBLE"
    assert first["gates"]["G4b_operation_authorized"]["status"] == "FAIL"


def test_phase73_figure_names_exports_and_hash_manifest_are_consistent():
    root = Path(__file__).resolve().parents[2]
    output = root / "reports/figures/phase73"
    manifest = json.loads((output / "figure_manifest.json").read_text())
    figures = manifest["figures"]
    families = {entry["figure_id"] for entry in figures}
    assert len(figures) == 6
    assert families == {
        "pit_evidence_coverage", "operation_rights_matrix", "holdout_exposure_timeline",
        "predictive_eligibility_dependencies", "prospective_evaluation_design", "research_blocker_matrix",
    }
    for entry in figures:
        assert entry["generated_at_utc"].endswith("Z")
        stems = set()
        for rel, expected in entry["source_hashes"].items():
            assert hashlib.sha256((root / rel).read_bytes()).hexdigest() == expected
        for rel, expected in entry["output_hashes"].items():
            path = root / rel
            assert path.is_file()
            assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
            assert path.suffix[1:] in {"png", "svg", "pdf"}
            assert re.fullmatch(r"\d{4}-\d{2}-\d{2}_phase73_[a-z0-9_]+(?:_v\d+)?\.(png|svg|pdf)", path.name)
            stems.add(path.stem.rsplit("_v", 1)[0] if re.search(r"_v\d+$", path.stem) else path.stem)
        assert len(stems) == 1
        assert set(entry["output_hashes"]) == set(entry["output_paths"])


def test_phase73_exports_refuse_overwrite_and_preserve_existing_bytes(tmp_path):
    first = plt.figure()
    first.subplots().plot([0, 1], [0, 1])
    exports = export_figure(first, output_directory=tmp_path, basename="2026-11-13_phase73_test_figure")
    prior = {item["path"]: Path(item["path"]).read_bytes() for item in exports}
    second = plt.figure()
    second.subplots().plot([0, 1], [1, 0])
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        export_figure(second, output_directory=tmp_path, basename="2026-11-13_phase73_test_figure")
    for path, content in prior.items():
        assert Path(path).read_bytes() == content
    plt.close(second)

