"""Phase 83 source-cohort integrity checks; no source rows loaded."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_phase83_inventory_matches_phase80_relation_hashes_and_snapshot():
    phase83 = json.loads((ROOT / "research/quant/phase83/snapshot_manifest.json").read_text())
    phase80 = json.loads((ROOT / "research/quant/phase80/snapshot_manifest.json").read_text())
    assert phase83["snapshot_id"] == "787:787:"
    assert phase83["relation_hashes_sha256"] == phase80["relation_manifests"]
    inventory = json.loads((ROOT / "research/quant/phase83/warehouse_inventory.json").read_text())
    assert inventory["transaction"]["transaction_read_only"] == "on"
    assert inventory["transaction"]["snapshot_id"] == phase83["snapshot_id"]
    assert len(inventory["relations"]) == 5
    assert {r["dataset_id"] for r in inventory["relations"]} == set(phase83["relation_hashes_sha256"])


def test_phase83_feature_registry_uses_only_current_snapshot():
    registry = json.loads((ROOT / "research/quant/phase83/feature_candidate_registry.json").read_text())
    assert registry["snapshot_id"] == "787:787:"
    assert registry["candidate_count"] == 9
    assert {x["snapshot_id"] for x in registry["candidates"]} == {"787:787:"}
    assert all(x["predictive_eligible"] is False for x in registry["candidates"])


def test_no_empirical_prediction_artifact_when_gate_blocks():
    eligibility = json.loads((ROOT / "research/quant/phase83/execution_eligibility.json").read_text())
    assert eligibility["existing_gate"]["status"] == "INELIGIBLE"
    assert eligibility["model_eligible_datasets"] == []
    assert eligibility["empirical_target_construction_performed"] is False
    assert not (ROOT / "research/quant/phase83/walk_forward_predictions.parquet").exists()


def test_existing_runner_blocks_all_horizons_before_empirical_suppliers():
    result = json.loads((ROOT / "research/quant/phase83/agents/models/runner_dryrun_results.json").read_text())
    assert result["snapshot_id"] == "787:787:"
    assert result["invariants"] == {
        "no_data_supplier_invoked": True,
        "no_target_construction": True,
        "no_model_fit": True,
        "no_prediction_artifacts": True,
    }
    assert [row["eligibility"]["status"] for row in result["horizons"]] == ["INELIGIBLE"] * 3
    assert all(not row["data_supplier_invoked"] for row in result["horizons"])
    assert all(not row["target_construction_performed"] for row in result["horizons"])
    assert all(not row["model_fit_performed"] for row in result["horizons"])


def test_feature_group_manifest_has_no_executable_empirical_group():
    groups = json.loads((ROOT / "research/quant/phase83/agents/selection/group_availability.json").read_text())
    assert groups["model_execution_gate_status"] == "INELIGIBLE"
    assert groups["executable_groups"] == []
    assert all(
        value["status"] == "NO_ELIGIBLE_FEATURES"
        for key, value in groups["groups"].items()
        if key != "no_engineered_features"
    )
