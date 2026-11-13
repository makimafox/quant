"""Build the Phase 73 dataset matrix from recorded local evidence only."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research/eligibility/phase73/dataset_eligibility_matrix.json"


def main() -> None:
    phase72 = json.loads((ROOT / "research/benchmarks/phase72/eligibility_results.json").read_text())
    inventory = json.loads((ROOT / "research/features/dataset_inventory.json").read_text())
    pit = json.loads((ROOT / "research/eligibility/phase73/pit_evidence.json").read_text())
    rights = json.loads((ROOT / "research/eligibility/phase73/rights_target_eligibility.json").read_text())
    exposure = json.loads((ROOT / "research/eligibility/phase73/evaluation_integrity.json").read_text())
    feature_registry = json.loads((ROOT / "research/features/matrices/2026-11-13_snapshot_783/feature_registry.json").read_text())
    phase72_rows = {row["dataset_id"]: row for row in phase72["datasets"]}
    inventory_rows = {row["dataset_id"]: row for row in inventory["datasets"]}
    pit_rows = {row["dataset_id"]: row for row in pit["datasets"]}
    rights_rows = {row["dataset_id"]: row for row in rights["dataset_target_assessments"]}
    exposure_rows = {row["dataset_id"]: row for row in exposure["historical_interval_assessment"]["datasets"]}
    feature_rows = {}
    for feature in feature_registry:
        feature_rows.setdefault(feature["dataset_id"], []).append(feature["feature_id"])

    dataset_ids = ["public.market_prices", "public.macro_indicators", "public.cot_positioning"]
    rows = []
    for dataset_id in dataset_ids:
        phase = phase72_rows[dataset_id]
        inv = inventory_rows[dataset_id]
        timing = pit_rows[dataset_id]
        right = rights_rows[dataset_id]
        exposed = exposure_rows[dataset_id]
        rows.append({
            "dataset_id": dataset_id,
            "instrument_or_economic_series": timing.get("instruments", timing.get("series")),
            "source_snapshot": {"id": timing["source_snapshot_id"], "immutable_export": False,
                                "evidence": timing["snapshot_evidence"]},
            "feature_groups": {"feature_ids": sorted(feature_rows.get(dataset_id, [])), "classification": "HISTORICAL_DESCRIPTIVE_ONLY"},
            "feature_engineering_status": "VERIFIED" if phase["gates"]["G1_feature_engineering_verified"]["status"] == "PASS" else "UNVERIFIED",
            "source_lineage_status": "VERIFIED" if phase["gates"]["G2_source_lineage_verified"]["status"] == "PASS" else "UNVERIFIED",
            "historical_pit_status": timing["applicable_operations"]["historical_predictive_model_research"].split(":")[0] if timing["applicable_operations"]["historical_predictive_model_research"].startswith("BLOCKED") else "UNVERIFIED",
            "predictive_use_rights_status": right["predictive_use_rights"],
            "target_construction_status": right["target_construction"],
            "evaluation_integrity_status": exposed["exposure_status"],
            "model_execution_eligibility": "BLOCKED_EVIDENCE",
            "operation_decisions": {
                "descriptive_research": "PARTIALLY_VERIFIED_OWNER_ATTESTED",
                "feature_engineering": "PARTIALLY_VERIFIED_OWNER_ATTESTED; HISTORICAL_DESCRIPTIVE_ONLY",
                "target_construction": "BLOCKED_OR_UNVERIFIED",
                "model_training": "BLOCKED_OR_UNVERIFIED",
                "model_evaluation": "BLOCKED_OR_UNVERIFIED",
                "publication_or_export": "UNVERIFIED"
            },
            "blocking_reasons": [
                "Historical source availability/publication and revision-vintage history do not establish point-in-time values.",
                "Predictive-use permission is not verified for this dataset/source/operation.",
                "Target construction is not authorized or verified; no empirical target was created.",
                "No historical interval can be certified untouched; Phase 72 G6 fails."
            ],
            "required_next_evidence": [
                "Authenticated source publication/first-availability and revision history tied to exact value/version and immutable snapshot.",
                "Independent rights evidence scoped to source, instrument, target construction, training, evaluation, and any publication/export.",
                "Protocol-bound target specification and source timing proof before labels are constructed.",
                "Complete interval exposure/access history or a future cohort collected after preregistration and freezes."
            ],
            "evidence_refs": {
                "inventory": "research/features/dataset_inventory.json",
                "feature_definitions": "research/features/matrices/2026-11-13_snapshot_783/feature_registry.json",
                "feature_and_lineage_gates": "research/benchmarks/phase72/eligibility_results.json",
                "pit": "research/eligibility/phase73/pit_evidence.json",
                "rights_and_targets": "research/eligibility/phase73/rights_target_eligibility.json",
                "exposure": "research/eligibility/phase73/evaluation_integrity.json"
            }
        })
    rows.append({
        "dataset_id": "public.quant_daily_features",
        "instrument_or_economic_series": "Gold-session aligned derived features",
        "source_snapshot": {"id": "783:783:", "immutable_export": False, "evidence": ["research/data/snapshot_manifest.json"]},
        "feature_groups": "Derived cross-source session-aligned feature table; 2,068 rows in prior read-only inventory.",
        "feature_engineering_status": "PARTIALLY_VERIFIED",
        "source_lineage_status": "PARTIALLY_VERIFIED",
        "historical_pit_status": "UNVERIFIED",
        "predictive_use_rights_status": "UNVERIFIED",
        "target_construction_status": "UNVERIFIED; BLOCKED",
        "evaluation_integrity_status": "UNVERIFIED",
        "model_execution_eligibility": "BLOCKED_EVIDENCE",
        "operation_decisions": {"descriptive_research": "PARTIALLY_VERIFIED", "feature_engineering": "PARTIALLY_VERIFIED", "target_construction": "BLOCKED_OR_UNVERIFIED", "model_training": "BLOCKED_OR_UNVERIFIED", "model_evaluation": "BLOCKED_OR_UNVERIFIED", "publication_or_export": "UNVERIFIED"},
        "blocking_reasons": ["Derived joins are explicitly session-aligned, not point-in-time; individual dependency clocks are missing.", "No dataset-specific rights or target eligibility evidence was found.", "No instrument-scoped historical evaluation integrity record exists."],
        "required_next_evidence": ["Rebuild from dependency-level as-of evidence only after source rights pass.", "Verify every source dependency's publication, availability, ingestion, revision, snapshot, and cutoff.", "Document operation-specific rights and complete exposure history or prospective cohort."],
        "evidence_refs": {"pit": "research/eligibility/phase73/pit_evidence.json#/datasets/public.quant_daily_features", "inventory": "research/data/snapshot_manifest.json", "timestamp_review": "research/audits/phase59_timestamp_metadata_review.md"}
    })
    OUT.write_text(json.dumps({
        "schema_version": 1,
        "phase": 73,
        "generated_from_local_evidence_only": True,
        "evidence_standard": "VERIFIED claims require a cited artifact, location, snapshot identity, timestamp semantics and verification method. Missing evidence remains UNVERIFIED and blocks dependent predictive operations.",
        "primary_decision": "BLOCKED_EVIDENCE",
        "historical_predictive_research": "BLOCKED_EVIDENCE",
        "prospective_research": "POSSIBLE_ONLY_AFTER_RIGHTS_AND_CAPTURE_GATES_PASS; NOT_READY",
        "datasets": rows,
        "empirical_targets_created": False,
        "models_trained_or_scored": False
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
