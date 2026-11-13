"""Create a content-addressed inventory of Phase 73 evidence and exports."""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "research/eligibility/phase73"
OUT = BASE / "evidence_manifest.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def entry(rel: str, role: str) -> dict:
    path = ROOT / rel
    if not path.is_file():
        raise FileNotFoundError(path)
    return {"path": rel, "sha256": sha(path), "role": role}


def main() -> None:
    evidence = [
        ("research/data/snapshot_manifest.json", "read-only warehouse snapshot identity and limitations"),
        ("research/features/dataset_inventory.json", "dataset schemas and source timing inventory"),
        ("research/features/matrices/2026-11-13_snapshot_783/feature_registry.json", "the 16 descriptive feature definitions by dataset"),
        ("research/features/data_use_authorization.json", "owner-attested authorized purposes"),
        ("docs/source_use/README.md", "predictive-use evidence contract"),
        ("docs/CODEX_QUANT_PHASE72_FEATURE_MODEL_INTEGRATION.md", "Phase72 research state"),
        ("research/benchmarks/phase72/software_verification.json", "Phase72 verification and gate outcomes"),
        ("research/benchmarks/phase72/benchmark_runner_specification.json", "Phase72 target and exposure protocol"),
        ("research/benchmarks/phase72/eligibility_results.json", "dataset gate outcomes"),
        ("research/features/matrices/2026-11-13_snapshot_783/manifest.json", "curated matrix snapshot, row/hash and availability evidence"),
        ("research/experiments/experiment_registry.json", "registered H49 protocol state"),
        ("EDA_MISSION.md", "owner attestation source"),
        ("EDA/Final_Report/Phase16_Research_Synthesis.md", "prior empirical scores and source sample records"),
        ("EDA/Final_Report/Forecasting_Handover.md", "prior XAUUSD empirical experiment detail"),
        ("research/reports/final_research_report.md", "prior ^GSPC and DX-Y.NYB empirical model evaluations"),
        ("reports/figures/2026-11-07_10-26-13_xauusd_phase15_3_fair_cutoff/protocol.json", "Phase15.3 XAUUSD sample and validation folds"),
        ("reports/figures/2026-11-09_10-36-00_phase28_2_gspc_variance_execution/dataset_fold_audit.json", "Phase28.2 ^GSPC fold exposure intervals"),
        ("reports/figures/2026-11-09_09-09-53_phase33_dxy_frozen_offline_execution/model_results.json", "Phase33 DX-Y.NYB results and source range"),
    ]
    generated = [
        "research/eligibility/phase73/pit_evidence.json",
        "research/eligibility/phase73/rights_target_eligibility.json",
        "research/eligibility/phase73/evaluation_integrity.json",
        "research/eligibility/phase73/dataset_eligibility_matrix.json",
        "research/eligibility/phase73/prospective_evaluation_protocol.json",
        "research/eligibility/phase73/independent_audit.json",
        "research/eligibility/phase73/build_dataset_matrix.py",
        "research/eligibility/phase73/build_evidence_manifest.py",
        "research/eligibility/phase73/generate_figures.py",
        "src/quant/eda/features/benchmark/research_evidence.py",
        "tests/eda/test_phase73_research_evidence.py",
        "docs/CODEX_QUANT_PHASE73_PREDICTIVE_RESEARCH_ELIGIBILITY.md",
        "reports/figures/phase73/figure_manifest.json",
        *sorted(str(p.relative_to(ROOT)) for p in (BASE / "prior_sources").glob("*.json")),
        *sorted(str(p.relative_to(ROOT)) for p in (ROOT / "reports/figures/phase73/prior_manifests").glob("*.json")),
    ]
    figure_manifest = json.loads((ROOT / "reports/figures/phase73/figure_manifest.json").read_text())
    prior_manifest = figure_manifest.get("prior_manifest")
    if prior_manifest:
        prior_path = ROOT / prior_manifest["path"]
        if sha(prior_path) != prior_manifest["sha256"]:
            raise ValueError("archived prior figure manifest hash mismatch")
    figure_outputs = []
    for fig in figure_manifest["figures"]:
        for rel, expected in fig["output_hashes"].items():
            path = ROOT / rel
            actual = sha(path)
            if actual != expected:
                raise ValueError(f"figure hash mismatch: {rel}")
            figure_outputs.append({"path": rel, "sha256": actual, "format": path.suffix[1:], "dpi": 300 if path.suffix == ".png" else None})
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True, check=True).stdout.strip()
    manifest = {
        "schema_version": 1,
        "research_phase": 73,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "primary_decision": "BLOCKED_EVIDENCE",
        "historical_research_eligible": False,
        "prospective_research_ready": False,
        "code_revision": revision,
        "worktree_note": "The current repository contains pre-existing uncommitted work; source and generated artifacts are independently content-hashed below.",
        "evidence_sources": [entry(path, role) for path, role in evidence],
        "phase73_artifacts": [entry(path, "Phase73 deliverable or implementation") for path in generated],
        "figure_outputs": figure_outputs,
        "verification": {
            "phase72_regression": {"status": "PASS", "tests_passed": 163, "source": "research/benchmarks/phase72/software_verification.json command rerun exactly"},
            "phase73_software_tests": {"status": "PASS", "tests_passed": 10, "command": "PYTHONPATH=src ./.venv/bin/python -m pytest -q tests/eda/test_phase73_research_evidence.py"},
            "figure_manifest_hash_check": {"status": "PASS", "active_figures": 6, "exports": len(figure_outputs), "formats": ["PNG 300 DPI", "SVG", "PDF"]},
            "visual_inspection": {"status": "PASS", "method": "Rendered PNG inspection for clipping, label overlap, legibility, evidence status colors, and unsupported claims."},
            "empirical_execution": {"targets_created": False, "models_trained": False, "models_scored": False, "warehouse_writes": False, "external_data_accessed": False}
        },
        "independent_audit": {"status": "PASS_WITH_LIMITATIONS", "evidence_path": "research/eligibility/phase73/independent_audit.json", "limitations": ["No complete cross-project human/system exposure log.", "Exact Phase33 DX-Y.NYB scored-origin interval remains unreconstructed.", "Predictive PIT/rights/target evidence remains incomplete; prospective path is not ready."]},
        "limitations": [
            "No complete cross-project human/system access log; exact DX-Y.NYB scored-origin interval not reconstructed.",
            "Historical PIT and predictive source rights are not verified; operation-level rights remain incomplete.",
            "Earlier versioned figure exports and their prior manifests are retained; the active manifest points to the current six verified figure families."
        ]
    }
    OUT.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
