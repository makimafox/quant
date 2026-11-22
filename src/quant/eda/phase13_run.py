"""Build a deterministic audit of data evidence and readiness without model scoring.

The audit describes repository observations. It never authenticates public labels,
infers absent clocks, reads sealed holdout bars, or computes model performance.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from quant.eda.data_capability import inspect_capabilities
from quant.eda.acquisition.contracts import load_trusted_reviewer_keys
from quant.eda.forward import forward_collection_status, verify_precommit_protocol
from quant.eda.pit_contract import PITClocks, PITDependency, audit_pit_feature
from quant.eda.source_alignment import build_source_capability_matrix


RUN_SUFFIX = "_xauusd_phase13_data_foundation"
SCHEMA_VERSION = "1.0.0"


def _canonical_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            sort_keys=True,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            default=str,
        )
        + "\n"
    ).encode("utf-8")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _allocate_run_dir(output_root: Path, now: datetime | None = None) -> Path:
    stamp = (
        (now or datetime.now(timezone.utc))
        .astimezone(timezone.utc)
        .strftime("%Y-%m-%d_%H-%M-%S")
    )
    base = output_root / f"{stamp}{RUN_SUFFIX}"
    candidate, suffix = base, 1
    while candidate.exists():
        candidate = output_root / f"{stamp}_{suffix:02d}{RUN_SUFFIX}"
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def _evidence_requirements(capability: dict[str, Any]) -> dict[str, Any]:
    # These are explicit requirements, not assertions that the values exist.
    requirements = {
        "source_identity": "BLOCKED",
        "provider_endpoint_and_instrument_specification": "BLOCKED",
        "venue_otc_convention_quote_currency_precision": "BLOCKED",
        "session_calendar_holidays_dst_timezone": "BLOCKED",
        "bar_start_end_completion_and_publication_clocks": "BLOCKED",
        "historical_first_available_and_ingestion_clocks": "BLOCKED",
        "revision_correction_outage_policy": "BLOCKED",
        "license_retention_redistribution_rights": "BLOCKED",
        "independent_evidence_provenance_reviewer_and_validity": "BLOCKED",
        "prospective_same_feed_observations": "BLOCKED",
        "precommitted_holdout_sample_and_coverage": "BLOCKED",
        "fred_release_and_vintage_timestamps": "BLOCKED",
        "cftc_publication_and_revision_history": "BLOCKED",
        "trusted_reviewer_policy": "BLOCKED"
        if not load_trusted_reviewer_keys()
        else "PASS",
    }
    evidence_sources = []
    for item in capability.get("records", []):
        evidence_sources.append(
            {
                "source": item.get("instrument"),
                "path": item.get("path"),
                "hash": item.get("sha256"),
                "observed_fields": item.get("fields", []),
                "provider_label": "OBSERVED_LABEL_ONLY",
                "clock_status": "UNKNOWN",
                "revision_status": "UNKNOWN",
                "rights_status": "UNKNOWN",
                "pit_status": "BLOCKED",
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "overall_status": "BLOCKED",
        "classification": capability.get(
            "classification", "UNVERIFIED_EXPLORATORY_REAL"
        ),
        "requirements": requirements,
        "source_evidence": evidence_sources,
        "missing_evidence": [
            {
                "field": name,
                "status": "MISSING_OR_UNVERIFIED",
                "required_action": _evidence_action(name),
            }
            for name in requirements
        ],
        "interpretation": "Local CSV labels, hashes, connector configuration, source notes, and deterministic validation do not independently authenticate the historical source, its clocks, revisions, or rights.",
    }


def _evidence_action(name: str) -> str:
    actions = {
        "source_identity": "Obtain a dated vendor-backed source/feed statement and independently review it.",
        "provider_endpoint_and_instrument_specification": "Obtain official product/endpoint documentation identifying the exact instrument and feed.",
        "venue_otc_convention_quote_currency_precision": "Obtain the feed specification for OTC/venue convention, quote currency, price basis, and precision.",
        "session_calendar_holidays_dst_timezone": "Obtain a dated session/holiday/DST calendar with IANA timezone and coverage.",
        "bar_start_end_completion_and_publication_clocks": "Obtain source documentation and raw examples defining start/end, finalization, and publication timestamps.",
        "historical_first_available_and_ingestion_clocks": "Collect prospective immutable first-seen and local-ingestion clocks; historical values cannot be reconstructed by assumption.",
        "revision_correction_outage_policy": "Obtain correction/revision/outage policy and retain revision IDs or immutable snapshots.",
        "license_retention_redistribution_rights": "Obtain the applicable license/receipt and have an authorized data owner review storage and derived-output rights.",
        "independent_evidence_provenance_reviewer_and_validity": "Retain each evidence artifact, URI, retrieval time, issuer, SHA-256, validity and an independent review decision.",
        "prospective_same_feed_observations": "After source and rights gates pass, collect genuinely new same-feed bars prospectively.",
        "precommitted_holdout_sample_and_coverage": "Freeze the protocol before new bars arrive; satisfy sample/coverage rules and keep labels sealed until authorized one-time evaluation.",
        "fred_release_and_vintage_timestamps": "Acquire FRED release/publication clocks and real-time vintage/revision records; observation dates are insufficient.",
        "cftc_publication_and_revision_history": "Acquire CFTC publication clocks, corrections, and revision history; report/reference dates are insufficient.",
        "trusted_reviewer_policy": "Provision an independently managed reviewer key map through QUANT_TRUSTED_REVIEWERS_FILE; do not generate a key from the claim being reviewed.",
    }
    return actions[name]


def _source_reconciliation_report(source_matrix: dict[str, Any]) -> dict[str, Any]:
    """State which market-source pairs can be reconciled without implying agreement."""
    market = [
        item
        for item in source_matrix.get("sources", [])
        if item.get("asset_class") in {"gold", "silver", "DXY", "equity_index", "VIX"}
        and item.get("file_status") == "PRESENT"
    ]
    pairs = []
    for index, left in enumerate(market):
        for right in market[index + 1 :]:
            pairs.append(
                {
                    "left_source_id": left.get("source_id"),
                    "right_source_id": right.get("source_id"),
                    "status": "BLOCKED_NOT_COMPARABLE",
                    "price_comparison_performed": False,
                    "reasons": [
                        "different instrument identifiers; no independent same-instrument feed pair is established",
                        "vendor/product identity, price basis, units, and adjustment conventions are unauthenticated",
                        "session calendars, timezone, and DST behavior are unverified",
                        "bar completion and point-in-time availability clocks are missing or unverified",
                        "revision/correction policy and data rights are not evidenced",
                    ],
                }
            )
    return {
        "schema_version": "1.0.0",
        "status": "BLOCKED_NO_AUTHENTICATED_COMPARABLE_PAIRS"
        if pairs
        else "NO_COMPARABLE_PAIRS_AVAILABLE",
        "candidate_pair_count": len(pairs),
        "eligible_pair_count": 0,
        "price_comparison_count": 0,
        "policy": "Compare prices only after independent sources are proven to describe the same instrument with compatible units, sessions, and timelines. Price agreement alone does not authenticate provenance.",
        "pairs": pairs,
    }


def _collection_status(root: Path | None) -> dict[str, Any]:
    if root is None or not (root / "precommit_protocol.json").is_file():
        return {
            "status": "BLOCKED_NO_PRECOMMITTED_COLLECTION",
            "sealed_batch_count": 0,
            "sealed_bar_count": 0,
            "performance_visibility": "PROHIBITED_UNTIL_ONE_TIME_UNSEAL",
            "interpretation": "No persisted precommit collection is present at the configured path; no market rows were read.",
        }
    protocol = json.loads(
        (root / "precommit_protocol.json").read_text(encoding="utf-8")
    )
    verify_precommit_protocol(protocol)
    status = forward_collection_status(root, protocol)
    # Status-only API returns counts and hashes. Deliberately retain no bar values.
    return {
        key: value
        for key, value in status.items()
        if key not in {"features", "labels", "metrics"}
    }


def _save_availability_figure(matrix: dict[str, Any], path: Path) -> None:
    sources = matrix.get("sources", [])
    labels = [str(item.get("source_id") or item.get("asset_class")) for item in sources]
    columns = [
        "Identity",
        "Clocks",
        "Sessions /\nalignment",
        "Revisions",
        "Rights",
        "Predictive\nuse",
    ]
    rows = []
    for item in sources:
        rows.append(
            ["BLOCKED"] * (len(columns) - 1)
            + [item.get("predictive_eligibility", "BLOCKED")]
        )
    fig, ax = plt.subplots(figsize=(10, max(3.5, len(rows) * 0.32 + 1.3)))
    ax.axis("off")
    table = ax.table(
        cellText=rows,
        rowLabels=labels,
        colLabels=columns,
        cellLoc="center",
        loc="center",
        colWidths=[0.15] * len(columns),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 1.35)
    ax.set_title(
        "Phase 13 source availability capability\nBLOCKED means evidence is absent or unverified",
        pad=14,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=140, metadata={"Software": "matplotlib"})
    plt.close(fig)


def run_audit(
    repo_root: Path,
    output_root: Path,
    *,
    collection_root: Path | None = None,
    now: datetime | None = None,
) -> Path:
    repo_root, output_root = repo_root.resolve(), output_root.resolve()
    raw_capability = inspect_capabilities(repo_root)
    source_matrix = build_source_capability_matrix(repo_root)
    # Keep reports portable while binding every local source by content hash.
    for item in raw_capability.get("records", []):
        source_path = Path(item["path"])
        try:
            item["path"] = source_path.resolve().relative_to(repo_root).as_posix()
        except ValueError:
            item["path"] = source_path.as_posix()
    for item in raw_capability.get("raw_sources", []):
        source_path = Path(item["path"])
        try:
            item["path"] = source_path.resolve().relative_to(repo_root).as_posix()
        except ValueError:
            item["path"] = source_path.as_posix()
    missing = _evidence_requirements(raw_capability)
    missing["source_matrix_missing_evidence"] = [
        {
            "source_id": item.get("source_id"),
            "asset_class": item.get("asset_class"),
            "status": item.get("status"),
            "missing_evidence": item.get("missing_evidence", []),
        }
        for item in source_matrix.get("sources", [])
    ]
    pit_audits = []
    for item in source_matrix.get("sources", []):
        clocks = PITClocks()
        pit = audit_pit_feature(
            feature_id=f"source:{item.get('source_id') or item.get('asset_class')}",
            decision_time="2026-11-06T00:00:00Z",
            dependencies=[
                PITDependency(
                    str(item.get("source_id") or "unknown"),
                    "inventory-only",
                    clocks,
                    item.get("path"),
                )
            ],
            evidence_claims=None,
        )
        pit_audits.append(pit)
    collection = _collection_status(collection_root)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "phase": 13,
        "classification": "UNVERIFIED_EXPLORATORY_REAL",
        "engineering_audit_status": "COMPLETED_WITH_EXTERNAL_EVIDENCE_BLOCKERS",
        "verified_pit_data": "NO_GO",
        "verified_model_training": "NO_GO",
        "trading_claims": "NO_GO",
        "source_records": len(raw_capability.get("records", [])),
        "raw_files": len(raw_capability.get("raw_sources", [])),
        "source_evidence_status": "BLOCKED",
        "reviewer_trust_root": "CONFIGURED"
        if load_trusted_reviewer_keys()
        else "MISSING",
        "pit_contract_status": "BLOCKED_PENDING_ROW_LEVEL_EVIDENCE",
        "prospective_holdout_status": collection.get("status", "BLOCKED"),
        "macro_predictive_use": "BLOCKED_PENDING_RELEASE_AND_VINTAGE_CLOCKS",
        "cot_predictive_use": "BLOCKED_PENDING_PUBLICATION_AND_REVISION_CLOCKS",
        "model_scoring_performed": False,
        "feature_search_performed": False,
        "holdout_labels_read_or_scored": False,
        "limitations": [
            "Repository source labels and cleaning documentation are not external authentication.",
            "No network acquisition was attempted; no authorized verified feed configuration was established.",
            "Prospective same-feed bars and source-specific rights evidence are not available in the audit inputs.",
        ],
    }
    run_dir = _allocate_run_dir(output_root, now)
    raw_capability["source_alignment_matrix"] = source_matrix
    reconciliation = _source_reconciliation_report(source_matrix)
    artifacts = {
        "source_capability.json": raw_capability,
        "availability_matrix.json": source_matrix,
        "source_reconciliation.json": reconciliation,
        "missing_evidence.json": missing,
        "evidence_contract.json": {
            "schema_version": "1.0.0",
            "required_fields": [
                "origin",
                "reference",
                "sha256",
                "evidence_type",
                "issuer",
                "retrieved_at",
                "validity_start",
                "validity_end",
                "coverage_start",
                "coverage_end",
                "confidence",
                "reviewed_by",
                "reviewer_key_id",
                "review_signature",
            ],
            "status_values": ["VERIFIED", "UNVERIFIED", "MISSING", "CONFLICTED"],
            "derivation": "Status is computed from structured metadata; PIT use also requires retained local artifact bytes whose SHA-256 matches the claim.",
            "uri_only_or_public_label": "UNVERIFIED until the referenced evidence is retained and reviewed.",
            "review_attestation": "Reviewer attestation is HMAC-SHA256 over the structured claim and must verify against the externally managed QUANT_TRUSTED_REVIEWERS_FILE key map. No trust root is bundled or accepted from a CLI status flag.",
            "integrity_limit": "A matching checksum proves byte integrity only. The trusted reviewer keyset must be independently provisioned; source evidence still needs a substantive human review for issuer identity, source-product identity, historical availability, and licensing rights.",
        },
        "research_basis.json": [
            {
                "path": "docs/01_EDA_AND_STATISTICS.md",
                "section": "pre-EDA availability and provenance checklist",
                "finding": "Define actual available_at, source, license, timezone, adjustment and publication lag before analysis.",
            },
            {
                "path": "docs/02_MODELS_AND_TRADING.md",
                "section": "point-in-time temporal fields (event_time, available_at)",
                "finding": "Separate when an event occurred from when its data became available.",
            },
            {
                "path": "src/quant/data/docs/cleaning_policy_and_validation.md",
                "section": "§7.3, §8, §14.5",
                "finding": "Raw snapshots lack historical publication/available_at and COT vintage clocks; EDA date alignment is not PIT evidence.",
            },
            {
                "path": "output/pdf/Complete_EDA_Compendium.pdf",
                "section": "pp. 2, 19–20; Table 13",
                "finding": "Instrument/source details remain partly unauthenticated; external session/release-time comparisons are stated conventions, not historical availability records.",
            },
            {
                "path": "src/quant/data/docs/data_sources.md",
                "section": "§1–§4",
                "finding": "Declares provider/source labels and intended pipelines; these are inventory leads and do not establish contract, rights, bar completion or vendor-specific clocks.",
            },
        ],
        "pit_audit.json": {
            "schema_version": "1.0.0",
            "status": "BLOCKED",
            "source_audits": pit_audits,
            "interpretation": "Inventory rows have date labels only; all required point-in-time clocks and reviewed source claims remain UNKNOWN.",
        },
        "quarantine_status.json": collection,
        "audit_summary.json": summary,
    }
    for filename, value in artifacts.items():
        (run_dir / filename).write_bytes(_canonical_bytes(value))
    (run_dir / "plots").mkdir()
    _save_availability_figure(
        source_matrix, run_dir / "plots/source_availability_matrix.png"
    )
    inventory = {}
    for path in sorted(run_dir.rglob("*")):
        if path.is_file():
            inventory[path.relative_to(run_dir).as_posix()] = {
                "bytes": path.stat().st_size,
                "sha256": _sha(path),
            }
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "artifact_kind": "PHASE13_DATA_FOUNDATION_AUDIT",
        "input_hashes": {
            item["path"]: item["sha256"]
            for item in [
                *raw_capability.get("records", []),
                *raw_capability.get("raw_sources", []),
            ]
            if item.get("path") and item.get("sha256")
        },
        "artifacts": inventory,
        "reproducibility": "Core JSON is deterministic for identical source bytes and configuration; run-directory timestamp is operational metadata.",
    }
    manifest["manifest_sha256"] = hashlib.sha256(_canonical_bytes(manifest)).hexdigest()
    (run_dir / "manifest.json").write_bytes(_canonical_bytes(manifest))
    stored_manifest = json.loads(
        (run_dir / "manifest.json").read_text(encoding="utf-8")
    )
    manifest_body = {
        key: value for key, value in stored_manifest.items() if key != "manifest_sha256"
    }
    if hashlib.sha256(
        _canonical_bytes(manifest_body)
    ).hexdigest() != stored_manifest.get("manifest_sha256"):
        raise RuntimeError("manifest fingerprint verification failed")
    # Re-read every entry and fail if the on-disk artifact no longer matches.
    for name, expected in inventory.items():
        path = run_dir / name
        if path.stat().st_size != expected["bytes"] or _sha(path) != expected["sha256"]:
            raise RuntimeError(f"artifact integrity verification failed: {name}")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit data evidence and PIT readiness; does not score models or read holdout bars."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output-root", type=Path, default=Path("reports/figures"))
    parser.add_argument(
        "--collection-root",
        type=Path,
        help="Optional persisted precommit collection directory; only status/count metadata is read.",
    )
    args = parser.parse_args()
    run = run_audit(
        args.repo_root, args.output_root, collection_root=args.collection_root
    )
    print(
        json.dumps(
            {
                "status": "AUDIT_WRITTEN",
                "run_dir": str(run),
                "summary": str(run / "audit_summary.json"),
                "manifest": str(run / "manifest.json"),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
