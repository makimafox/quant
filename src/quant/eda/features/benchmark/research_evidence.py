"""Fail-closed helpers for Phase 73 research evidence and prospective protocols."""

from __future__ import annotations

from datetime import datetime
import hashlib
from enum import StrEnum
from pathlib import Path
from typing import Any, Mapping, Sequence


class EvidenceStatus(StrEnum):
    VERIFIED = "VERIFIED"
    PARTIALLY_VERIFIED = "PARTIALLY_VERIFIED"
    UNVERIFIED = "UNVERIFIED"
    CONTRADICTED = "CONTRADICTED"
    NOT_APPLICABLE = "NOT_APPLICABLE"


def _parse_timestamp(value: Any, field: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty ISO-8601 timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{field} is not a valid ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field} must include a timezone")
    return parsed


def verify_pit_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Assess one row's PIT evidence without substituting missing clocks.

    Required clocks are observation_time, source_publication_time,
    source_available_at, warehouse_ingested_at, and prediction_cutoff.
    A revision marker must be explicitly false for a historical value to pass.
    """
    clocks = (
        "observation_time",
        "source_publication_time",
        "source_available_at",
        "warehouse_ingested_at",
        "prediction_cutoff",
    )
    missing = [name for name in clocks if record.get(name) in (None, "")]
    if missing:
        return {
            "status": EvidenceStatus.UNVERIFIED,
            "missing_clocks": missing,
            "reason": "Required source timing evidence is absent; timestamps are not inferred.",
        }
    try:
        parsed = {name: _parse_timestamp(record[name], name) for name in clocks}
    except ValueError as exc:
        return {
            "status": EvidenceStatus.CONTRADICTED,
            "missing_clocks": [],
            "reason": str(exc),
        }
    if not record.get("snapshot_id"):
        return {
            "status": EvidenceStatus.UNVERIFIED,
            "missing_clocks": [],
            "reason": "A single identified source snapshot is required.",
        }
    if record.get("revised") is True:
        return {
            "status": EvidenceStatus.CONTRADICTED,
            "missing_clocks": [],
            "reason": "The observation was revised after the recorded value.",
        }
    if record.get("revised") is not False:
        return {
            "status": EvidenceStatus.UNVERIFIED,
            "missing_clocks": [],
            "reason": "Revision/vintage status is not verified as unchanged.",
        }
    if parsed["source_available_at"] < parsed["source_publication_time"]:
        return {
            "status": EvidenceStatus.CONTRADICTED,
            "missing_clocks": [],
            "reason": "Availability precedes source publication.",
        }
    if parsed["warehouse_ingested_at"] < parsed["source_available_at"]:
        return {
            "status": EvidenceStatus.CONTRADICTED,
            "missing_clocks": [],
            "reason": "Warehouse ingestion precedes source availability.",
        }
    if parsed["warehouse_ingested_at"] > parsed["prediction_cutoff"]:
        return {
            "status": EvidenceStatus.CONTRADICTED,
            "missing_clocks": [],
            "reason": "Observation was ingested after prediction cutoff.",
        }
    if parsed["source_available_at"] > parsed["prediction_cutoff"]:
        return {
            "status": EvidenceStatus.CONTRADICTED,
            "missing_clocks": [],
            "reason": "Feature was unavailable at prediction cutoff.",
        }
    return {"status": EvidenceStatus.VERIFIED, "missing_clocks": [], "reason": None}


def evaluate_prospective_readiness(
    evidence: Mapping[str, Any], *, base_directory: str | Path = "."
) -> dict[str, Any]:
    """Check hash-bound prerequisites for future-only evaluation.

    Evidence references must resolve to files under ``base_directory`` and
    match their recorded SHA-256. Reviewer hashes must match the same bytes.
    The result never claims that evaluation occurred.
    """
    required = (
        "written_predictive_authorization_ref",
        "protocol_preregistered_at",
        "feature_definitions_frozen_at",
        "target_definition_frozen_at",
        "evaluation_interval_sealed_at",
        "holdout_access_log_ref",
        "model_configuration_frozen_at",
        "source_provenance_contract_ref",
        "authorization_status",
        "authorization_evidence_sha256",
        "reviewed_authorization_evidence_sha256",
        "protocol_ref",
        "protocol_sha256",
        "frozen_protocol_sha256",
        "source_provenance_contract_sha256",
        "holdout_access_log_sha256",
    )
    missing = [key for key in required if not evidence.get(key)]
    for key in required:
        if key.endswith("_at") and evidence.get(key):
            try:
                _parse_timestamp(evidence[key], key)
            except ValueError:
                missing.append(f"{key}:invalid")
    observations = evidence.get("prospective_observations", 0)
    if type(observations) is not int or observations < 0:
        raise ValueError("prospective_observations must be a nonnegative integer")
    base = Path(base_directory).resolve()
    hash_pairs = (
        ("written_predictive_authorization_ref", "authorization_evidence_sha256"),
        ("protocol_ref", "protocol_sha256"),
        ("source_provenance_contract_ref", "source_provenance_contract_sha256"),
        ("holdout_access_log_ref", "holdout_access_log_sha256"),
    )
    for ref_key, hash_key in hash_pairs:
        ref = evidence.get(ref_key)
        if not ref:
            continue
        path = (base / str(ref)).resolve()
        if not path.is_relative_to(base) or not path.is_file():
            missing.append(f"{ref_key}:unresolved")
            continue
        expected = evidence.get(hash_key)
        if not isinstance(expected, str) or len(expected) != 64:
            missing.append(f"{hash_key}:invalid")
            continue
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            missing.append(f"{hash_key}:mismatch")
    if evidence.get("authorization_status") != "VERIFIED":
        missing.append("authorization_status:not_verified")
    if evidence.get("authorization_evidence_sha256") != evidence.get(
        "reviewed_authorization_evidence_sha256"
    ):
        missing.append("authorization_review_hash:mismatch")
    if evidence.get("protocol_sha256") != evidence.get("frozen_protocol_sha256"):
        missing.append("frozen_protocol_hash:mismatch")
    time_order = (
        "protocol_preregistered_at",
        "feature_definitions_frozen_at",
        "target_definition_frozen_at",
        "model_configuration_frozen_at",
        "evaluation_interval_sealed_at",
    )
    parsed_times = []
    for key in time_order:
        if evidence.get(key):
            try:
                parsed_times.append(_parse_timestamp(evidence[key], key))
            except ValueError:
                pass
    if len(parsed_times) == len(time_order) and parsed_times != sorted(parsed_times):
        missing.append("freeze_chronology:invalid")
    observation_time = evidence.get("prospective_observation_started_at")
    if observations > 0:
        if not observation_time:
            missing.append("prospective_observation_started_at")
        else:
            try:
                if parsed_times and _parse_timestamp(
                    observation_time, "prospective_observation_started_at"
                ) <= max(parsed_times):
                    missing.append("prospective_observation_started_at:before_freeze")
            except ValueError:
                missing.append("prospective_observation_started_at:invalid")
    missing = sorted(set(missing))
    status = (
        "BLOCKED"
        if missing
        else "READY_FOR_FUTURE_COLLECTION"
        if observations == 0
        else "COLLECTION_IN_PROGRESS"
    )
    return {
        "status": status,
        "missing_requirements": sorted(set(missing)),
        "prospective_observations": observations,
        "evaluation_completed": False,
        "interpretation": "Protocol readiness does not establish that future observations exist or evaluation occurred.",
    }


def require_single_snapshot(records: Sequence[Mapping[str, Any]]) -> str:
    """Return the common snapshot ID or reject mixed/missing snapshot inputs."""
    snapshot_ids = {record.get("snapshot_id") for record in records}
    if (
        not records
        or None in snapshot_ids
        or "" in snapshot_ids
        or len(snapshot_ids) != 1
    ):
        raise ValueError("evidence records must use one non-empty source snapshot")
    return str(next(iter(snapshot_ids)))
