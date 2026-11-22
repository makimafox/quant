"""Precommitted, append-only collection contracts for prospective holdout bars.

This module validates timing and provenance metadata only. It deliberately does
not calculate returns, labels, target summaries, or feature performance.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any

import pandas as pd

from quant.eda.acquisition.contracts import (
    EvidenceClaim,
    EvidenceStatus,
    evidence_artifact_status,
)


REQUIRED_FORWARD_EVIDENCE = (
    "source_id",
    "instrument_id",
    "clock_semantics",
    "session_calendar",
    "revision_policy",
    "rights",
)


SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
REQUIRED_BAR_COLUMNS = (
    "source_id",
    "instrument_id",
    "bar_start",
    "bar_end",
    "bar_completed_at",
    "available_at",
    "ingested_at",
    "is_complete",
    "revision_id",
)


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _require_sha256(value: str, name: str) -> str:
    if not isinstance(value, str) or SHA256_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 hex digest")
    return value


def _strict_utc(value: Any, name: str) -> pd.Timestamp:
    try:
        result = pd.Timestamp(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a valid timezone-aware timestamp") from exc
    if pd.isna(result) or result.tzinfo is None or result.utcoffset() is None:
        raise ValueError(f"{name} must be a valid timezone-aware timestamp")
    return result.tz_convert("UTC")


def create_precommit_protocol(
    *,
    development_cutoff: Any,
    source_id: str,
    instrument_id: str,
    horizons: list[int],
    development_input_sha256: str,
    code_sha256: str,
    feature_catalog_sha256: str,
    scoring_config_sha256: str,
    precommitted_at: Any | None = None,
    source_identity_status: str = "UNVERIFIED",
    source_identity_evidence_sha256: str | None = None,
    source_identity_evidence_ref: str | None = None,
    source_identity_evidence_claim: EvidenceClaim | dict[str, Any] | None = None,
    source_evidence_claims: dict[str, EvidenceClaim | dict[str, Any]] | None = None,
    untouched_governance_status: str = "UNVERIFIED",
    minimum_targets_per_horizon: int = 10,
    embargo_native_observations: int = 0,
) -> dict[str, Any]:
    """Freeze the input, source, horizons and one-time scoring rules before capture.

    Evidence statuses are declarations from the caller, not independently
    authenticated by this module. The default protocol is therefore blocked.
    """
    cutoff = _strict_utc(development_cutoff, "development_cutoff")
    committed = _strict_utc(
        precommitted_at or datetime.now(timezone.utc), "precommitted_at"
    )
    if not source_id or not instrument_id:
        raise ValueError("source_id and instrument_id are required")
    if committed < cutoff:
        raise ValueError("precommitted_at must not precede the development cutoff")
    if not horizons or any(not isinstance(h, int) or h < 1 for h in horizons):
        raise ValueError("horizons must be non-empty positive integers")
    horizon_set = sorted(set(horizons))
    if len(horizon_set) != len(horizons):
        raise ValueError("horizons must be unique")
    if minimum_targets_per_horizon < 1 or embargo_native_observations < 0:
        raise ValueError(
            "minimum targets must be positive and embargo cannot be negative"
        )
    hashes = {
        "development_input_sha256": _require_sha256(
            development_input_sha256, "development_input_sha256"
        ),
        "code_sha256": _require_sha256(code_sha256, "code_sha256"),
        "feature_catalog_sha256": _require_sha256(
            feature_catalog_sha256, "feature_catalog_sha256"
        ),
        "scoring_config_sha256": _require_sha256(
            scoring_config_sha256, "scoring_config_sha256"
        ),
    }
    if source_identity_evidence_sha256 is not None:
        hashes["source_identity_evidence_sha256"] = _require_sha256(
            source_identity_evidence_sha256, "source_identity_evidence_sha256"
        )
    claims: dict[str, EvidenceClaim] = {}
    source_claim_input = source_evidence_claims
    if source_claim_input is None and source_identity_evidence_claim is not None:
        source_claim_input = {"source_id": source_identity_evidence_claim}
    for name, value in (source_claim_input or {}).items():
        claims[name] = (
            _evidence_claim_from_dict(value) if isinstance(value, dict) else value
        )
    identity_verified, _ = _verify_forward_evidence(claims, source_id, instrument_id)
    identity_claim = claims.get("source_id")
    # Never trust the caller's status string. Derive it from the retained,
    # hash-checked claim and the externally configured reviewer trust root.
    derived_source_status = "VERIFIED" if identity_verified else "UNVERIFIED"
    if source_identity_status == "VERIFIED" and not identity_verified:
        derived_source_status = "UNVERIFIED"
    body = {
        "schema_version": 1,
        "protocol_status": "PRECOMMITTED",
        "development_cutoff_exclusive": cutoff.isoformat(),
        "precommitted_at": committed.isoformat(),
        "source_id": source_id,
        "instrument_id": instrument_id,
        "source_identity_status": derived_source_status,
        "source_identity_evidence_sha256": identity_claim.sha256
        if identity_claim is not None
        else hashes.get("source_identity_evidence_sha256"),
        "source_identity_evidence_ref": identity_claim.reference
        if identity_claim is not None
        else source_identity_evidence_ref,
        "source_identity_evidence_claim": identity_claim.to_dict()
        if identity_claim is not None
        else None,
        "source_evidence_claims": {
            name: claim.to_dict() for name, claim in sorted(claims.items())
        },
        "untouched_governance_status": untouched_governance_status,
        "hashes": {
            key: value
            for key, value in hashes.items()
            if key != "source_identity_evidence_sha256"
        },
        "source_evidence_sha256": identity_claim.sha256
        if identity_claim is not None
        else hashes.get("source_identity_evidence_sha256"),
        "horizons_native_observations": horizon_set,
        "minimum_labeled_targets_per_horizon": minimum_targets_per_horizon,
        "minimum_contiguous_bars_by_horizon": {
            str(h): minimum_targets_per_horizon + h for h in horizon_set
        },
        "sample_sufficiency_rationale": (
            "This is an operational floor, not a power calculation. Overlapping labels and serial dependence reduce effective sample size; "
            "a separate prespecified power analysis is required for inferential or model-readiness claims."
        ),
        "embargo_native_observations": embargo_native_observations,
        "boundary_rule": "bar_start must be strictly later than development_cutoff_exclusive; capture ingested_at must be at or after precommitted_at",
        "required_bar_fields": list(REQUIRED_BAR_COLUMNS),
        "evaluation_rule": "Keep collection sealed; expose only row/quality counts before unsealing; evaluate each declared horizon once with the frozen scorer; never tune, select, or reorder features using holdout results.",
        "performance_visibility": "PROHIBITED_UNTIL_ONE_TIME_UNSEAL",
    }
    body["protocol_sha256"] = _sha256(_canonical_json(body))
    return body


def write_precommit_protocol_once(path: Path, protocol: dict[str, Any]) -> str:
    """Persist the protocol once; refuse to overwrite an existing commitment."""
    verify_precommit_protocol(protocol)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(protocol, indent=2, sort_keys=True, allow_nan=False) + "\n"
    try:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(payload)
    except FileExistsError as exc:
        raise FileExistsError(f"precommit protocol already exists: {path}") from exc
    return _sha256(payload.encode("utf-8"))


def verify_precommit_protocol(protocol: dict[str, Any]) -> None:
    """Reject changed or malformed protocol records."""
    if not isinstance(protocol, dict) or protocol.get("schema_version") != 1:
        raise ValueError("unsupported or missing forward protocol schema")
    recorded = protocol.get("protocol_sha256")
    _require_sha256(recorded, "protocol_sha256")
    body = {key: value for key, value in protocol.items() if key != "protocol_sha256"}
    if _sha256(_canonical_json(body)) != recorded:
        raise ValueError("precommit protocol fingerprint mismatch")
    if protocol.get("source_identity_status") == "VERIFIED":
        claims = {
            name: _evidence_claim_from_dict(record)
            for name, record in (protocol.get("source_evidence_claims") or {}).items()
        }
        verified, reasons = _verify_forward_evidence(
            claims, str(protocol.get("source_id")), str(protocol.get("instrument_id"))
        )
        identity_claim = claims.get("source_id")
        if (
            not verified
            or identity_claim is None
            or identity_claim.sha256 != protocol.get("source_identity_evidence_sha256")
            or identity_claim.sha256 != protocol.get("source_evidence_sha256")
            or identity_claim.reference != protocol.get("source_identity_evidence_ref")
        ):
            raise ValueError(
                "source identity/PIT/rights evidence claims are unverified or conflicting: "
                + "; ".join(reasons)
            )


def _evidence_claim_from_dict(record: dict[str, Any]) -> EvidenceClaim:
    validity = record.get("validity_interval") or [None, None]
    coverage = record.get("coverage_interval") or [None, None]
    if (
        not isinstance(validity, list)
        or len(validity) != 2
        or not isinstance(coverage, list)
        or len(coverage) != 2
    ):
        raise ValueError("evidence claim validity/coverage intervals must be pairs")
    return EvidenceClaim(
        origin=record.get("origin"),
        reference=record.get("reference"),
        sha256=record.get("sha256"),
        value=record.get("value"),
        reviewed_by=record.get("reviewed_by"),
        conflict=bool(record.get("conflict", False)),
        detail=record.get("detail"),
        issuer=record.get("issuer"),
        retrieved_at=record.get("retrieved_at"),
        evidence_type=record.get("evidence_type"),
        validity_start=validity[0],
        validity_end=validity[1],
        coverage_start=coverage[0],
        coverage_end=coverage[1],
        confidence=record.get("confidence"),
        reviewer_key_id=record.get("reviewer_key_id"),
        review_signature=record.get("review_signature"),
    )


def _verify_forward_evidence(
    claims: dict[str, EvidenceClaim], source_id: str, instrument_id: str
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    for name in REQUIRED_FORWARD_EVIDENCE:
        claim = claims.get(name)
        if claim is None:
            reasons.append(f"missing evidence claim {name}")
            continue
        if evidence_artifact_status(claim) is not EvidenceStatus.VERIFIED:
            reasons.append(
                f"evidence claim {name} is not signed by the configured trusted reviewer"
            )
        if name == "source_id" and claim.value != source_id:
            reasons.append("source_id claim does not match precommit source_id")
        if name == "instrument_id" and claim.value != instrument_id:
            reasons.append("instrument_id claim does not match precommit instrument_id")
    return not reasons, reasons


def _require_persisted_protocol(
    collection_root: Path, protocol: dict[str, Any]
) -> None:
    path = collection_root / "precommit_protocol.json"
    if not path.is_file():
        raise ValueError(
            "precommit protocol must be written to collection_root before forward capture"
        )
    stored = json.loads(path.read_text(encoding="utf-8"))
    verify_precommit_protocol(stored)
    if stored != protocol:
        raise ValueError(
            "collection root is bound to a different precommitted protocol"
        )


def _normalized_metadata(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in REQUIRED_BAR_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"missing required forward-bar metadata: {missing}")
    result = frame.loc[:, REQUIRED_BAR_COLUMNS].copy()
    for column in (
        "bar_start",
        "bar_end",
        "bar_completed_at",
        "available_at",
        "ingested_at",
    ):
        result[column] = [_strict_utc(value, column) for value in result[column]]
    return result


def audit_forward_batch(
    records: pd.DataFrame,
    protocol: dict[str, Any],
    *,
    raw_response_sha256: str,
    captured_at: Any,
) -> dict[str, Any]:
    """Validate a batch without reading price, label, or target values.

    The returned record contains safe counts and blockers only. It never includes
    row values, performance metrics, or target-derived summaries.
    """
    verify_precommit_protocol(protocol)
    response_hash = _require_sha256(raw_response_sha256, "raw_response_sha256")
    capture_time = _strict_utc(captured_at, "captured_at")
    try:
        meta = _normalized_metadata(records)
    except ValueError as exc:
        return {
            "status": "REJECTED",
            "blocking_reasons": [str(exc)],
            "rows_received": int(len(records)),
            "raw_response_sha256": response_hash,
            "protocol_sha256": protocol["protocol_sha256"],
            "performance_visibility": "PROHIBITED_UNTIL_ONE_TIME_UNSEAL",
        }
    blockers: list[str] = []
    if meta.empty:
        blockers.append("batch contains no rows")
    for column, expected in (
        ("source_id", protocol["source_id"]),
        ("instrument_id", protocol["instrument_id"]),
    ):
        if meta[column].isna().any() or meta[column].astype(str).eq("").any():
            blockers.append(f"{column} is missing")
        elif not meta[column].astype(str).eq(expected).all():
            blockers.append(
                f"{column} does not match the precommitted source/instrument"
            )
    if (
        protocol.get("source_identity_status") != "VERIFIED"
        or not protocol.get("source_identity_evidence_sha256")
        or not protocol.get("source_identity_evidence_ref")
    ):
        blockers.append("source identity is not independently verified")
    if protocol.get("untouched_governance_status") != "PRECOMMITTED_AND_SEALED":
        blockers.append("untouched holdout governance is not precommitted and sealed")
    cutoff = _strict_utc(
        protocol["development_cutoff_exclusive"], "development_cutoff_exclusive"
    )
    precommitted_at = _strict_utc(protocol["precommitted_at"], "precommitted_at")
    if not meta.empty:
        if not meta["bar_start"].gt(cutoff).all():
            blockers.append(
                "one or more bars are not strictly later than the development cutoff"
            )
        if not meta["ingested_at"].ge(precommitted_at).all():
            blockers.append(
                "one or more rows were ingested before the holdout protocol was committed"
            )
        if not meta["bar_completed_at"].gt(precommitted_at).all():
            blockers.append(
                "one or more bars completed before the holdout protocol was committed"
            )
        if not meta["ingested_at"].le(capture_time).all():
            blockers.append("ingested_at occurs after the recorded capture time")
        if not (meta["bar_start"] < meta["bar_end"]).all():
            blockers.append("bar_start must precede bar_end")
        if not (meta["bar_end"] <= meta["bar_completed_at"]).all():
            blockers.append("bar completion time precedes bar end")
        if not (meta["bar_completed_at"] <= meta["available_at"]).all():
            blockers.append("available_at precedes bar completion")
        if not (meta["available_at"] <= meta["ingested_at"]).all():
            blockers.append("ingested_at precedes available_at")
        if not records["is_complete"].eq(True).fillna(False).all():
            blockers.append(
                "one or more bars are incomplete or lack explicit completeness=true"
            )
        if (
            records["revision_id"].isna().any()
            or records["revision_id"].astype(str).eq("").any()
        ):
            blockers.append("revision_id is missing")
        if meta["bar_start"].duplicated().any():
            blockers.append(
                "duplicate bar_start values are ambiguous within a forward batch"
            )
        if not meta["bar_start"].is_monotonic_increasing:
            blockers.append("bars are not ordered by strictly increasing bar_start")
    if records["revision_id"].duplicated().any():
        blockers.append("revision_id values must be unique within a forward batch")
    status = "REJECTED" if blockers else "ACCEPTED_FOR_SEALED_COLLECTION"
    return {
        "status": status,
        "blocking_reasons": blockers,
        "rows_received": int(len(records)),
        "complete_rows": int(records["is_complete"].eq(True).fillna(False).sum())
        if "is_complete" in records
        else 0,
        "unique_bar_starts": int(meta["bar_start"].nunique())
        if "bar_start" in meta
        else 0,
        "first_bar_start_utc": meta["bar_start"].min().isoformat()
        if len(meta)
        else None,
        "last_bar_start_utc": meta["bar_start"].max().isoformat()
        if len(meta)
        else None,
        "raw_response_sha256": response_hash,
        "protocol_sha256": protocol["protocol_sha256"],
        "source_identity_status": protocol.get("source_identity_status", "UNVERIFIED"),
        "untouched_governance_status": protocol.get(
            "untouched_governance_status", "UNVERIFIED"
        ),
        "holdout_gate": "BLOCKED"
        if blockers
        else "BLOCKED_UNTIL_CUMULATIVE_SAMPLE_AND_GOVERNANCE_REVIEW",
        "performance_visibility": "PROHIBITED_UNTIL_ONE_TIME_UNSEAL",
    }


def _existing_batches(
    collection_root: Path, protocol_sha256: str
) -> tuple[list[dict[str, Any]], set[str]]:
    manifests: list[dict[str, Any]] = []
    seen_starts: set[str] = set()
    if not collection_root.exists():
        return manifests, seen_starts
    for manifest_path in sorted(collection_root.glob("batch-*/manifest.json")):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("protocol_sha256") != protocol_sha256:
            raise ValueError(
                "collection root contains batches from a different precommitted protocol"
            )
        manifest_body = {
            key: value for key, value in manifest.items() if key != "manifest_sha256"
        }
        if _sha256(_canonical_json(manifest_body)) != manifest.get("manifest_sha256"):
            raise ValueError(
                f"forward batch manifest fingerprint mismatch: {manifest_path.parent.name}"
            )
        bars_path = manifest_path.parent / "bars.csv"
        if not bars_path.is_file() or _sha256(bars_path.read_bytes()) != manifest.get(
            "bars_sha256"
        ):
            raise ValueError(
                f"forward batch data checksum mismatch: {manifest_path.parent.name}"
            )
        for start in manifest.get("bar_start_values_utc", []):
            if start in seen_starts:
                raise ValueError(
                    "existing forward collection contains duplicate bar_start values"
                )
            seen_starts.add(start)
        manifests.append(manifest)
    return manifests, seen_starts


def append_forward_batch(
    collection_root: Path,
    records: pd.DataFrame,
    protocol: dict[str, Any],
    *,
    raw_response_sha256: str,
    captured_at: Any,
) -> dict[str, Any]:
    """Persist one validated batch in an immutable directory; never overwrite data.

    A single writer is required. Each accepted batch directory is created by an
    atomic staging-directory rename and contains the raw CSV plus a safe manifest.
    """
    verify_precommit_protocol(protocol)
    audit = audit_forward_batch(
        records,
        protocol,
        raw_response_sha256=raw_response_sha256,
        captured_at=captured_at,
    )
    if audit["status"] != "ACCEPTED_FOR_SEALED_COLLECTION":
        raise ValueError(
            "forward batch rejected: " + "; ".join(audit["blocking_reasons"])
        )
    root = Path(collection_root)
    root.mkdir(parents=True, exist_ok=True)
    _require_persisted_protocol(root, protocol)
    if (root / "unseal-claim.json").exists():
        raise FileExistsError(
            "forward collection is closed after one-time unseal was claimed"
        )
    manifests, seen_starts = _existing_batches(root, protocol["protocol_sha256"])
    meta = _normalized_metadata(records)
    current_starts = {stamp.isoformat() for stamp in meta["bar_start"]}
    if len(current_starts) != len(meta) or current_starts & seen_starts:
        raise ValueError("forward batch overlaps a previously appended bar_start")
    if seen_starts and min(current_starts) <= max(seen_starts):
        raise ValueError(
            "forward batch must append bars strictly later than all existing batches"
        )
    csv_bytes = records.to_csv(index=False, lineterminator="\n").encode("utf-8")
    csv_hash = _sha256(csv_bytes)
    batch_id = _sha256(
        (protocol["protocol_sha256"] + raw_response_sha256 + csv_hash).encode()
    )[:24]
    final_dir = root / f"batch-{batch_id}"
    if final_dir.exists():
        raise FileExistsError(f"forward batch already exists: {final_dir}")
    stage_dir = Path(tempfile.mkdtemp(prefix=".pending-", dir=root))
    try:
        (stage_dir / "bars.csv").write_bytes(csv_bytes)
        manifest = {
            "schema_version": 1,
            "batch_id": batch_id,
            "protocol_sha256": protocol["protocol_sha256"],
            "raw_response_sha256": raw_response_sha256,
            "bars_sha256": csv_hash,
            "rows": int(len(records)),
            "bar_start_values_utc": sorted(current_starts),
            "captured_at": _strict_utc(captured_at, "captured_at").isoformat(),
            "safe_audit": audit,
            "status": "SEALED_UNSCORED",
        }
        manifest["manifest_sha256"] = _sha256(_canonical_json(manifest))
        (stage_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.rename(stage_dir, final_dir)
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise
    return {
        "batch_directory": final_dir.name,
        "manifest": manifest,
        "performance_visibility": "PROHIBITED_UNTIL_ONE_TIME_UNSEAL",
    }


def forward_collection_status(
    collection_root: Path, protocol: dict[str, Any]
) -> dict[str, Any]:
    """Return sealed coverage and quality counts only; never inspect performance."""
    verify_precommit_protocol(protocol)
    root = Path(collection_root)
    _require_persisted_protocol(root, protocol)
    manifests, _ = _existing_batches(root, protocol["protocol_sha256"])
    unseal_claimed = (root / "unseal-claim.json").is_file()
    total_rows = sum(int(item.get("rows", 0)) for item in manifests)
    eligible_targets = {
        str(h): max(0, total_rows - int(h))
        for h in protocol["horizons_native_observations"]
    }
    minimum = int(protocol["minimum_labeled_targets_per_horizon"])
    blockers = []
    if (
        protocol.get("source_identity_status") != "VERIFIED"
        or not protocol.get("source_identity_evidence_sha256")
        or not protocol.get("source_identity_evidence_ref")
    ):
        blockers.append("source identity is not independently verified")
    if protocol.get("untouched_governance_status") != "PRECOMMITTED_AND_SEALED":
        blockers.append("untouched holdout governance is not precommitted and sealed")
    if any(count < minimum for count in eligible_targets.values()):
        blockers.append(
            "sealed collection has not reached the minimum target-origin floor for every horizon"
        )
    if unseal_claimed:
        blockers.append(
            "one-time evaluation has already been claimed; retries and further collection are prohibited"
        )
    return {
        "status": (
            "UNSEAL_CLAIMED_CONSUMED"
            if unseal_claimed
            else "BLOCKED"
            if blockers
            else "READY_FOR_ONE_TIME_GOVERNANCE_REVIEW"
        ),
        "blockers": blockers,
        "sealed_batch_count": len(manifests),
        "sealed_bar_count": total_rows,
        "candidate_target_origins_by_horizon": eligible_targets,
        "minimum_targets_per_horizon": minimum,
        "batches": [
            {
                "batch_id": item["batch_id"],
                "rows": item["rows"],
                "bars_sha256": item["bars_sha256"],
                "raw_response_sha256": item["raw_response_sha256"],
                "status": item["status"],
            }
            for item in manifests
        ],
        "performance_visibility": "PROHIBITED_UNTIL_ONE_TIME_UNSEAL",
        "interpretation": "Counts are row-position coverage only; they do not prove sample power, bar-schedule completeness, untouched governance, or predictive performance.",
    }


def claim_one_time_unseal(
    collection_root: Path,
    protocol: dict[str, Any],
    *,
    confirmation_protocol_sha256: str,
    claimed_at: Any,
) -> dict[str, Any]:
    """Consume the sole evaluation attempt before any holdout metric is computed.

    The exclusive marker survives a crash; a failed or interrupted evaluation
    cannot be retried as though the holdout were untouched.
    """
    verify_precommit_protocol(protocol)
    root = Path(collection_root)
    _require_persisted_protocol(root, protocol)
    if (root / "unseal-claim.json").exists():
        raise FileExistsError(
            "one-time holdout evaluation was already claimed or consumed"
        )
    if confirmation_protocol_sha256 != protocol["protocol_sha256"]:
        raise ValueError(
            "explicit unseal confirmation must match the precommitted protocol hash"
        )
    status = forward_collection_status(root, protocol)
    if status["status"] != "READY_FOR_ONE_TIME_GOVERNANCE_REVIEW":
        raise ValueError("holdout cannot be unsealed: " + "; ".join(status["blockers"]))
    marker = {
        "schema_version": 1,
        "state": "UNSEAL_CLAIMED_CONSUMED",
        "claimed_at": _strict_utc(claimed_at, "claimed_at").isoformat(),
        "protocol_sha256": protocol["protocol_sha256"],
        "sealed_batch_count": status["sealed_batch_count"],
        "sealed_bar_count": status["sealed_bar_count"],
        "performance_visibility": "ONE_TIME_EVALUATION_MAY_PROCEED",
        "retry_policy": "Any claim consumes the sole attempt, including crashes and scoring failures.",
    }
    marker["marker_sha256"] = _sha256(_canonical_json(marker))
    path = root / "unseal-claim.json"
    try:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(
                json.dumps(marker, indent=2, sort_keys=True, allow_nan=False) + "\n"
            )
    except FileExistsError as exc:
        raise FileExistsError(
            "one-time holdout evaluation was already claimed or consumed"
        ) from exc
    return marker


def record_one_time_evaluation_outcome(
    collection_root: Path,
    protocol: dict[str, Any],
    *,
    outcome: str,
    result_manifest_sha256: str | None = None,
    failure_code: str | None = None,
) -> dict[str, Any]:
    """Record a one-time outcome without exposing performance values here."""
    verify_precommit_protocol(protocol)
    claim_path = Path(collection_root) / "unseal-claim.json"
    if not claim_path.is_file():
        raise ValueError("one-time evaluation outcome requires a consumed unseal claim")
    claim = json.loads(claim_path.read_text(encoding="utf-8"))
    claim_body = {key: value for key, value in claim.items() if key != "marker_sha256"}
    if _sha256(_canonical_json(claim_body)) != claim.get("marker_sha256"):
        raise ValueError("unseal claim fingerprint mismatch")
    if claim.get("protocol_sha256") != protocol["protocol_sha256"]:
        raise ValueError("unseal claim belongs to a different precommitted protocol")
    if outcome not in {"SCORED_ONCE", "FAILED_CONSUMED"}:
        raise ValueError("outcome must be SCORED_ONCE or FAILED_CONSUMED")
    if outcome == "SCORED_ONCE":
        _require_sha256(result_manifest_sha256 or "", "result_manifest_sha256")
    if outcome == "FAILED_CONSUMED" and not failure_code:
        raise ValueError("failure_code is required when the one-time evaluation fails")
    result = {
        "schema_version": 1,
        "outcome": outcome,
        "protocol_sha256": protocol["protocol_sha256"],
        "result_manifest_sha256": result_manifest_sha256
        if outcome == "SCORED_ONCE"
        else None,
        "failure_code": failure_code if outcome == "FAILED_CONSUMED" else None,
        "performance_visibility": "NOT_INCLUDED_IN_FORWARD_COLLECTION_LEDGER",
    }
    result["outcome_sha256"] = _sha256(_canonical_json(result))
    path = Path(collection_root) / "unseal-outcome.json"
    try:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(
                json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
            )
    except FileExistsError as exc:
        raise FileExistsError(
            "one-time evaluation outcome has already been recorded"
        ) from exc
    return result
