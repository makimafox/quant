"""Evidence-backed data readiness checks for model dataset contracts.

Positive readiness is derived from checksummed audit artifacts. This module
does not accept user-supplied booleans as proof and deliberately requires an
explicitly integrated predictive eligibility status beyond a raw PIT review.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from quant.eda.forward import verify_precommit_protocol


REQUIRED_EVIDENCE = ("source_pit_audit", "feature_readiness", "holdout_protocol")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _valid_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdefABCDEF" for char in value)
    )


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def verify_readiness_evidence(
    evidence: dict[str, Any], *, root: Path | None = None
) -> dict[str, Any]:
    """Validate three audit files and return a serializable, blocked-or-ready report.

    Each item contains ``path`` and ``sha256``. A successful result is only
    granted when source identity/clocks are authenticated, feature readiness is
    explicitly approved for predictive use, and the untouched forward protocol
    is frozen and sealed. The current PIT helper's ``PENDING_INTEGRATION_REVIEW``
    is intentionally insufficient.
    """
    if not isinstance(evidence, dict):
        raise PermissionError(
            "validated training requires checksummed audit evidence files"
        )
    loaded: dict[str, dict[str, Any]] = {}
    for name in REQUIRED_EVIDENCE:
        item = evidence.get(name)
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("path"), str)
            or not isinstance(item.get("sha256"), str)
        ):
            raise PermissionError(f"validated training requires {name} path and sha256")
        path = Path(item["path"])
        if not path.is_absolute() and root is not None:
            path = root / path
        if not path.is_file() or _sha256(path) != item["sha256"]:
            raise PermissionError(f"{name} is missing or its SHA-256 does not match")
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            raise PermissionError(f"{name} is not readable JSON evidence") from exc
        loaded[name] = {"path": path, "sha256": item["sha256"], "value": value}

    source = loaded["source_pit_audit"]["value"]
    feature = loaded["feature_readiness"]["value"]
    protocol = loaded["holdout_protocol"]["value"]
    blockers: list[str] = []
    if source.get("status") != "PIT_ELIGIBLE_FOR_REVIEW":
        blockers.append("source and clock audit is not PIT_ELIGIBLE_FOR_REVIEW")
    source_view = source.get("time_audit", source)
    if (
        source_view is not source
        and source_view.get("status") != "PIT_ELIGIBLE_FOR_REVIEW"
    ):
        blockers.append("nested market-time audit is not PIT_ELIGIBLE_FOR_REVIEW")
    identities = source_view.get("source_identity", {})
    required_identity = (
        "source_id",
        "instrument_id",
        "clock_timezone",
        "raw_time_encoding",
    )
    if any(
        not isinstance(identities.get(field), dict)
        or identities[field].get("status") != "AUTHENTICATED"
        or not identities[field].get("evidence_reference")
        for field in required_identity
    ):
        blockers.append(
            "source identity fields lack authenticated status or evidence references"
        )
    clocks = source_view.get("clocks", {})
    for field in (
        "event_time",
        "bar_start",
        "bar_end",
        "bar_completed_at",
        "available_at",
    ):
        if (
            not isinstance(clocks.get(field), dict)
            or clocks[field].get("status") != "AUTHENTICATED"
            or not clocks[field].get("evidence_reference")
        ):
            blockers.append(
                f"source clock {field} is not authenticated with an evidence reference"
            )
    feature_items = feature.get("features")
    feature_items_valid = isinstance(feature_items, dict) and bool(feature_items)
    availability_audit = feature.get("availability_audit")
    availability_audit_rows = (
        availability_audit.get("features", {})
        if isinstance(availability_audit, dict)
        else {}
    )
    availability_audit_sha = feature.get("availability_audit_sha256")
    if (
        not isinstance(availability_audit, dict)
        or not _valid_sha256(availability_audit_sha)
        or _canonical_sha256(availability_audit) != availability_audit_sha
    ):
        feature_items_valid = False
        blockers.append(
            "integrated row-level availability audit is missing or its fingerprint does not match"
        )
    if feature_items_valid:
        for feature_id, item in feature_items.items():
            availability = (
                item.get("availability_evidence") if isinstance(item, dict) else None
            )
            required_item_ok = (
                isinstance(item, dict)
                and item.get("status") == "PREDICTIVE_ELIGIBLE"
                and isinstance(item.get("lineage"), list)
                and bool(item["lineage"])
                and isinstance(availability, dict)
                and availability.get("status") == "AUTHENTICATED"
                and bool(availability.get("evidence_reference"))
                and bool(availability.get("reviewed_by"))
                and _valid_sha256(availability.get("sha256"))
                and _valid_sha256(availability.get("audit_sha256"))
                and availability.get("audit_sha256") == availability_audit_sha
            )
            row_positions = (
                availability.get("non_null_row_positions")
                if isinstance(availability, dict)
                else None
            )
            row_audit = (
                availability_audit_rows.get(feature_id)
                if isinstance(availability_audit_rows, dict)
                else None
            )
            row_statuses = (
                row_audit.get("rows") if isinstance(row_audit, dict) else None
            )
            row_evidence_ok = (
                isinstance(row_positions, list)
                and bool(row_positions)
                and len(row_positions) == availability.get("non_null_rows")
                and isinstance(row_statuses, list)
                and len(row_statuses) == availability.get("audited_rows")
                and all(
                    isinstance(position, int)
                    and not isinstance(position, bool)
                    and 0 <= position < len(row_statuses)
                    and isinstance(row_statuses[position], dict)
                    and row_statuses[position].get("status")
                    == "PIT_ELIGIBLE_FOR_REVIEW"
                    for position in row_positions
                )
            )
            evidence_path_raw = (
                availability.get("path") if isinstance(availability, dict) else None
            )
            evidence_path = (
                Path(evidence_path_raw) if isinstance(evidence_path_raw, str) else None
            )
            if (
                evidence_path is not None
                and not evidence_path.is_absolute()
                and root is not None
            ):
                evidence_path = root / evidence_path
            evidence_file_ok = (
                evidence_path is not None
                and evidence_path.is_file()
                and _sha256(evidence_path) == availability.get("sha256")
            )
            if not required_item_ok or not evidence_file_ok or not row_evidence_ok:
                feature_items_valid = False
                blockers.append(
                    f"integrated feature evidence is incomplete or invalid for {feature_id}"
                )
    if feature.get("status") != "PREDICTIVE_ELIGIBLE" or not feature_items_valid:
        blockers.append("integrated feature readiness is not PREDICTIVE_ELIGIBLE")
    try:
        verify_precommit_protocol(protocol)
    except (TypeError, ValueError) as exc:
        blockers.append(f"holdout protocol fingerprint is invalid: {exc}")
    if protocol.get("protocol_status") != "PRECOMMITTED":
        blockers.append("holdout protocol is not marked PRECOMMITTED")
    if (
        protocol.get("source_identity_status") != "VERIFIED"
        or not protocol.get("source_identity_evidence_sha256")
        or not protocol.get("source_identity_evidence_ref")
    ):
        blockers.append("holdout protocol lacks verified source evidence")
    if protocol.get("untouched_governance_status") != "PRECOMMITTED_AND_SEALED":
        blockers.append("untouched holdout is not precommitted and sealed")
    return {
        "status": "VERIFIED_PIT_TRAINABLE" if not blockers else "BLOCKED",
        "source_verified": not any("source" in reason for reason in blockers),
        "pit_verified": not any(
            "PIT" in reason or "clock" in reason or "feature" in reason
            for reason in blockers
        ),
        "untouched_holdout_verified": not any(
            "holdout" in reason or "untouched" in reason for reason in blockers
        ),
        "evidence": {
            name: {"sha256": item["sha256"], "source_path": str(item["path"])}
            for name, item in loaded.items()
        },
        "blockers": blockers,
        "trading_ready": False,
    }


def inspect_dataset_readiness(dataset_dir: str | Path) -> dict[str, Any]:
    """Verify a dataset contract and report whether validated training is gated open.

    Engineering-demo exports are reported as blocked for validated training even
    when their files are intact. Positive status is recomputed from the frozen,
    checksummed evidence files instead of trusting a status field in JSON.
    """
    root = Path(dataset_dir)
    try:
        contract = json.loads((root / "contract.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("dataset contract is missing or invalid JSON") from exc
    mode = contract.get("mode")
    if mode not in {"engineering_demo", "exploratory_unverified", "validated"}:
        raise ValueError("dataset contract has an unsupported mode")

    # Local import avoids a module cycle: contract export itself uses the evidence verifier.
    from quant.eda.datasets.contract import load_dataset

    load_dataset(root, mode=mode)
    if mode == "validated":
        readiness = verify_readiness_evidence(
            contract.get("readiness_evidence", {}), root=root
        )
        status = readiness["status"]
        blockers = readiness["blockers"]
    elif mode == "exploratory_unverified":
        readiness = contract.get("readiness", {})
        status = "BLOCKED"
        blockers = [
            "exploratory unverified data cannot pass validated training readiness",
            "source identity and decision/availability clocks are unverified",
        ]
    else:
        readiness = contract.get("readiness", {})
        status = "BLOCKED"
        blockers = readiness.get("blockers") or [
            "engineering-demo data cannot be used for validated model training"
        ]
    return {
        "dataset_mode": mode,
        "dataset_status": contract.get("status"),
        "research_classification": contract.get("research_classification"),
        "validated_training_status": status,
        "validated_training_ready": status == "VERIFIED_PIT_TRAINABLE",
        "trading_ready": False,
        "blockers": blockers,
    }
