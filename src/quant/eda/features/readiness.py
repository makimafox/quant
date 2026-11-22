"""Integrate feature definitions with source and row-level availability audits."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from quant.eda.features.registry import FEATURE_REGISTRY


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _source_audit_view(source_audit: Mapping[str, Any]) -> Mapping[str, Any]:
    """Accept either the raw market-time audit or the acquisition wrapper."""
    nested = source_audit.get("time_audit")
    return nested if isinstance(nested, Mapping) else source_audit


def _source_blockers(source_audit: Mapping[str, Any]) -> list[str]:
    view = _source_audit_view(source_audit)
    blockers: list[str] = []
    if source_audit.get("status") != "PIT_ELIGIBLE_FOR_REVIEW":
        blockers.append("source audit did not pass PIT_ELIGIBLE_FOR_REVIEW")
    if view is not source_audit and view.get("status") != "PIT_ELIGIBLE_FOR_REVIEW":
        blockers.append("nested market-time audit did not pass PIT_ELIGIBLE_FOR_REVIEW")
    identity = view.get("source_identity", {})
    for name in ("source_id", "instrument_id", "clock_timezone", "raw_time_encoding"):
        item = identity.get(name) if isinstance(identity, Mapping) else None
        if (
            not isinstance(item, Mapping)
            or item.get("status") != "AUTHENTICATED"
            or not item.get("evidence_reference")
        ):
            blockers.append(
                f"source identity {name} is not authenticated with a reference"
            )
    clocks = view.get("clocks", {})
    for name in (
        "event_time",
        "bar_start",
        "bar_end",
        "bar_completed_at",
        "available_at",
    ):
        item = clocks.get(name) if isinstance(clocks, Mapping) else None
        if (
            not isinstance(item, Mapping)
            or item.get("status") != "AUTHENTICATED"
            or not item.get("evidence_reference")
        ):
            blockers.append(
                f"source clock {name} is not authenticated with a reference"
            )
    return blockers


def build_feature_readiness(
    features: pd.DataFrame,
    *,
    selected_features: Iterable[str],
    source_rows: pd.DataFrame,
    decision_times: pd.Series,
    source_audit: Mapping[str, Any],
    availability_audit: Mapping[str, Any],
    availability_evidence: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Build the P7 feature gate artifact from definitions, observed rows and audits.

    A feature is ``PREDICTIVE_ELIGIBLE`` only when it is enabled in the registry,
    its lineage columns exist, every non-null emitted value has a passing aligned
    availability row, the source audit passes, and a reviewer-linked evidence file
    matches its declared SHA-256. This is an eligibility artifact, not evidence
    of predictive skill or trading readiness.
    """
    chosen = list(selected_features)
    if not chosen or len(chosen) != len(set(chosen)):
        raise ValueError(
            "selected_features must be a non-empty sequence without duplicates"
        )
    if len(source_rows) != len(features) or not source_rows.index.equals(
        features.index
    ):
        raise ValueError("source_rows and features must have identical row indexes")
    if len(decision_times) != len(features) or not decision_times.index.equals(
        features.index
    ):
        raise ValueError("decision_times and features must have identical row indexes")
    parsed_decisions = pd.to_datetime(decision_times, utc=True, errors="coerce")
    if parsed_decisions.isna().any():
        raise ValueError(
            "decision_times must be explicit, valid timezone-aware timestamps"
        )
    source_column_set = set(source_rows.columns)
    audit_features = availability_audit.get("features", {})
    global_blockers = _source_blockers(source_audit)
    output: dict[str, Any] = {}

    for feature_id in chosen:
        blockers: list[str] = []
        definition = FEATURE_REGISTRY.get(feature_id)
        if definition is None:
            blockers.append("feature is missing from the versioned registry")
        elif not definition.eligible_for_predictive_screening:
            blockers.append(
                f"registry disables feature: {definition.eligibility_reason}"
            )
        else:
            missing_inputs = sorted(set(definition.required_inputs) - source_column_set)
            if missing_inputs:
                blockers.append(f"required lineage inputs are absent: {missing_inputs}")
        if source_audit.get("status") != "PIT_ELIGIBLE_FOR_REVIEW":
            blockers.extend(global_blockers)
        elif global_blockers:
            blockers.extend(global_blockers)

        feature_audit = (
            audit_features.get(feature_id)
            if isinstance(audit_features, Mapping)
            else None
        )
        row_audits = (
            feature_audit.get("rows") if isinstance(feature_audit, Mapping) else None
        )
        if definition is not None:
            audited_offsets = (
                feature_audit.get("dependency_row_offsets")
                if isinstance(feature_audit, Mapping)
                else None
            )
            if definition.dependency_offsets is None:
                blockers.append(
                    "registry feature has an unbounded state dependency not supported by the PIT auditor"
                )
            elif audited_offsets != list(definition.dependency_offsets):
                blockers.append(
                    "row availability audit offsets do not match the registry dependency window"
                )
        if not isinstance(row_audits, list) or len(row_audits) != len(features):
            blockers.append(
                "row availability audit is missing or not aligned with feature rows"
            )
            row_audits = []
        if feature_id not in features.columns:
            blockers.append(
                "selected feature values are absent from the exported feature matrix"
            )
            non_null_positions: list[int] = []
        else:
            non_null_positions = [
                position
                for position, value in enumerate(features[feature_id])
                if pd.notna(value)
            ]
            if not non_null_positions:
                blockers.append("selected feature has no observed values")
        for position in non_null_positions:
            row_audit = row_audits[position] if position < len(row_audits) else None
            if (
                not isinstance(row_audit, Mapping)
                or row_audit.get("status") != "PIT_ELIGIBLE_FOR_REVIEW"
            ):
                blockers.append(
                    f"feature value at row {position} lacks passing point-in-time availability"
                )
                break
            audited_decision = pd.to_datetime(
                row_audit.get("decision_time"), utc=True, errors="coerce"
            )
            if (
                pd.isna(audited_decision)
                or audited_decision != parsed_decisions.iloc[position]
            ):
                blockers.append(
                    f"availability audit decision_time is misaligned at row {position}"
                )
                break
        if feature_id in features.columns:
            numeric = pd.to_numeric(features[feature_id], errors="coerce")
            invalid_values = features[feature_id].notna() & ~np.isfinite(numeric)
            if invalid_values.any():
                blockers.append(
                    "selected feature contains non-numeric or non-finite observed values"
                )

        evidence = (
            availability_evidence.get(feature_id)
            if isinstance(availability_evidence, Mapping)
            else None
        )
        evidence_reference = None
        evidence_sha256 = None
        reviewed_by = None
        if not isinstance(evidence, Mapping):
            blockers.append("independent availability review evidence is missing")
        else:
            evidence_path_raw = evidence.get("path")
            evidence_sha256 = evidence.get("sha256")
            reviewed_by = evidence.get("reviewed_by")
            evidence_reference = evidence.get("reference")
            if (
                not isinstance(evidence_path_raw, str)
                or not isinstance(evidence_sha256, str)
                or not isinstance(evidence_reference, str)
                or not evidence_reference.strip()
            ):
                blockers.append(
                    "availability evidence requires a file path, reference, and SHA-256"
                )
            else:
                evidence_path = Path(evidence_path_raw)
                if not evidence_path.is_file():
                    blockers.append("availability evidence file is missing")
                else:
                    actual_sha256 = hashlib.sha256(
                        evidence_path.read_bytes()
                    ).hexdigest()
                    if actual_sha256 != evidence_sha256:
                        blockers.append(
                            "availability evidence SHA-256 does not match the file"
                        )
                    elif not blockers:
                        evidence_reference = evidence_reference.strip()
            if not isinstance(reviewed_by, str) or not reviewed_by.strip():
                blockers.append("availability evidence reviewer is missing")

        status = "PREDICTIVE_ELIGIBLE" if not blockers else "BLOCKED"
        output[feature_id] = {
            "status": status,
            "semantic_version": definition.semantic_version if definition else None,
            "lineage": list(definition.lineage) if definition else [],
            "availability_evidence": {
                "status": "AUTHENTICATED" if not blockers else "BLOCKED",
                "evidence_reference": evidence_reference,
                "path": str(evidence_path)
                if isinstance(evidence, Mapping)
                and isinstance(evidence.get("path"), str)
                else None,
                "sha256": evidence_sha256 if evidence_reference else None,
                "reviewed_by": reviewed_by,
                "audit_sha256": _canonical_sha256(availability_audit),
                "non_null_rows": len(non_null_positions),
                "non_null_row_positions": non_null_positions,
                "audited_rows": len(row_audits),
            },
            "blockers": list(dict.fromkeys(blockers)),
        }

    all_eligible = bool(output) and all(
        item["status"] == "PREDICTIVE_ELIGIBLE" for item in output.values()
    )
    return {
        "schema_version": "1.0.0",
        "status": "PREDICTIVE_ELIGIBLE" if all_eligible else "BLOCKED",
        "selected_features": chosen,
        "source_audit_status": source_audit.get("status"),
        "source_audit_sha256": _canonical_sha256(source_audit),
        "availability_audit_sha256": _canonical_sha256(availability_audit),
        "availability_audit": availability_audit,
        "features": output,
        "trading_ready": False,
        "limitations": [
            "eligibility establishes lineage and availability evidence only; it is not predictive performance",
            "hashes protect artifact integrity but do not independently authenticate reviewer or vendor claims",
        ],
    }
