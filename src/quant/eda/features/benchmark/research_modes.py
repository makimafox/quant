"""Phase 74 research-mode and claim-boundary contracts.

This module validates evidence supplied by the caller; it never accesses
observations or executes transformations/models. Authorization is explicit and
operation-scoped. PIT is a separate evidentiary axis: missing PIT does not
block eligible descriptions or retrospective exploration, but it blocks any
historical prediction-time claim.

Contract fields correspond to ResearchMode(mode, dataset_id,
intended_operation, authorization_evidence, pit_evidence,
evaluation_protocol, output_claim_level). Authorization/PIT evidence values
are classifications, not attestations created by selecting a mode.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


RESEARCH_MODES = {
    "DESCRIPTIVE",
    "RETROSPECTIVE_EXPLORATORY",
    "HISTORICAL_PIT_VALID",
    "PROSPECTIVE_VALIDATION",
}
AUTHORIZATION_STATES = {
    "AUTHORIZED",
    "UNVERIFIED",
    "RESTRICTED",
    "PROHIBITED",
    "NOT_APPLICABLE",
}
PIT_STATES = {"VERIFIED", "PARTIAL", "UNKNOWN", "CONTRADICTED"}
CLAIM_LEVELS = {
    "DESCRIPTIVE_ONLY",
    "EXPLORATORY_ASSOCIATION",
    "EXPLORATORY_MODEL_RESULT",
    "HISTORICAL_PIT_VALID_RESULT",
    "PROSPECTIVE_VALIDATED_RESULT",
}

_MODE_CLAIMS = {
    "DESCRIPTIVE": {"DESCRIPTIVE_ONLY"},
    "RETROSPECTIVE_EXPLORATORY": {
        "DESCRIPTIVE_ONLY",
        "EXPLORATORY_ASSOCIATION",
        "EXPLORATORY_MODEL_RESULT",
    },
    "HISTORICAL_PIT_VALID": {
        "DESCRIPTIVE_ONLY",
        "EXPLORATORY_ASSOCIATION",
        "EXPLORATORY_MODEL_RESULT",
        "HISTORICAL_PIT_VALID_RESULT",
    },
    "PROSPECTIVE_VALIDATION": {
        "DESCRIPTIVE_ONLY",
        "EXPLORATORY_ASSOCIATION",
        "EXPLORATORY_MODEL_RESULT",
        "HISTORICAL_PIT_VALID_RESULT",
        "PROSPECTIVE_VALIDATED_RESULT",
    },
}


@dataclass(frozen=True)
class ResearchMode:
    mode: str
    dataset_id: str
    intended_operation: str
    authorization_evidence: Mapping[str, str] = field(default_factory=dict)
    pit_evidence: str = "UNKNOWN"
    evaluation_protocol: Mapping[str, Any] = field(default_factory=dict)
    output_claim_level: str = "DESCRIPTIVE_ONLY"


def _deny(reasons: list[str], status: str = "INELIGIBLE") -> dict[str, Any]:
    return {"status": status, "eligible": False, "reasons": reasons}


def _prospective_row_temporal_order_valid(
    observation_time: datetime,
    publication_time: datetime,
    availability_time: datetime,
    ingestion_time: datetime,
    prediction_cutoff: datetime,
    label_available_time: datetime,
) -> bool:
    return (
        observation_time <= prediction_cutoff
        and publication_time <= availability_time <= prediction_cutoff
        and ingestion_time <= prediction_cutoff
        and label_available_time > prediction_cutoff
    )


def _prospective_evidence_errors(
    dataset_id: str, protocol: Mapping[str, Any]
) -> list[str]:
    """Verify a sealed prospective evidence bundle; caller booleans are insufficient."""
    root = Path(__file__).resolve().parents[5]
    manifest_ref = protocol.get("prospective_evidence_path")
    expected_hash = protocol.get("prospective_evidence_sha256")
    if not isinstance(manifest_ref, str) or not isinstance(expected_hash, str):
        return [
            "A hash-verified prospective evidence manifest is required; protocol flags alone do not establish eligibility."
        ]

    def load_hashed(
        path_value: Any, digest_value: Any, label: str
    ) -> tuple[dict[str, Any] | None, str | None]:
        if (
            not isinstance(path_value, str)
            or not isinstance(digest_value, str)
            or len(digest_value) != 64
        ):
            return None, f"{label} path and SHA-256 are required."
        path = Path(path_value)
        path = path if path.is_absolute() else root / path
        try:
            resolved = path.resolve(strict=True)
            if not resolved.is_relative_to(root):
                return None, f"{label} must be inside the repository evidence root."
            payload = resolved.read_bytes()
        except OSError:
            return None, f"{label} artifact is missing."
        if hashlib.sha256(payload).hexdigest() != digest_value:
            return None, f"{label} SHA-256 does not match its artifact."
        try:
            value = json.loads(payload)
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None, f"{label} must be JSON evidence."
        return (
            (value, None)
            if isinstance(value, dict)
            else (None, f"{label} must contain a JSON object.")
        )

    manifest, error = load_hashed(
        manifest_ref, expected_hash, "prospective evidence manifest"
    )
    if error:
        return [error]
    assert manifest is not None
    errors: list[str] = []
    request_scope = protocol.get("request_scope")
    if not isinstance(request_scope, Mapping):
        return [
            "A prospective claim requires a request-bound source, instrument, feature set, and evaluation design."
        ]
    expected_source = request_scope.get("source_id")
    expected_instrument = request_scope.get("instrument_id")
    expected_snapshot = request_scope.get("source_snapshot_id")
    expected_features = request_scope.get("feature_ids")
    expected_feature_hash = request_scope.get("feature_set_sha256")
    expected_evaluation_hash = request_scope.get("evaluation_design_sha256")
    if (
        not isinstance(expected_source, str)
        or not expected_source
        or not isinstance(expected_instrument, str)
        or not expected_instrument
        or not isinstance(expected_snapshot, str)
        or not expected_snapshot
        or not isinstance(expected_features, list)
        or not expected_features
        or not isinstance(expected_feature_hash, str)
        or len(expected_feature_hash) != 64
        or not isinstance(expected_evaluation_hash, str)
        or len(expected_evaluation_hash) != 64
    ):
        errors.append(
            "Prospective request scope must identify source, instrument, frozen features, and evaluation design."
        )
    if manifest.get("dataset_id") != dataset_id:
        errors.append(
            "Prospective evidence manifest dataset_id does not match the request."
        )
    if manifest.get("status") != "VERIFIED":
        errors.append("Prospective evidence manifest status must be VERIFIED.")
    if protocol.get("protocol_id") != manifest.get("protocol_id"):
        errors.append(
            "Prospective evidence manifest protocol_id does not match the frozen protocol."
        )
    if protocol.get("protocol_sha256") != manifest.get("protocol_sha256"):
        errors.append(
            "Prospective evidence manifest protocol SHA-256 does not match the frozen protocol."
        )
    prereg, error = load_hashed(
        manifest.get("preregistration_path"),
        manifest.get("preregistration_sha256"),
        "preregistration",
    )
    if error:
        errors.append(error)
    elif (
        prereg.get("status") != "FROZEN"
        or prereg.get("dataset_id") != dataset_id
        or prereg.get("source_id") != expected_source
        or prereg.get("instrument_id") != expected_instrument
        or prereg.get("source_snapshot_id") != expected_snapshot
        or prereg.get("feature_set_sha256") != expected_feature_hash
        or prereg.get("evaluation_design_sha256") != expected_evaluation_hash
        or not isinstance(prereg.get("hypothesis_id"), str)
        or not prereg.get("hypothesis_id")
        or not isinstance(prereg.get("hypothesis_sha256"), str)
        or len(prereg.get("hypothesis_sha256", "")) != 64
        or not isinstance(prereg.get("owner_id"), str)
        or not prereg.get("owner_id")
        or prereg.get("preregistered_at_utc") != manifest.get("preregistered_at_utc")
    ):
        errors.append(
            "Preregistration must bind the exact request scope, frozen hypothesis, and preregistration timestamp."
        )
    prereg = prereg or {}
    hypothesis, error = load_hashed(
        prereg.get("hypothesis_path"),
        prereg.get("hypothesis_sha256"),
        "preregistered hypothesis",
    )
    if error:
        errors.append(error)
    elif (
        hypothesis.get("hypothesis_id") != prereg.get("hypothesis_id")
        or hypothesis.get("dataset_id") != dataset_id
        or hypothesis.get("source_id") != expected_source
        or hypothesis.get("instrument_id") != expected_instrument
        or hypothesis.get("source_snapshot_id") != expected_snapshot
        or hypothesis.get("feature_set_sha256") != expected_feature_hash
        or hypothesis.get("evaluation_design_sha256") != expected_evaluation_hash
    ):
        errors.append(
            "Frozen hypothesis content must match the preregistration and exact request scope."
        )
    feature_freeze, error = load_hashed(
        manifest.get("feature_freeze_path"),
        manifest.get("feature_freeze_sha256"),
        "feature freeze",
    )
    if error:
        errors.append(error)
    elif (
        feature_freeze.get("status") != "FROZEN"
        or feature_freeze.get("dataset_id") != dataset_id
        or feature_freeze.get("source_id") != expected_source
        or feature_freeze.get("instrument_id") != expected_instrument
        or feature_freeze.get("source_snapshot_id") != expected_snapshot
        or feature_freeze.get("feature_ids") != expected_features
        or feature_freeze.get("feature_set_sha256") != expected_feature_hash
    ):
        errors.append(
            "Feature definitions must be frozen and match the requested dataset, source, instrument, and feature set."
        )
    evaluation, error = load_hashed(
        manifest.get("evaluation_freeze_path"),
        manifest.get("evaluation_freeze_sha256"),
        "evaluation freeze",
    )
    if error:
        errors.append(error)
    elif (
        evaluation.get("status") != "FROZEN"
        or evaluation.get("protocol_sha256") != protocol.get("protocol_sha256")
        or evaluation.get("dataset_id") != dataset_id
        or evaluation.get("source_id") != expected_source
        or evaluation.get("instrument_id") != expected_instrument
        or evaluation.get("source_snapshot_id") != expected_snapshot
        or evaluation.get("feature_set_sha256") != expected_feature_hash
        or evaluation.get("evaluation_design_sha256") != expected_evaluation_hash
    ):
        errors.append(
            "Evaluation design must be frozen to the requested protocol and exact request scope."
        )
    availability, error = load_hashed(
        manifest.get("availability_evidence_path"),
        manifest.get("availability_evidence_sha256"),
        "availability evidence",
    )
    if error:
        errors.append(error)
    elif (
        availability.get("status") != "VERIFIED"
        or availability.get("dataset_id") != dataset_id
        or availability.get("source_id") != expected_source
        or availability.get("instrument_id") != expected_instrument
        or availability.get("source_snapshot_id") != expected_snapshot
        or availability.get("revision_history_status") != "VERIFIED"
    ):
        errors.append(
            "Source availability and revision history must be verified for the requested dataset, source, and instrument."
        )
    observations, error = load_hashed(
        manifest.get("observation_manifest_path"),
        manifest.get("observation_manifest_sha256"),
        "prospective observation manifest",
    )
    if error:
        errors.append(error)
        observations = None
    audit, error = load_hashed(
        manifest.get("independent_audit_path"),
        manifest.get("independent_audit_sha256"),
        "independent audit",
    )
    if error:
        errors.append(error)
    elif (
        audit.get("status") != "PASS"
        or audit.get("dataset_id") != dataset_id
        or audit.get("source_id") != expected_source
        or audit.get("instrument_id") != expected_instrument
        or audit.get("source_snapshot_id") != expected_snapshot
        or audit.get("feature_set_sha256") != expected_feature_hash
        or audit.get("evaluation_design_sha256") != expected_evaluation_hash
        or not isinstance(audit.get("auditor_id"), str)
        or not audit.get("auditor_id")
        or audit.get("auditor_role") != "INDEPENDENT_REVIEWER"
        or not prereg.get("owner_id")
        or audit.get("auditor_id") == prereg.get("owner_id")
        or audit.get("evidence_sha256")
        != {
            "preregistration": manifest.get("preregistration_sha256"),
            "hypothesis": prereg.get("hypothesis_sha256"),
            "feature_freeze": manifest.get("feature_freeze_sha256"),
            "evaluation_freeze": manifest.get("evaluation_freeze_sha256"),
            "availability_evidence": manifest.get("availability_evidence_sha256"),
            "observation_manifest": manifest.get("observation_manifest_sha256"),
        }
    ):
        errors.append(
            "Prospective evidence requires an independent audit of the exact request scope and evidence artifact hashes."
        )
    if observations is not None:
        rows = observations.get("observations")
        if not isinstance(rows, list) or not rows:
            errors.append(
                "Prospective observation manifest must contain eligible future observations."
            )
        else:
            eligible = 0
            mature = 0
            for row in rows:
                if not isinstance(row, dict):
                    errors.append(
                        "Prospective observation entries must be JSON objects."
                    )
                    continue
                required_row_fields = (
                    "source_id",
                    "instrument_id",
                    "source_snapshot_id",
                    "publication_time",
                    "warehouse_ingested_at",
                    "revision_id",
                    "revision_history_verified",
                )
                if (
                    any(not row.get(key) for key in required_row_fields)
                    or row.get("source_id") != expected_source
                    or row.get("instrument_id") != expected_instrument
                    or row.get("source_snapshot_id") != expected_snapshot
                    or row.get("revision_history_verified") is not True
                ):
                    errors.append(
                        "Every prospective row must bind source/instrument/snapshot and publication, ingestion, and revision evidence."
                    )
                    continue
                try:
                    observed_at = datetime.fromisoformat(
                        str(row["observation_time"]).replace("Z", "+00:00")
                    )
                    available_at = datetime.fromisoformat(
                        str(row["source_available_at"]).replace("Z", "+00:00")
                    )
                    cutoff = datetime.fromisoformat(
                        str(row["prediction_cutoff"]).replace("Z", "+00:00")
                    )
                    label_available = datetime.fromisoformat(
                        str(row["label_available_at"]).replace("Z", "+00:00")
                    )
                    publication_at = datetime.fromisoformat(
                        str(row["publication_time"]).replace("Z", "+00:00")
                    )
                    ingested_at = datetime.fromisoformat(
                        str(row["warehouse_ingested_at"]).replace("Z", "+00:00")
                    )
                except (KeyError, ValueError):
                    errors.append(
                        "Every prospective observation needs verified publication, ingestion, availability, cutoff, and label-maturity timestamps."
                    )
                    continue
                if any(
                    value.tzinfo is None or value.utcoffset() is None
                    for value in (
                        observed_at,
                        available_at,
                        cutoff,
                        label_available,
                        publication_at,
                        ingested_at,
                    )
                ):
                    errors.append(
                        "Prospective observation timestamps must include timezone offsets."
                    )
                    continue
                prereg_at = manifest.get("preregistered_at_utc")
                try:
                    prereg_time = datetime.fromisoformat(
                        str(prereg_at).replace("Z", "+00:00")
                    )
                except ValueError:
                    errors.append(
                        "Prospective evidence needs a timestamped preregistration."
                    )
                    continue
                if prereg_time.tzinfo is None or prereg_time.utcoffset() is None:
                    errors.append(
                        "Prospective preregistration timestamp must include a timezone offset."
                    )
                    continue
                if (
                    observed_at <= prereg_time
                    or not _prospective_row_temporal_order_valid(
                        observed_at,
                        publication_at,
                        available_at,
                        ingested_at,
                        cutoff,
                        label_available,
                    )
                ):
                    errors.append(
                        "Prospective observations must postdate preregistration; be observed, published, available, and ingested by cutoff; and mature strictly after cutoff."
                    )
                    continue
                eligible += 1
                if label_available <= datetime.now(timezone.utc):
                    mature += 1
            if eligible == 0:
                errors.append("No eligible future observations are recorded.")
            if mature == 0:
                errors.append("No prospective outcomes have matured.")
            if manifest.get("eligible_future_observation_count") != eligible:
                errors.append(
                    "Prospective eligible observation count does not match the hashed observation manifest."
                )
            if manifest.get("matured_outcome_count") != mature:
                errors.append(
                    "Prospective matured outcome count does not match the hashed observation manifest."
                )
            if manifest.get("sealed_interval_verified") is not True:
                errors.append(
                    "Prospective evaluation interval must be independently verified sealed."
                )
    return errors


def evaluate_research_mode(contract: ResearchMode) -> dict[str, Any]:
    """Return a fail-closed eligibility decision for the requested claim.

    Authorization evidence is a mapping of operation name to one of the
    governance states. Relevant operation keys include ``descriptive_research``,
    ``feature_engineering``, ``target_generation``, ``model_training``,
    ``model_evaluation``, and ``publication_or_export``. Missing keys are
    UNVERIFIED. The caller remains responsible for tying these classifications
    to source artifacts/hashes using the established evidence-record contract.
    """
    if not contract.dataset_id or not contract.dataset_id.strip():
        raise ValueError("dataset_id is required")
    if contract.mode not in RESEARCH_MODES:
        raise ValueError(f"unsupported research mode: {contract.mode}")
    if contract.output_claim_level not in CLAIM_LEVELS:
        raise ValueError(
            f"unsupported output claim level: {contract.output_claim_level}"
        )
    if contract.output_claim_level not in _MODE_CLAIMS[contract.mode]:
        return _deny(
            [f"{contract.mode} cannot support claim {contract.output_claim_level}."]
        )
    if contract.pit_evidence not in PIT_STATES:
        raise ValueError(f"unsupported PIT evidence state: {contract.pit_evidence}")
    if not isinstance(contract.authorization_evidence, Mapping):
        raise ValueError("authorization_evidence must be a mapping")
    for key, state in contract.authorization_evidence.items():
        if state not in AUTHORIZATION_STATES:
            raise ValueError(f"unsupported authorization state for {key}: {state}")

    op = contract.intended_operation
    if not isinstance(op, str) or not op.strip():
        raise ValueError("intended_operation is required")
    if contract.mode == "DESCRIPTIVE" and op not in {
        "descriptive_research",
        "descriptive_statistics",
        "feature_engineering",
        "distribution_analysis",
        "diagnostics",
        "reproducibility_analysis",
    }:
        return _deny([f"DESCRIPTIVE mode cannot perform operation {op!r}."])
    required_auth = [op]
    if contract.mode == "DESCRIPTIVE":
        required_auth.append("descriptive_research")
    elif contract.mode == "RETROSPECTIVE_EXPLORATORY":
        if op in {
            "model_training",
            "model_evaluation",
            "model_execution",
            "exploratory_ml",
            "historical_backtest",
        }:
            required_auth += ["target_generation", "model_training", "model_evaluation"]
        elif op == "target_generation":
            required_auth.append("target_generation")
    elif contract.mode in {"HISTORICAL_PIT_VALID", "PROSPECTIVE_VALIDATION"}:
        if op in {
            "model_training",
            "model_evaluation",
            "model_execution",
            "exploratory_ml",
            "historical_backtest",
        }:
            required_auth += ["target_generation", "model_training", "model_evaluation"]
        else:
            required_auth.append("target_generation")
    if contract.output_claim_level in {
        "EXPLORATORY_MODEL_RESULT",
        "HISTORICAL_PIT_VALID_RESULT",
        "PROSPECTIVE_VALIDATED_RESULT",
    }:
        required_auth += ["target_generation", "model_training", "model_evaluation"]
    required_auth = list(dict.fromkeys(required_auth))
    missing_or_denied = []
    for operation in required_auth:
        state = contract.authorization_evidence.get(operation, "UNVERIFIED")
        if state != "AUTHORIZED":
            missing_or_denied.append(f"{operation} authorization is {state}.")
    if missing_or_denied:
        return _deny(missing_or_denied, "BLOCKED_RIGHTS")

    requires_pit = contract.mode in {
        "HISTORICAL_PIT_VALID",
        "PROSPECTIVE_VALIDATION",
    } or contract.output_claim_level in {
        "HISTORICAL_PIT_VALID_RESULT",
        "PROSPECTIVE_VALIDATED_RESULT",
    }
    if requires_pit and contract.pit_evidence != "VERIFIED":
        return _deny(
            [
                f"Historical source-availability evidence is {contract.pit_evidence}; VERIFIED is required."
            ]
        )

    protocol = contract.evaluation_protocol
    if contract.mode == "RETROSPECTIVE_EXPLORATORY":
        assumptions = protocol.get("availability_assumptions")
        if not isinstance(assumptions, Mapping) or not assumptions:
            return _deny(
                [
                    "Retrospective exploratory execution requires explicit availability_assumptions."
                ]
            )
        if any(
            not isinstance(key, str)
            or not key.strip()
            or not isinstance(value, str)
            or not value.strip()
            for key, value in assumptions.items()
        ):
            return _deny(
                [
                    "Each availability assumption must have a nonempty name and explanation."
                ]
            )
        exposure = protocol.get("evaluation_interval_integrity")
        if exposure not in {"VERIFIED_UNEXPOSED", "EXPOSED", "UNKNOWN"}:
            return _deny(
                [
                    "Retrospective exploratory execution requires an explicit evaluation exposure classification."
                ]
            )
        if contract.output_claim_level not in {
            "DESCRIPTIVE_ONLY",
            "EXPLORATORY_ASSOCIATION",
            "EXPLORATORY_MODEL_RESULT",
        }:
            return _deny(
                [
                    "Retrospective exploratory mode cannot make a historical or prospective validity claim."
                ]
            )
    if contract.mode in {"HISTORICAL_PIT_VALID", "PROSPECTIVE_VALIDATION"}:
        if protocol.get("target_valid") is not True:
            return _deny(["A valid target construction protocol is required."])
        if protocol.get("evaluation_interval_integrity") != "VERIFIED_UNEXPOSED":
            return _deny(
                [
                    "Evaluation interval must be verified unexposed; exposed or unknown intervals cannot be sealed holdouts."
                ]
            )
    if contract.mode == "PROSPECTIVE_VALIDATION":
        required = (
            "preregistered_hypothesis",
            "features_frozen",
            "evaluation_frozen",
            "independent_audit",
            "source_availability_capture_verified",
        )
        missing = [key for key in required if protocol.get(key) is not True]
        if missing:
            return _deny(
                [
                    f"Prospective protocol requirement missing or false: {key}."
                    for key in missing
                ]
            )
        if protocol.get("eligible_future_observations") is not True:
            return _deny(
                [
                    "No eligible future observations have completed the prospective protocol."
                ]
            )
        evidence_errors = _prospective_evidence_errors(contract.dataset_id, protocol)
        if evidence_errors:
            return _deny(evidence_errors, "PROTOCOL_ONLY")

    return {
        "status": "ELIGIBLE",
        "eligible": True,
        "mode": contract.mode,
        "dataset_id": contract.dataset_id,
        "intended_operation": op,
        "output_claim_level": contract.output_claim_level,
        "pit_evidence": contract.pit_evidence,
        "required_authorizations": required_auth,
        "limitations": _limitations(contract),
    }


def _limitations(contract: ResearchMode) -> list[str]:
    limits: list[str] = []
    if contract.pit_evidence != "VERIFIED":
        limits += [
            "Historical source availability is unknown or incomplete; observation ordering does not establish real-world availability.",
            "No realistic historical execution or leakage-free historical backtest claim is supported.",
        ]
    if contract.mode == "RETROSPECTIVE_EXPLORATORY":
        limits.append(
            "Retrospective exploratory findings are not unbiased historical backtests or prospective profitability evidence."
        )
    if contract.mode == "PROSPECTIVE_VALIDATION":
        limits.append(
            "Prospective validation eligibility is protocol-scoped and does not itself establish trading profitability."
        )
    return limits


def validate_research_mode(contract: ResearchMode) -> dict[str, Any]:
    """Raise ValueError when a requested operation/claim is ineligible."""
    result = evaluate_research_mode(contract)
    if not result["eligible"]:
        raise ValueError("research mode ineligible: " + "; ".join(result["reasons"]))
    return result
