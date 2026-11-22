"""Independent, fail-closed evidence gates for benchmark operations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping


@dataclass(frozen=True)
class EligibilityEvidence:
    """Evidence flags scoped to one dataset and proposed operation.

    ``None`` means not verified; ``False`` means evidence contradicts or fails
    the gate; ``True`` means the caller has supplied affirmative evidence.
    Authorization is keyed by operation so descriptive permission cannot be
    accidentally inherited by target construction or model execution.
    """

    dataset_id: str
    feature_engineering_verified: bool | None = None
    source_lineage_verified: bool | None = None
    historical_pit_verified: bool | None = None
    dataset_authorized: bool | None = None
    authorization_by_operation: Mapping[str, bool | None] = field(default_factory=dict)
    target_construction_eligible: bool | None = None
    evaluation_interval_integrity_verified: bool | None = None
    evaluation_interval_previously_exposed: bool | None = None
    model_execution_eligible: bool | None = None
    evaluation_completed: bool | None = None
    independent_research_audit_completed: bool | None = None
    evidence_refs: Mapping[str, str] = field(default_factory=dict)
    evidence_hashes: Mapping[str, str] = field(default_factory=dict)
    evidence_records: Mapping[str, Mapping[str, object]] = field(default_factory=dict)


def _gate(value: bool | None, *, false_reason: str) -> dict[str, str | None]:
    if value is True:
        return {"status": "PASS", "reason": None}
    if value is False:
        return {"status": "FAIL", "reason": false_reason}
    return {"status": "UNKNOWN", "reason": "Required evidence has not been verified."}


def _not_applicable() -> dict[str, str | None]:
    return {
        "status": "NOT_APPLICABLE",
        "reason": "This gate is outside the requested operation scope.",
    }


def evaluate_eligibility(evidence: EligibilityEvidence, *, operation: str) -> dict:
    """Evaluate G1–G8 for one operation, retaining the Phase 71 API.

    Supported operation scopes are ``descriptive_feature_engineering``,
    ``target_generation``, and ``model_execution``. A failed or unknown gate
    blocks downstream eligibility. This function evaluates evidence only; it
    never reads or transforms observations.
    """
    if not evidence.dataset_id:
        raise ValueError("dataset_id is required")
    if operation not in {
        "descriptive_feature_engineering",
        "target_generation",
        "model_execution",
        "research_acceptance",
    }:
        raise ValueError(f"unsupported research operation: {operation}")

    dataset_authorization = _gate(
        evidence.dataset_authorized,
        false_reason="Dataset-use authorization is explicitly denied.",
    )
    operation_authorization = _gate(
        evidence.authorization_by_operation.get(operation),
        false_reason=f"Authorization for operation {operation!r} is explicitly denied.",
    )
    g4_statuses = (dataset_authorization["status"], operation_authorization["status"])
    g4_status = (
        "FAIL"
        if "FAIL" in g4_statuses
        else "UNKNOWN"
        if "UNKNOWN" in g4_statuses
        else "PASS"
    )
    g4_reason = (
        None
        if g4_status == "PASS"
        else "; ".join(
            reason
            for reason in (
                dataset_authorization["reason"],
                operation_authorization["reason"],
            )
            if reason
        )
    )
    gates = {
        "G1_feature_engineering_verified": _gate(
            evidence.feature_engineering_verified,
            false_reason="Feature engineering has not passed its verification criteria.",
        ),
        "G2_source_lineage_verified": _gate(
            evidence.source_lineage_verified,
            false_reason="Source lineage evidence failed verification.",
        ),
        "G3_historical_pit_verified": _gate(
            evidence.historical_pit_verified,
            false_reason="Historical availability timing failed PIT verification.",
        ),
        "G4_dataset_and_operation_authorized": {
            "status": g4_status,
            "reason": g4_reason,
        },
        "G4a_dataset_authorized": dataset_authorization,
        "G4b_operation_authorized": operation_authorization,
        "G5_target_construction_eligible": _gate(
            evidence.target_construction_eligible,
            false_reason="Target construction eligibility failed verification.",
        ),
        "G6_evaluation_interval_integrity_verified": _gate(
            evidence.evaluation_interval_integrity_verified,
            false_reason="Evaluation interval integrity failed verification.",
        ),
        "G7_model_execution_eligible": _gate(
            evidence.model_execution_eligible,
            false_reason="Model execution eligibility failed verification.",
        ),
        # G8 applies only after there are completed empirical findings to audit.
        # An absent result can never be represented as an audit pass.
        "G8_independent_research_audit": (
            _not_applicable()
            if evidence.evaluation_completed is not True
            else _gate(
                evidence.independent_research_audit_completed,
                false_reason="Independent research audit failed.",
            )
        ),
    }
    if operation == "descriptive_feature_engineering":
        gates["G5_target_construction_eligible"] = _not_applicable()
        gates["G6_evaluation_interval_integrity_verified"] = _not_applicable()
        gates["G7_model_execution_eligible"] = _not_applicable()
    elif operation == "target_generation":
        gates["G7_model_execution_eligible"] = _not_applicable()
    # A previously exposed interval is a hard failure for a claim of unexposed
    # holdout integrity; this is kept visible as G6 evidence.
    if (
        operation != "descriptive_feature_engineering"
        and evidence.evaluation_interval_previously_exposed is True
    ):
        gates["G6_evaluation_interval_integrity_verified"] = {
            "status": "FAIL",
            "reason": "The evaluation interval was previously exposed and cannot be represented as an unexposed holdout.",
        }
    elif (
        operation != "descriptive_feature_engineering"
        and evidence.evaluation_interval_previously_exposed is not False
    ):
        gates["G6_evaluation_interval_integrity_verified"] = {
            "status": "UNKNOWN",
            "reason": "Evaluation interval exposure must be verified as unexposed.",
        }

    required = [
        "G1_feature_engineering_verified",
        "G2_source_lineage_verified",
        "G4_dataset_and_operation_authorized",
    ]
    if operation != "descriptive_feature_engineering":
        required += [
            "G3_historical_pit_verified",
            "G5_target_construction_eligible",
            "G6_evaluation_interval_integrity_verified",
        ]
    if operation in {"model_execution", "research_acceptance"}:
        required += ["G7_model_execution_eligible"]
    if operation == "research_acceptance":
        required += ["G8_independent_research_audit"]
    statuses = [gates[name]["status"] for name in required]
    eligible = all(status == "PASS" for status in statuses)
    return {
        "dataset_id": evidence.dataset_id,
        "operation": operation,
        "gates": gates,
        "required_gates": required,
        "status": "ELIGIBLE" if eligible else "INELIGIBLE",
        "eligibility_state": (
            "PREDICTIVE_EVALUATION_ELIGIBLE"
            if eligible and operation == "model_execution"
            else "DESCRIPTIVE_OPERATION_ELIGIBLE"
            if eligible
            else "PREDICTIVE_EVALUATION_NOT_ELIGIBLE"
            if operation != "descriptive_feature_engineering"
            else "DESCRIPTIVE_OPERATION_NOT_ELIGIBLE"
        ),
        "evidence_refs": dict(evidence.evidence_refs),
        "evidence_hashes": dict(evidence.evidence_hashes),
        "evidence_records": {
            key: dict(value) for key, value in evidence.evidence_records.items()
        },
        "interpretation": "Gate results are scoped to this dataset and operation; unknown evidence is not a pass.",
    }
