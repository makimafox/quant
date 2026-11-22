"""Typed, versioned point-in-time clock contract.

This contract records what is known and when. It does not infer missing clocks,
authenticate a feed, or authorize model training. Missing required evidence is
BLOCKED; malformed or contradictory clock evidence is FAIL.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from enum import StrEnum
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd

from quant.eda.provenance_contract import strict_utc_series
from quant.eda.acquisition.contracts import (
    EvidenceClaim,
    EvidenceStatus,
    evidence_artifact_status,
)


PIT_CONTRACT_VERSION = "1.0.0"


class GateStatus(StrEnum):
    PASS = "PASS"
    BLOCKED = "BLOCKED"
    FAIL = "FAIL"


class ClockStatus(StrEnum):
    KNOWN = "KNOWN"
    UNKNOWN = "UNKNOWN"
    INVALID = "INVALID"


@dataclass(frozen=True)
class PITClocks:
    """Explicit source and processing clocks; ``None`` means UNKNOWN."""

    event_time: str | None = None
    bar_start_time: str | None = None
    bar_end_time: str | None = None
    completed_at: str | None = None
    published_at: str | None = None
    available_at: str | None = None
    ingested_at: str | None = None
    revised_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for item in fields(self):
            raw = getattr(self, item.name)
            if raw is None or (isinstance(raw, str) and not raw.strip()):
                result[item.name] = {"value": None, "status": ClockStatus.UNKNOWN.value}
                continue
            parsed = _parse_clock(raw, item.name)
            result[item.name] = (
                {"value": parsed.isoformat(), "status": ClockStatus.KNOWN.value}
                if parsed is not None
                else {"value": str(raw), "status": ClockStatus.INVALID.value}
            )
        return result


@dataclass(frozen=True)
class PITDependency:
    """A feature's dependency with stable identity and its full clock record."""

    source_id: str
    observation_id: str
    clocks: PITClocks
    evidence_reference: str | None = None
    is_complete: bool | None = None
    revision_id: str | None = None
    instrument_id: str | None = None


def _parse_clock(value: Any, name: str) -> pd.Timestamp | None:
    try:
        parsed = strict_utc_series(pd.Series([value]), name).iloc[0]
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if pd.notna(parsed) else None


def _aware_timestamp(value: Any, name: str) -> pd.Timestamp | None:
    return _parse_clock(value, name)


def audit_pit_feature(
    *,
    feature_id: str,
    decision_time: str,
    dependencies: Iterable[PITDependency],
    evidence_claims: Mapping[str, EvidenceClaim] | None = None,
    evidence_root: str | Path | None = None,
    required_clocks: Iterable[str] = (
        "event_time",
        "bar_start_time",
        "bar_end_time",
        "completed_at",
        "published_at",
        "available_at",
        "ingested_at",
    ),
    latency: str | pd.Timedelta = "0s",
    boundary: str = "inclusive",
) -> dict[str, Any]:
    """Audit feature lineage against an explicit UTC decision time.

    The feature is available only when every dependency's effective known time
    (max of ``available_at``, ``ingested_at``, and declared latency) is no later
    than decision time. ``boundary='exclusive'`` requires strict precedence.
    """
    if not isinstance(feature_id, str) or not feature_id.strip():
        raise ValueError("feature_id must be a non-empty string")
    dependency_list = tuple(dependencies)
    if not dependency_list:
        raise ValueError("dependencies must contain at least one PITDependency")
    allowed = {item.name for item in fields(PITClocks)}
    required = tuple(required_clocks)
    unknown_names = sorted(set(required) - allowed)
    if unknown_names:
        raise ValueError(f"required_clocks contains unsupported names: {unknown_names}")
    if boundary not in {"inclusive", "exclusive"}:
        raise ValueError("boundary must be 'inclusive' or 'exclusive'")
    decision = _aware_timestamp(decision_time, "decision_time")
    if decision is None:
        return _result(
            GateStatus.FAIL,
            feature_id,
            None,
            [],
            ["decision_time is missing, invalid, or timezone-naive"],
        )
    try:
        delay = pd.Timedelta(latency)
    except (TypeError, ValueError) as exc:
        raise ValueError("latency must be a non-negative duration") from exc
    if delay < pd.Timedelta(0):
        raise ValueError("latency must be a non-negative duration")

    reasons: list[str] = []
    dependency_results: list[dict[str, Any]] = []
    feature_known: list[pd.Timestamp] = []
    dependency_clock_rows: list[tuple[str, dict[str, pd.Timestamp | None], str]] = []
    for dependency in dependency_list:
        if not dependency.source_id.strip() or not dependency.observation_id.strip():
            reasons.append("dependency source_id and observation_id must be non-empty")
        raw_clocks = dependency.clocks
        parsed: dict[str, pd.Timestamp | None] = {}
        bad: list[str] = []
        missing: list[str] = []
        for item in fields(PITClocks):
            raw = getattr(raw_clocks, item.name)
            if raw is None or (isinstance(raw, str) and not raw.strip()):
                parsed[item.name] = None
                if item.name in required:
                    missing.append(item.name)
            else:
                parsed[item.name] = _parse_clock(raw, item.name)
                if parsed[item.name] is None:
                    bad.append(item.name)
        if missing:
            reasons.append(
                f"{dependency.observation_id}: required clocks UNKNOWN: {', '.join(missing)}"
            )
        if dependency.is_complete is None:
            reasons.append(
                f"{dependency.observation_id}: bar completion status UNKNOWN"
            )
        elif dependency.is_complete is not True:
            reasons.append(f"{dependency.observation_id}: bar is not final/completed")
        if parsed.get("revised_at") is not None and not dependency.revision_id:
            reasons.append(
                f"{dependency.observation_id}: revised_at is present but revision_id is UNKNOWN"
            )
        if bad:
            reasons.append(
                f"{dependency.observation_id}: invalid or timezone-naive clocks: {', '.join(bad)}"
            )

        # Validate only actual temporal implications; event_time may describe a
        # period separately and therefore is not ordered against bar clocks.
        order = [
            "bar_start_time",
            "bar_end_time",
            "completed_at",
            "available_at",
            "ingested_at",
        ]
        known_order = [
            (name, parsed[name]) for name in order if parsed[name] is not None
        ]
        for (left_name, left), (right_name, right) in zip(known_order, known_order[1:]):
            if left > right:
                reasons.append(
                    f"{dependency.observation_id}: contradictory clocks {left_name} > {right_name}"
                )
                break
        if (
            parsed["published_at"] is not None
            and parsed["available_at"] is not None
            and parsed["published_at"] > parsed["available_at"]
        ):
            reasons.append(
                f"{dependency.observation_id}: published_at is later than available_at"
            )
        if (
            parsed["revised_at"] is not None
            and parsed["available_at"] is not None
            and parsed["revised_at"] < parsed["available_at"]
        ):
            reasons.append(
                f"{dependency.observation_id}: revised_at precedes available_at"
            )
        for clock_name, clock_value in parsed.items():
            if clock_value is not None and clock_value > decision:
                reasons.append(
                    f"{dependency.observation_id}: {clock_name} is future-dated relative to decision_time"
                )
        known_components = [parsed[name] for name in ("available_at", "ingested_at")]
        effective = None
        if all(value is not None for value in known_components):
            effective = max(known_components) + delay
            feature_known.append(effective)
            after = (
                effective > decision
                if boundary == "inclusive"
                else effective >= decision
            )
            if after:
                reasons.append(
                    f"{dependency.observation_id}: known after decision_time under {boundary} boundary"
                )
        dependency_results.append(
            {
                "source_id": dependency.source_id,
                "observation_id": dependency.observation_id,
                "evidence_reference": dependency.evidence_reference,
                "is_complete": dependency.is_complete,
                "revision_id": dependency.revision_id,
                "instrument_id": dependency.instrument_id,
                "clocks": raw_clocks.to_dict(),
                "known_at": effective.isoformat() if effective is not None else None,
                "status": "UNKNOWN" if missing else "INVALID" if bad else "KNOWN",
            }
        )
        dependency_clock_rows.append(
            (dependency.source_id, parsed, dependency.observation_id)
        )

    # For multiple observations from one source, ensure the clocks do not move
    # backwards when ordered by source event/bar start. Cross-source clocks are
    # intentionally not compared with each other.
    by_source: dict[str, list[tuple[str, dict[str, pd.Timestamp | None], str]]] = {}
    for row in dependency_clock_rows:
        by_source.setdefault(row[0], []).append(row)
    for source_id, rows in by_source.items():
        ordered = sorted(
            rows,
            key=lambda row: row[1].get("bar_start_time")
            or row[1].get("event_time")
            or pd.Timestamp.min.tz_localize("UTC"),
        )
        for clock_name in (
            "bar_end_time",
            "completed_at",
            "published_at",
            "available_at",
            "ingested_at",
            "revised_at",
        ):
            values = [
                row[1].get(clock_name)
                for row in ordered
                if row[1].get(clock_name) is not None
            ]
            if any(right < left for left, right in zip(values, values[1:])):
                reasons.append(
                    f"{source_id}: non-monotonic {clock_name} across dependency observations"
                )

    required_evidence = (
        "source_id",
        "instrument_id",
        "clock_semantics",
        "session_calendar",
        "revision_policy",
        "rights",
    )
    verified_evidence: dict[str, str] = {}
    evidence_missing: list[str] = []
    evidence_invalid: list[str] = []
    for claim_name in required_evidence:
        claim = evidence_claims.get(claim_name) if evidence_claims is not None else None
        if not isinstance(claim, EvidenceClaim):
            evidence_missing.append(claim_name)
            continue
        # Re-derive source trust from the claim and verify its retained local
        # bytes. A caller-provided status string alone cannot grant eligibility.
        claim_status = evidence_artifact_status(claim, base_dir=evidence_root)
        if claim_status is EvidenceStatus.CONFLICTED:
            evidence_invalid.append(claim_name)
        elif claim_status is EvidenceStatus.VERIFIED:
            verified_evidence[claim_name] = claim.sha256.lower()
        else:
            evidence_missing.append(claim_name)
    if evidence_missing:
        reasons.append(
            "required evidence claims missing: " + ", ".join(evidence_missing)
        )
    if evidence_invalid:
        reasons.append(
            "required evidence claims are not authenticated: "
            + ", ".join(evidence_invalid)
        )
    for dependency in dependency_list:
        identity_claim = evidence_claims.get("source_id") if evidence_claims else None
        if (
            isinstance(identity_claim, EvidenceClaim)
            and identity_claim.value is not None
            and identity_claim.value != dependency.source_id
        ):
            reasons.append(
                f"{dependency.observation_id}: source_id conflicts with authenticated evidence"
            )
        instrument_claim = (
            evidence_claims.get("instrument_id") if evidence_claims else None
        )
        if not dependency.instrument_id:
            reasons.append(f"{dependency.observation_id}: instrument_id is UNKNOWN")
        elif (
            isinstance(instrument_claim, EvidenceClaim)
            and instrument_claim.value is not None
            and instrument_claim.value != dependency.instrument_id
        ):
            reasons.append(
                f"{dependency.observation_id}: instrument_id conflicts with authenticated evidence"
            )
        for claim_name in (
            "source_id",
            "instrument_id",
            "clock_semantics",
            "session_calendar",
            "revision_policy",
            "rights",
        ):
            claim = evidence_claims.get(claim_name) if evidence_claims else None
            if (
                not isinstance(claim, EvidenceClaim)
                or not claim.coverage_start
                or not claim.coverage_end
            ):
                continue
            coverage_start = _aware_timestamp(
                claim.coverage_start, f"{claim_name}.coverage_start"
            )
            coverage_end = _aware_timestamp(
                claim.coverage_end, f"{claim_name}.coverage_end"
            )
            clocks = dependency.clocks
            first = _aware_timestamp(
                clocks.bar_start_time or clocks.event_time, "dependency event/bar start"
            )
            end = _aware_timestamp(
                clocks.bar_end_time or clocks.event_time, "dependency event/bar end"
            )
            if (
                coverage_start is not None
                and coverage_end is not None
                and first is not None
                and end is not None
                and (first < coverage_start or end > coverage_end)
            ):
                reasons.append(
                    f"{dependency.observation_id}: {claim_name} evidence coverage does not contain dependency clocks"
                )
    # Missing clocks or unauthenticated source evidence block. Invalid and
    # contradictory clocks are failures, even if another blocker also exists.
    invalid = bool(evidence_invalid) or any(
        "invalid or timezone-naive" in reason
        or "contradictory clocks" in reason
        or "published_at is later" in reason
        or "decision_time is missing" in reason
        or "revised_at precedes" in reason
        or "non-monotonic" in reason
        or "conflicts with authenticated evidence" in reason
        or "evidence coverage does not contain" in reason
        for reason in reasons
    )
    status = (
        GateStatus.FAIL
        if invalid
        else GateStatus.BLOCKED
        if reasons
        else GateStatus.PASS
    )
    known_at = (
        max(feature_known) if len(feature_known) == len(dependency_list) else None
    )
    return _result(
        status,
        feature_id,
        known_at.isoformat() if known_at is not None else None,
        dependency_results,
        reasons,
        decision.isoformat(),
        boundary,
        str(delay),
        verified_evidence,
    )


def _result(
    status: GateStatus,
    feature_id: str,
    known_at: str | None,
    dependencies: list[dict[str, Any]],
    reasons: list[str],
    decision_time: str | None = None,
    boundary: str | None = None,
    latency: str | None = None,
    evidence_sha256: dict[str, str] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": PIT_CONTRACT_VERSION,
        "status": status.value,
        "feature_id": feature_id,
        "decision_time": decision_time,
        "decision_boundary": boundary,
        "latency": latency,
        "known_at": known_at,
        "dependencies": dependencies,
        "evidence_sha256": evidence_sha256 or {},
        "reasons": reasons,
    }
