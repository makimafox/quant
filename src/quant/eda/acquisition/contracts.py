"""Provider-neutral acquisition contracts; no concrete vendor is authenticated here."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd

from quant.eda.provenance_contract import audit_market_time_contract, strict_utc_series


class EvidenceStatus(StrEnum):
    VERIFIED = "VERIFIED"
    UNVERIFIED = "UNVERIFIED"
    MISSING = "MISSING"
    CONFLICTED = "CONFLICTED"


AUTHENTICATING_ORIGINS = frozenset(
    {"VENDOR_DOCUMENTATION", "SIGNED_VENDOR_RESPONSE", "INDEPENDENT_AUDIT"}
)


def _review_payload(claim: "EvidenceClaim") -> bytes:
    names = (
        "origin",
        "reference",
        "sha256",
        "value",
        "reviewed_by",
        "conflict",
        "detail",
        "issuer",
        "retrieved_at",
        "evidence_type",
        "validity_start",
        "validity_end",
        "coverage_start",
        "coverage_end",
        "confidence",
        "reviewer_key_id",
    )
    payload = {name: getattr(claim, name) for name in names}
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str
    ).encode()


def sign_evidence_claim(
    claim: "EvidenceClaim", *, reviewer_key_id: str, secret: str | bytes
) -> "EvidenceClaim":
    """Attach an HMAC review attestation using a protected reviewer key."""
    secret_bytes = secret.encode() if isinstance(secret, str) else secret
    unsigned = replace(claim, reviewer_key_id=reviewer_key_id, review_signature=None)
    signature = hmac.new(
        secret_bytes, _review_payload(unsigned), hashlib.sha256
    ).hexdigest()
    return replace(unsigned, review_signature=signature)


def load_trusted_reviewer_keys() -> dict[str, str] | None:
    """Load the trust root from an externally managed, access-controlled JSON file."""
    path = os.environ.get("QUANT_TRUSTED_REVIEWERS_FILE")
    if not path:
        return None
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    reviewers = payload.get("reviewers") if isinstance(payload, dict) else None
    if not isinstance(reviewers, dict) or not reviewers:
        return None
    if any(
        not isinstance(key, str) or not isinstance(value, str) or not value
        for key, value in reviewers.items()
    ):
        return None
    return reviewers


def evidence_artifact_status(
    claim: "EvidenceClaim",
    *,
    base_dir: str | Path | None = None,
    trusted_reviewers: dict[str, str] | None = None,
) -> EvidenceStatus:
    """Recheck a structured evidence claim against local content.

    URI labels without a fetched, locally retained artifact remain UNVERIFIED.
    A trusted reviewer signature binds the claim to the configured external
    key. With no trust root, a claim remains UNVERIFIED even if its hash matches.
    """
    if claim.conflict:
        return EvidenceStatus.CONFLICTED
    if not claim.reference or not claim.sha256:
        return EvidenceStatus.MISSING
    if (
        claim.origin not in AUTHENTICATING_ORIGINS
        or not claim.reviewed_by
        or not claim.issuer
        or not claim.evidence_type
        or len(claim.sha256) != 64
        or any(char not in "0123456789abcdefABCDEF" for char in claim.sha256)
    ):
        return EvidenceStatus.UNVERIFIED
    try:
        retrieved = pd.Timestamp(claim.retrieved_at)
        valid_from, valid_to = (
            pd.Timestamp(claim.validity_start),
            pd.Timestamp(claim.validity_end),
        )
        coverage_from, coverage_to = (
            pd.Timestamp(claim.coverage_start),
            pd.Timestamp(claim.coverage_end),
        )
        confidence = float(claim.confidence)
    except (TypeError, ValueError, OverflowError):
        return EvidenceStatus.UNVERIFIED
    if any(
        pd.isna(clock) or clock.tzinfo is None
        for clock in (retrieved, valid_from, valid_to, coverage_from, coverage_to)
    ):
        return EvidenceStatus.UNVERIFIED
    if (
        valid_from >= valid_to
        or coverage_from >= coverage_to
        or not 0 <= confidence <= 1
    ):
        return EvidenceStatus.UNVERIFIED
    ref = Path(claim.reference or "")
    if not ref.is_absolute() and base_dir is not None:
        ref = Path(base_dir) / ref
    try:
        if not ref.is_file():
            return EvidenceStatus.UNVERIFIED
        actual = hashlib.sha256(ref.read_bytes()).hexdigest()
    except OSError:
        return EvidenceStatus.UNVERIFIED
    if actual.lower() != str(claim.sha256).lower():
        return EvidenceStatus.CONFLICTED
    reviewers = (
        trusted_reviewers
        if trusted_reviewers is not None
        else load_trusted_reviewer_keys()
    )
    if not reviewers or not claim.reviewer_key_id or not claim.review_signature:
        return EvidenceStatus.UNVERIFIED
    secret = reviewers.get(claim.reviewer_key_id)
    if not secret:
        return EvidenceStatus.UNVERIFIED
    unsigned = replace(claim, review_signature=None)
    expected = hmac.new(
        secret.encode(), _review_payload(unsigned), hashlib.sha256
    ).hexdigest()
    return (
        EvidenceStatus.VERIFIED
        if hmac.compare_digest(expected, claim.review_signature)
        else EvidenceStatus.CONFLICTED
    )


@dataclass(frozen=True)
class EvidenceClaim:
    """A traceable evidence claim with authentication status derived from its origin."""

    origin: str | None
    reference: str | None
    sha256: str | None
    value: str | None = None
    reviewed_by: str | None = None
    conflict: bool = False
    detail: str | None = None
    issuer: str | None = None
    retrieved_at: str | None = None
    evidence_type: str | None = None
    validity_start: str | None = None
    validity_end: str | None = None
    coverage_start: str | None = None
    coverage_end: str | None = None
    confidence: float | None = None
    reviewer_key_id: str | None = None
    review_signature: str | None = None

    @property
    def status(self) -> EvidenceStatus:
        if self.conflict:
            return EvidenceStatus.CONFLICTED
        if not self.reference or not self.sha256:
            return EvidenceStatus.MISSING
        if self.origin not in AUTHENTICATING_ORIGINS or not self.reviewed_by:
            return EvidenceStatus.UNVERIFIED
        if len(self.sha256) != 64 or any(
            char not in "0123456789abcdefABCDEF" for char in self.sha256
        ):
            return EvidenceStatus.UNVERIFIED
        if not self.issuer or not self.evidence_type:
            return EvidenceStatus.UNVERIFIED
        try:
            retrieved = pd.Timestamp(self.retrieved_at)
            valid_from, valid_to = (
                pd.Timestamp(self.validity_start),
                pd.Timestamp(self.validity_end),
            )
            coverage_from, coverage_to = (
                pd.Timestamp(self.coverage_start),
                pd.Timestamp(self.coverage_end),
            )
            confidence = float(self.confidence)
        except (TypeError, ValueError, OverflowError):
            return EvidenceStatus.UNVERIFIED
        if any(
            pd.isna(clock) or clock.tzinfo is None
            for clock in (retrieved, valid_from, valid_to, coverage_from, coverage_to)
        ):
            return EvidenceStatus.UNVERIFIED
        if (
            valid_from >= valid_to
            or coverage_from >= coverage_to
            or not 0 <= confidence <= 1
        ):
            return EvidenceStatus.UNVERIFIED
        # Claim fields are not identity proof without an externally trusted key.
        return EvidenceStatus.UNVERIFIED

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "origin": self.origin,
            "reference": self.reference,
            "sha256": self.sha256,
            "value": self.value,
            "reviewed_by": self.reviewed_by,
            "detail": self.detail,
            "issuer": self.issuer,
            "retrieved_at": self.retrieved_at,
            "evidence_type": self.evidence_type,
            "validity_interval": [self.validity_start, self.validity_end],
            "coverage_interval": [self.coverage_start, self.coverage_end],
            "confidence": self.confidence,
            "reviewer_key_id": self.reviewer_key_id,
            "review_signature": self.review_signature,
        }


@dataclass(frozen=True)
class SessionSchedule:
    """Explicit expected bar starts with evidence for the declared calendar."""

    calendar_id: str
    bar_interval: str
    timezone: str
    coverage_start: str
    coverage_end: str
    expected_bar_starts: Sequence[str]
    evidence: EvidenceClaim

    def __post_init__(self) -> None:
        if not self.calendar_id or not self.calendar_id.strip():
            raise ValueError("calendar_id is required")
        try:
            ZoneInfo(self.timezone)
        except (ZoneInfoNotFoundError, TypeError) as exc:
            raise ValueError("timezone must be a valid IANA timezone") from exc
        try:
            interval = pd.Timedelta(self.bar_interval)
        except (TypeError, ValueError) as exc:
            raise ValueError("bar_interval must be a positive timedelta") from exc
        if interval <= pd.Timedelta(0):
            raise ValueError("bar_interval must be positive")
        bounds = strict_utc_series(
            pd.Series([self.coverage_start, self.coverage_end]), "schedule coverage"
        )
        if bounds.isna().any() or bounds.iloc[0] >= bounds.iloc[1]:
            raise ValueError(
                "schedule coverage must be an increasing explicit UTC range"
            )
        expected = strict_utc_series(
            pd.Series(list(self.expected_bar_starts)), "expected_bar_start"
        )
        if (
            expected.empty
            or expected.isna().any()
            or not expected.is_monotonic_increasing
            or expected.duplicated().any()
        ):
            raise ValueError(
                "expected_bar_starts must be nonempty, unique, and chronological"
            )
        if ((expected < bounds.iloc[0]) | (expected > bounds.iloc[1])).any():
            raise ValueError("expected_bar_starts must fall inside schedule coverage")
        object.__setattr__(self, "bar_interval", str(interval))
        object.__setattr__(self, "coverage_start", bounds.iloc[0].isoformat())
        object.__setattr__(self, "coverage_end", bounds.iloc[1].isoformat())
        object.__setattr__(
            self, "expected_bar_starts", tuple(value.isoformat() for value in expected)
        )

    @property
    def evidence_status(self) -> EvidenceStatus:
        if self.evidence.value != self.calendar_id:
            return EvidenceStatus.CONFLICTED
        return evidence_artifact_status(self.evidence)

    def to_dict(self) -> dict[str, Any]:
        body = {
            "calendar_id": self.calendar_id,
            "bar_interval": self.bar_interval,
            "timezone": self.timezone,
            "coverage_start": self.coverage_start,
            "coverage_end": self.coverage_end,
            "expected_bar_starts": list(self.expected_bar_starts),
        }
        encoded = json.dumps(body, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        return {
            **body,
            "schedule_sha256": hashlib.sha256(encoded).hexdigest(),
            "evidence": self.evidence.to_dict(),
            "evidence_status": self.evidence_status.value,
        }


def audit_session_gaps(
    observed_bar_starts: Sequence[str],
    schedule: SessionSchedule,
    *,
    collection_start: str | None = None,
    collection_end: str | None = None,
) -> dict[str, Any]:
    """Classify missing bars versus closures only under a verified explicit schedule."""
    if (collection_start is None) != (collection_end is None):
        raise ValueError(
            "collection_start and collection_end must be supplied together"
        )
    observed = strict_utc_series(
        pd.Series(list(observed_bar_starts)), "observed_bar_start"
    )
    if (
        observed.empty
        or observed.isna().any()
        or not observed.is_monotonic_increasing
        or observed.duplicated().any()
    ):
        raise ValueError(
            "observed_bar_starts must be nonempty, unique, and chronological"
        )
    coverage_start = pd.Timestamp(schedule.coverage_start)
    coverage_end = pd.Timestamp(schedule.coverage_end)
    if ((observed < coverage_start) | (observed > coverage_end)).any():
        return {
            "status": "BLOCKED_SCHEDULE_COVERAGE",
            "calendar_id": schedule.calendar_id,
            "schedule_sha256": schedule.to_dict()["schedule_sha256"],
            "gaps": [],
            "reason": "observed bars extend beyond the declared schedule coverage",
        }
    if collection_start is not None:
        collection = strict_utc_series(
            pd.Series([collection_start, collection_end]), "collection window"
        )
        if (
            collection.isna().any()
            or collection.iloc[0] >= collection.iloc[1]
            or collection.iloc[0] < coverage_start
            or collection.iloc[1] > coverage_end
        ):
            raise ValueError(
                "collection window must be an increasing range inside schedule coverage"
            )
        if ((observed < collection.iloc[0]) | (observed > collection.iloc[1])).any():
            return {
                "status": "BLOCKED_COLLECTION_WINDOW",
                "calendar_id": schedule.calendar_id,
                "schedule_sha256": schedule.to_dict()["schedule_sha256"],
                "gaps": [],
                "reason": "observed bars fall outside the declared collection window",
            }
        window_start, window_end = collection.iloc[0], collection.iloc[1]
        audit_scope = "declared_collection_window"
    else:
        window_start, window_end = observed.iloc[0], observed.iloc[-1]
        audit_scope = "between_first_and_last_observed_bar"
    expected = pd.DatetimeIndex(pd.to_datetime(schedule.expected_bar_starts, utc=True))
    observed_index = pd.DatetimeIndex(observed)
    expected = expected[(expected >= window_start) & (expected <= window_end)]
    unexpected = observed_index.difference(expected)
    if schedule.evidence_status is not EvidenceStatus.VERIFIED:
        return {
            "status": "CALENDAR_UNVERIFIED",
            "calendar_id": schedule.calendar_id,
            "schedule_sha256": schedule.to_dict()["schedule_sha256"],
            "evidence_status": schedule.evidence_status.value,
            "unmatched_observed_bar_starts": [
                value.isoformat() for value in unexpected
            ],
            "gaps": [],
            "audit_scope": audit_scope,
            "reason": "calendar evidence is not verified; missing bars and closures are not classified",
        }
    if len(unexpected):
        return {
            "status": "SCHEDULE_CONFLICTED",
            "calendar_id": schedule.calendar_id,
            "schedule_sha256": schedule.to_dict()["schedule_sha256"],
            "evidence_status": schedule.evidence_status.value,
            "unmatched_observed_bar_starts": [
                value.isoformat() for value in unexpected
            ],
            "gaps": [],
            "audit_scope": audit_scope,
            "reason": "observed bars do not match the verified expected schedule",
        }
    interval = pd.Timedelta(schedule.bar_interval)
    gaps: list[dict[str, Any]] = []
    missing_all = expected.difference(observed_index)
    for previous, following in zip(observed_index[:-1], observed_index[1:]):
        missing = missing_all[(missing_all > previous) & (missing_all < following)]
        if len(missing):
            gaps.append(
                {
                    "previous_bar_start": previous.isoformat(),
                    "next_bar_start": following.isoformat(),
                    "classification": "MISSING_SCHEDULED_BARS",
                    "missing_bar_starts": [value.isoformat() for value in missing],
                }
            )
        elif following - previous > interval:
            gaps.append(
                {
                    "previous_bar_start": previous.isoformat(),
                    "next_bar_start": following.isoformat(),
                    "classification": "SCHEDULED_CLOSURE",
                    "missing_bar_starts": [],
                }
            )
    if collection_start is not None:
        leading_missing = missing_all[missing_all < observed_index[0]]
        trailing_missing = missing_all[missing_all > observed_index[-1]]
        if len(leading_missing):
            gaps.append(
                {
                    "previous_bar_start": window_start.isoformat(),
                    "next_bar_start": observed_index[0].isoformat(),
                    "classification": "MISSING_SCHEDULED_BARS",
                    "missing_bar_starts": [
                        value.isoformat() for value in leading_missing
                    ],
                }
            )
        if len(trailing_missing):
            gaps.append(
                {
                    "previous_bar_start": observed_index[-1].isoformat(),
                    "next_bar_start": window_end.isoformat(),
                    "classification": "MISSING_SCHEDULED_BARS",
                    "missing_bar_starts": [
                        value.isoformat() for value in trailing_missing
                    ],
                }
            )
    return {
        "status": "MISSING_SCHEDULED_BARS"
        if any(gap["classification"] == "MISSING_SCHEDULED_BARS" for gap in gaps)
        else "NO_MISSING_SCHEDULED_BARS",
        "calendar_id": schedule.calendar_id,
        "schedule_sha256": schedule.to_dict()["schedule_sha256"],
        "evidence_status": schedule.evidence_status.value,
        "audit_scope": audit_scope,
        "gaps": gaps,
        "interpretation": "Classification relies only on the explicit schedule and evidence recorded above.",
    }


@dataclass(frozen=True)
class BarRequest:
    """Frozen description of a requested market-data slice."""

    feed_id: str
    instrument_id: str
    bar_interval: str
    price_basis: str
    timezone: str
    session_calendar: str | None = None
    start: str | None = None
    end: str | None = None
    request_metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BarBatch:
    """Raw bars and attached claims; absent source fields remain absent."""

    request: BarRequest
    bars: pd.DataFrame
    adapter_id: str | None = None
    evidence: Mapping[str, EvidenceClaim] = field(default_factory=dict)
    observed_metadata: Mapping[str, Any] = field(default_factory=dict)
    source_issue: str | None = None
    source_revision: str | None = None
    source_version: str | None = None
    raw_response_sha256: str | None = None
    received_at: str | None = None
    session_schedule: SessionSchedule | None = None


@runtime_checkable
class MarketBarAdapter(Protocol):
    """Interface implemented by a documented historical/live source adapter."""

    adapter_id: str

    def fetch_historical(self, request: BarRequest) -> BarBatch: ...

    def fetch_live(self, request: BarRequest) -> BarBatch: ...


def audit_bar_batch(
    batch: BarBatch, *, decision_time: str | pd.Series, as_of: str | None = None
) -> dict[str, Any]:
    """Audit source evidence and timestamps; never promote response labels to proof."""
    required_claims = (
        "source_id",
        "instrument_id",
        "price_basis",
        "bar_interval",
        "session_calendar",
        "clock_timezone",
        "raw_time_encoding",
        "event_time",
        "bar_start",
        "bar_end",
        "bar_completed_at",
        "available_at",
    )
    claims = {name: batch.evidence.get(name) for name in required_claims}
    claim_report: dict[str, Any] = {}
    missing_or_unverified: list[str] = []
    for name, claim in claims.items():
        if claim is None:
            claim_report[name] = {
                "status": EvidenceStatus.MISSING.value,
                "origin": None,
                "reference": None,
                "sha256": None,
                "reviewed_by": None,
            }
            missing_or_unverified.append(name)
        else:
            claim_status = evidence_artifact_status(claim)
            claim_report[name] = {**claim.to_dict(), "status": claim_status.value}
            if claim_status is not EvidenceStatus.VERIFIED:
                missing_or_unverified.append(name)

    provenance_evidence: dict[str, dict[str, Any]] = {}
    for name, claim in claims.items():
        if claim is not None:
            provenance_evidence[name] = {
                "attested": evidence_artifact_status(claim) is EvidenceStatus.VERIFIED,
                "reference": claim.reference,
            }
    # Preserve only fields returned/recorded by the adapter. Request values
    # are configuration and must not be written back as observed source data.
    source_frame = batch.bars.copy()
    for name in ("source_id", "instrument_id", "clock_timezone", "raw_time_encoding"):
        if name not in source_frame and name in batch.observed_metadata:
            source_frame[name] = batch.observed_metadata[name]
    time_audit = audit_market_time_contract(
        source_frame,
        decision_time=decision_time,
        as_of=as_of,
        evidence=provenance_evidence,
        source_timezone=batch.request.timezone,
    )
    blockers = list(missing_or_unverified)
    session_gap_audit: dict[str, Any]
    schedule = batch.session_schedule
    if batch.request.session_calendar is None:
        session_gap_audit = {"status": "BLOCKED_NO_CALENDAR_ID", "gaps": []}
        blockers.append("session_calendar is required for session gap classification")
    elif schedule is None:
        session_gap_audit = {"status": "BLOCKED_NO_EXPLICIT_SCHEDULE", "gaps": []}
        blockers.append("an explicit session schedule is required to classify bar gaps")
    elif (
        schedule.calendar_id != batch.request.session_calendar
        or schedule.timezone != batch.request.timezone
        or pd.Timedelta(schedule.bar_interval)
        != pd.Timedelta(batch.request.bar_interval)
        or batch.evidence.get("session_calendar") != schedule.evidence
    ):
        session_gap_audit = {
            "status": "SCHEDULE_CONTRACT_CONFLICT",
            "gaps": [],
            "schedule_sha256": schedule.to_dict()["schedule_sha256"],
        }
        blockers.append(
            "session schedule conflicts with request or calendar evidence claim"
        )
    elif "bar_start" not in batch.bars:
        session_gap_audit = {"status": "BLOCKED_MISSING_BAR_STARTS", "gaps": []}
        blockers.append("bar_start values are required for session gap classification")
    elif (batch.request.start is None) != (batch.request.end is None):
        session_gap_audit = {
            "status": "BLOCKED_INCOMPLETE_COLLECTION_WINDOW",
            "gaps": [],
            "schedule_sha256": schedule.to_dict()["schedule_sha256"],
        }
        blockers.append(
            "request start and end must both be present to audit collection boundaries"
        )
    else:
        window: dict[str, str] = {}
        if batch.request.start is not None and batch.request.end is not None:
            window = {
                "collection_start": batch.request.start,
                "collection_end": batch.request.end,
            }
        try:
            session_gap_audit = audit_session_gaps(
                batch.bars["bar_start"].tolist(), schedule, **window
            )
        except ValueError as exc:
            session_gap_audit = {
                "status": "BLOCKED_INVALID_SCHEDULE_AUDIT",
                "gaps": [],
                "reason": str(exc),
                "schedule_sha256": schedule.to_dict()["schedule_sha256"],
            }
        if session_gap_audit.get("status") != "NO_MISSING_SCHEDULED_BARS":
            blockers.append(f"session gap audit is {session_gap_audit.get('status')}")
    static_claims = (
        "source_id",
        "instrument_id",
        "price_basis",
        "bar_interval",
        "session_calendar",
        "clock_timezone",
        "raw_time_encoding",
    )
    for name in static_claims:
        claim = claims[name]
        if claim is None or not claim.value:
            blockers.append(f"evidence claim value is missing for {name}")
            continue
        if name in source_frame:
            observed = source_frame[name].dropna().astype(str).unique().tolist()
        elif (
            name in batch.observed_metadata
            and batch.observed_metadata[name] is not None
        ):
            observed = [str(batch.observed_metadata[name])]
        else:
            observed = []
        if not observed:
            blockers.append(f"observed source metadata is missing for {name}")
        elif observed != [str(claim.value)]:
            blockers.append(
                f"evidence claim conflicts with observed source metadata for {name}"
            )
    request_values = {
        "source_id": batch.request.feed_id,
        "instrument_id": batch.request.instrument_id,
        "bar_interval": batch.request.bar_interval,
        "price_basis": batch.request.price_basis,
        "clock_timezone": batch.request.timezone,
        "session_calendar": batch.request.session_calendar,
    }
    for name, requested in request_values.items():
        claim = claims[name]
        if (
            claim is not None
            and claim.value is not None
            and requested is not None
            and str(claim.value) != str(requested)
        ):
            blockers.append(f"requested {name} conflicts with evidence claim")
    if batch.raw_response_sha256 is not None and (
        len(batch.raw_response_sha256) != 64
        or any(
            char not in "0123456789abcdefABCDEF" for char in batch.raw_response_sha256
        )
    ):
        blockers.append("raw response checksum is malformed")
    if time_audit.get("status") != "PIT_ELIGIBLE_FOR_REVIEW":
        blockers.extend(time_audit.get("blocking_reasons", []))
    status = "PIT_ELIGIBLE_FOR_REVIEW" if not blockers else "BLOCKED"
    return {
        "schema_version": "1.0.0",
        "status": status,
        "adapter_id": batch.adapter_id,
        "request": {
            "feed_id": batch.request.feed_id,
            "instrument_id": batch.request.instrument_id,
            "bar_interval": batch.request.bar_interval,
            "price_basis": batch.request.price_basis,
            "timezone": batch.request.timezone,
            "session_calendar": batch.request.session_calendar,
            "start": batch.request.start,
            "end": batch.request.end,
            "request_metadata": dict(batch.request.request_metadata),
        },
        "evidence_claims": claim_report,
        "observed_metadata": dict(batch.observed_metadata),
        "source_issue": batch.source_issue,
        "source_revision": batch.source_revision,
        "source_version": batch.source_version,
        "raw_response_sha256": batch.raw_response_sha256,
        "received_at": batch.received_at,
        "session_gap_audit": session_gap_audit,
        "rows": int(len(batch.bars)),
        "time_audit": time_audit,
        "blockers": sorted(set(blockers)),
        "interpretation": "Config values and ordinary provider responses do not authenticate identity, clocks, sessions, units, or revision semantics.",
    }
