"""Fail-closed availability checks for features with explicit source-row windows.

This module intentionally does not infer dependency windows from prose. The
caller supplies exact row offsets for every feature and a separate source audit
from ``provenance_contract``. A clock-safe feature is only eligible for review;
this helper cannot authenticate the source or approve predictive use.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import pandas as pd

from quant.eda.provenance_contract import strict_utc_series


def _parse_timestamp(
    value: Any, field: str, source_timezone: str | None = None
) -> pd.Timestamp | pd.NaT:
    try:
        return strict_utc_series(
            pd.Series([value]), field, source_timezone=source_timezone
        ).iloc[0]
    except (TypeError, ValueError, OverflowError):
        return pd.NaT


def _complete(value: Any) -> bool | None:
    if pd.isna(value):
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "complete", "completed"}:
            return True
        if normalized in {"false", "0", "no", "incomplete", "partial"}:
            return False
    return None


def _normalize_offsets(
    feature_dependency_offsets: Mapping[str, Iterable[int]],
) -> dict[str, tuple[int, ...]]:
    if not feature_dependency_offsets:
        raise ValueError("feature_dependency_offsets must contain at least one feature")
    result: dict[str, tuple[int, ...]] = {}
    for feature, supplied in feature_dependency_offsets.items():
        if not isinstance(feature, str) or not feature.strip():
            raise ValueError("feature names must be non-empty strings")
        offsets = tuple(supplied)
        if not offsets:
            raise ValueError(
                f"feature {feature!r} must have at least one dependency offset"
            )
        if any(
            not isinstance(offset, int) or isinstance(offset, bool)
            for offset in offsets
        ):
            raise ValueError(f"feature {feature!r} dependency offsets must be integers")
        if len(set(offsets)) != len(offsets):
            raise ValueError(f"feature {feature!r} dependency offsets must be unique")
        if any(offset > 0 for offset in offsets):
            raise ValueError(f"feature {feature!r} has a look-ahead dependency offset")
        result[feature] = tuple(sorted(offsets))
    return result


def audit_feature_availability(
    decisions: pd.DataFrame,
    source_rows: pd.DataFrame,
    *,
    decision_time_column: str,
    feature_dependency_offsets: Mapping[str, Iterable[int]],
    source_audit: Mapping[str, Any] | None,
    available_at_column: str = "available_at",
    bar_completed_at_column: str = "bar_completed_at",
    ingested_at_column: str = "ingested_at",
    complete_column: str = "is_complete",
    event_time_column: str = "event_time",
    bar_start_column: str = "bar_start",
    bar_end_column: str = "bar_end",
    require_ingested_at: bool = True,
    source_timezone: str | None = None,
    max_age: str | pd.Timedelta | None = None,
) -> dict[str, Any]:
    """Audit each feature sample against all source rows in its declared window.

    Row offsets are relative to each sample's position in equally sized,
    chronologically aligned ``decisions`` and ``source_rows`` frames. Negative
    offsets refer to prior observations; zero refers to the aligned row. Any
    positive offset is rejected before data is examined.

    ``known_at`` is the maximum of source ``available_at`` and pipeline
    ``ingested_at`` across every dependency row. Historical PIT defaults to
    requiring ``ingested_at``; callers may disable that only for a separately
    labeled source-clock-only audit. A passing timestamp/window check is still
    blocked unless a distinct source audit is supplied with status
    ``PIT_ELIGIBLE_FOR_REVIEW``.
    """
    offsets_by_feature = _normalize_offsets(feature_dependency_offsets)
    if len(decisions) != len(source_rows):
        raise ValueError(
            "decisions and source_rows must have equal lengths and positional alignment"
        )
    if not decisions.index.equals(source_rows.index):
        raise ValueError("decisions and source_rows must have identical indexes")
    if decision_time_column not in decisions:
        raise ValueError(f"decision-time column {decision_time_column!r} is missing")

    age_limit: pd.Timedelta | None = None
    age_policy_error: str | None = None
    if max_age is not None:
        try:
            age_limit = pd.Timedelta(max_age)
            if age_limit < pd.Timedelta(0):
                raise ValueError("max_age must not be negative")
        except (TypeError, ValueError) as exc:
            age_policy_error = str(exc)

    source_audit_status = (
        source_audit.get("status") if isinstance(source_audit, Mapping) else None
    )
    source_contract_passed = source_audit_status == "PIT_ELIGIBLE_FOR_REVIEW"
    source_contract_reason = (
        None
        if source_contract_passed
        else f"source evidence contract did not pass: {source_audit_status or 'NOT_SUPPLIED'}"
    )

    clock_columns = {
        "available_at": available_at_column,
        "bar_completed_at": bar_completed_at_column,
        "ingested_at": ingested_at_column,
        "event_time": event_time_column,
        "bar_start": bar_start_column,
        "bar_end": bar_end_column,
    }
    parsed_clocks: dict[str, list[pd.Timestamp | pd.NaT]] = {}
    for logical_name, column in clock_columns.items():
        values: list[pd.Timestamp | pd.NaT] = []
        for raw_value in (
            source_rows[column]
            if column in source_rows
            else [pd.NaT] * len(source_rows)
        ):
            values.append(_parse_timestamp(raw_value, column, source_timezone))
        parsed_clocks[logical_name] = values
    completion_values = (
        [_complete(value) for value in source_rows[complete_column]]
        if complete_column in source_rows
        else [None] * len(source_rows)
    )

    feature_results: dict[str, Any] = {}
    every_row_passes = True
    for feature, offsets in offsets_by_feature.items():
        row_results = []
        for sample_position, (_, decision) in enumerate(decisions.iterrows()):
            decision_value = _parse_timestamp(
                decision[decision_time_column], decision_time_column
            )
            reasons: list[str] = []
            dependency_positions = [sample_position + offset for offset in offsets]
            if any(
                position < 0 or position >= len(source_rows)
                for position in dependency_positions
            ):
                reasons.append(
                    "one or more declared dependency rows fall outside the supplied source history"
                )
            decision_valid = pd.notna(decision_value)
            if not decision_valid:
                reasons.append(
                    "explicit timezone-aware decision_time is missing or invalid"
                )
            if age_policy_error:
                reasons.append(f"invalid max_age policy: {age_policy_error}")
            if not source_contract_passed and source_contract_reason:
                reasons.append(source_contract_reason)

            dependency_known_at: list[pd.Timestamp] = []
            dependency_bar_ends: list[pd.Timestamp] = []
            dependency_evidence: list[dict[str, Any]] = []
            for source_position in dependency_positions:
                if source_position < 0 or source_position >= len(source_rows):
                    continue
                clocks = {
                    name: parsed_clocks[name][source_position] for name in clock_columns
                }
                complete = completion_values[source_position]
                if pd.isna(clocks["available_at"]):
                    reasons.append(
                        f"dependency row {source_position} has missing or invalid available_at"
                    )
                if pd.isna(clocks["bar_completed_at"]):
                    reasons.append(
                        f"dependency row {source_position} has missing or invalid bar_completed_at"
                    )
                for required_clock in ("event_time", "bar_start", "bar_end"):
                    if pd.isna(clocks[required_clock]):
                        reasons.append(
                            f"dependency row {source_position} has missing or invalid {required_clock}"
                        )
                if require_ingested_at and pd.isna(clocks["ingested_at"]):
                    reasons.append(
                        f"dependency row {source_position} has missing or invalid ingested_at required for retrospective PIT"
                    )
                if complete is None:
                    reasons.append(
                        f"dependency row {source_position} has unknown completion status"
                    )
                elif not complete:
                    reasons.append(f"dependency row {source_position} is incomplete")
                if (
                    pd.notna(clocks["bar_completed_at"])
                    and pd.notna(clocks["bar_end"])
                    and clocks["bar_completed_at"] < clocks["bar_end"]
                ):
                    reasons.append(
                        f"dependency row {source_position} completed before bar_end"
                    )
                if (
                    pd.notna(clocks["available_at"])
                    and pd.notna(clocks["bar_completed_at"])
                    and clocks["available_at"] < clocks["bar_completed_at"]
                ):
                    reasons.append(
                        f"dependency row {source_position} available before bar completion"
                    )

                knowledge_clocks = [clocks["available_at"]]
                if require_ingested_at or pd.notna(clocks["ingested_at"]):
                    knowledge_clocks.append(clocks["ingested_at"])
                if all(pd.notna(value) for value in knowledge_clocks):
                    known_at = max(knowledge_clocks)
                    dependency_known_at.append(known_at)
                    if decision_valid and known_at > decision_value:
                        reasons.append(
                            f"dependency row {source_position} known_at is later than decision_time"
                        )
                else:
                    known_at = pd.NaT
                for clock_name in (
                    "event_time",
                    "bar_start",
                    "bar_end",
                    "bar_completed_at",
                    "available_at",
                    "ingested_at",
                ):
                    clock = clocks[clock_name]
                    if pd.notna(clock) and decision_valid and clock > decision_value:
                        reasons.append(
                            f"dependency row {source_position} {clock_name} is later than decision_time"
                        )
                if pd.notna(clocks["bar_end"]):
                    dependency_bar_ends.append(clocks["bar_end"])
                    if (
                        age_limit is not None
                        and decision_valid
                        and decision_value - clocks["bar_end"] > age_limit
                    ):
                        reasons.append(
                            f"dependency row {source_position} bar_end exceeds max_age"
                        )
                dependency_evidence.append(
                    {
                        "source_position": source_position,
                        "known_at": known_at.isoformat()
                        if pd.notna(known_at)
                        else None,
                        "available_at": clocks["available_at"].isoformat()
                        if pd.notna(clocks["available_at"])
                        else None,
                        "ingested_at": clocks["ingested_at"].isoformat()
                        if pd.notna(clocks["ingested_at"])
                        else None,
                        "bar_completed_at": clocks["bar_completed_at"].isoformat()
                        if pd.notna(clocks["bar_completed_at"])
                        else None,
                        "is_complete": complete,
                    }
                )
            # Keep the observed known_at even when a separate gate (such as
            # evidence provenance, completion, or staleness) blocks eligibility.
            sample_known_at = (
                max(dependency_known_at)
                if len(dependency_known_at) == len(dependency_positions)
                and dependency_positions
                else pd.NaT
            )
            unique_reasons = list(dict.fromkeys(reasons))
            status = "PIT_ELIGIBLE_FOR_REVIEW" if not unique_reasons else "BLOCKED"
            if status != "PIT_ELIGIBLE_FOR_REVIEW":
                every_row_passes = False
            row_results.append(
                {
                    "sample_position": sample_position,
                    "decision_time": decision_value.isoformat()
                    if decision_valid
                    else None,
                    "known_at": sample_known_at.isoformat()
                    if pd.notna(sample_known_at)
                    else None,
                    "dependency_positions": dependency_positions,
                    "dependency_clocks": dependency_evidence,
                    "status": status,
                    "blocking_reasons": unique_reasons,
                }
            )
        feature_results[feature] = {
            "dependency_row_offsets": list(offsets),
            "rows": row_results,
            "eligible_rows": sum(
                row["status"] == "PIT_ELIGIBLE_FOR_REVIEW" for row in row_results
            ),
            "blocked_rows": sum(row["status"] == "BLOCKED" for row in row_results),
        }

    status = (
        "PIT_ELIGIBLE_FOR_REVIEW"
        if source_contract_passed and every_row_passes
        else "BLOCKED"
    )
    return {
        "schema_version": "1.0",
        "status": status,
        "predictive_eligibility": "PENDING_INTEGRATION_REVIEW"
        if status == "PIT_ELIGIBLE_FOR_REVIEW"
        else "BLOCKED",
        "source_evidence_contract_status": source_audit_status or "NOT_SUPPLIED",
        "ingestion_policy": (
            "known_at=max(available_at, ingested_at) for every dependency row"
            if require_ingested_at
            else "source-clock-only; historical pipeline ingestion timing was explicitly not required"
        ),
        "decision_time_column": decision_time_column,
        "max_age": str(age_limit) if age_limit is not None else None,
        "features": feature_results,
        "limitations": [
            "timestamps and window checks do not authenticate feed identity, units, source semantics, or revision completeness",
            "source_audit must separately pass; timestamp presence alone never makes a feature authenticated",
            "offsets are positional and require source_rows sorted/aligned to decisions by the caller",
            "this audit does not score targets or evaluate predictive performance",
        ],
    }
