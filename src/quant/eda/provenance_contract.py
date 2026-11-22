"""Fail-closed audit helpers for market source identity and bar clocks.

This module audits evidence supplied in a source frame. It never upgrades a
provider label, local timestamp, or caller assertion into authenticated
provenance without an explicit evidence reference.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


MARKET_CLOCK_FIELDS = (
    "event_time",
    "bar_start",
    "bar_end",
    "bar_completed_at",
    "available_at",
    "ingested_at",
)


def strict_utc_series(
    values: pd.Series, field_name: str, *, source_timezone: str | None = None
) -> pd.Series:
    """Parse source clocks to UTC; require explicit offsets or an explicit IANA zone.

    Localizing naive values uses ``ambiguous='raise'`` and ``nonexistent='raise'``.
    This deliberately fails on DST folds/gaps instead of guessing a UTC instant.
    """
    parsed: list[pd.Timestamp | pd.NaT] = []
    for value in values:
        parsed.append(
            _strict_utc_value(value, field_name, source_timezone=source_timezone)
        )
    return pd.Series(parsed, index=values.index, dtype="datetime64[ns, UTC]")


def _strict_utc_value(
    value: Any, field_name: str, *, source_timezone: str | None = None
) -> pd.Timestamp | pd.NaT:
    if pd.isna(value):
        return pd.NaT
    try:
        timestamp = pd.Timestamp(value)
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            if source_timezone is None:
                raise ValueError(
                    f"{field_name} must be timezone-aware or have an explicit source_timezone"
                )
            timestamp = timestamp.tz_localize(
                source_timezone, ambiguous="raise", nonexistent="raise"
            )
        return timestamp.tz_convert("UTC")
    except Exception as exc:
        raise ValueError(
            f"invalid {field_name} value {value!r} ({type(exc).__name__}): {exc}"
        ) from exc


def _evidence_ref(evidence: dict[str, Any] | None, logical_name: str) -> str | None:
    if not isinstance(evidence, dict):
        return None
    item = evidence.get(logical_name)
    if isinstance(item, dict):
        reference = item.get("reference")
    else:
        reference = item
    if isinstance(reference, str) and reference.strip():
        return reference.strip()
    return None


def _observed_field(
    frame: pd.DataFrame,
    logical_name: str,
    candidates: tuple[str, ...],
    evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    column = next((name for name in candidates if name in frame.columns), None)
    reference = _evidence_ref(evidence, logical_name)
    if column is None:
        return {
            "status": "UNKNOWN",
            "column": None,
            "values": [],
            "evidence_reference": reference,
        }
    values = frame[column].dropna().astype(str).drop_duplicates().tolist()
    item = evidence.get(logical_name) if isinstance(evidence, dict) else None
    attested = isinstance(item, dict) and item.get("attested") is True
    status = (
        "AUTHENTICATED"
        if values and reference and attested
        else "OBSERVED_UNVERIFIED"
        if values
        else "UNKNOWN"
    )
    return {
        "status": status,
        "column": column,
        "values": values,
        "non_null_rows": int(frame[column].notna().sum()),
        "missing_rows": int(frame[column].isna().sum()),
        "evidence_reference": reference,
    }


def audit_market_time_contract(
    frame: pd.DataFrame,
    *,
    as_of: Any | None = None,
    max_age: str | pd.Timedelta | None = None,
    source_timezone: str | None = None,
    decision_time: Any | pd.Series | None = None,
    evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a serializable source/time audit and fail-closed PIT verdict.

    Canonical bar clocks are consumed only from their named columns. Fields
    such as ``trade_date``, ``timestamp_utc`` and ``source_timestamp_th`` are
    reported as labels/observations elsewhere; they are not silently mapped
    to event or availability clocks here.
    """
    identity = {
        "source_id": _observed_field(
            frame, "source_id", ("source_id", "source"), evidence
        ),
        "instrument_id": _observed_field(
            frame,
            "instrument_id",
            ("instrument_id", "provider_symbol", "symbol"),
            evidence,
        ),
        "clock_timezone": _observed_field(
            frame, "clock_timezone", ("clock_timezone",), evidence
        ),
        "raw_time_encoding": _observed_field(
            frame, "raw_time_encoding", ("raw_time_encoding",), evidence
        ),
    }
    clocks: dict[str, Any] = {}
    parsed: dict[str, pd.Series] = {}
    findings: list[dict[str, Any]] = []
    max_age_delta: pd.Timedelta | None = None
    if max_age is not None:
        try:
            max_age_delta = pd.Timedelta(max_age)
            if max_age_delta < pd.Timedelta(0):
                raise ValueError("max_age must not be negative")
        except (TypeError, ValueError) as exc:
            findings.append({"code": "invalid_max_age", "detail": str(exc)})
    for name in MARKET_CLOCK_FIELDS:
        if name not in frame:
            clocks[name] = {
                "status": "UNKNOWN",
                "column": None,
                "present_rows": 0,
                "missing_rows": int(len(frame)),
                "invalid_rows": 0,
                "evidence_reference": _evidence_ref(evidence, name),
            }
            continue
        values = frame[name]
        missing_rows = int(values.isna().sum())
        utc_values: list[pd.Timestamp | pd.NaT] = []
        invalid_rows = []
        for index, value in values.items():
            try:
                utc_values.append(
                    _strict_utc_value(value, name, source_timezone=source_timezone)
                )
            except ValueError as exc:
                utc_values.append(pd.NaT)
                invalid_rows.append(index)
                findings.append(
                    {
                        "code": "invalid_or_ambiguous_clock",
                        "field": name,
                        "row": _json_scalar(index),
                        "detail": str(exc),
                    }
                )
        utc = pd.Series(utc_values, index=values.index, dtype="datetime64[ns, UTC]")
        parsed[name] = utc
        item = evidence.get(name) if isinstance(evidence, dict) else None
        attested = isinstance(item, dict) and item.get("attested") is True
        status = (
            "INVALID_CLOCK_VALUES"
            if invalid_rows
            else "AUTHENTICATED"
            if utc.notna().any() and _evidence_ref(evidence, name) and attested
            else "OBSERVED_UNVERIFIED"
            if utc.notna().any()
            else "UNKNOWN"
        )
        clocks[name] = {
            "status": status,
            "column": name,
            "present_rows": int(utc.notna().sum()),
            "missing_rows": missing_rows,
            "invalid_rows": len(invalid_rows),
            "invalid_row_indices": [_json_scalar(i) for i in invalid_rows],
            "minimum_utc": utc.min().isoformat() if utc.notna().any() else None,
            "maximum_utc": utc.max().isoformat() if utc.notna().any() else None,
            "evidence_reference": _evidence_ref(evidence, name),
        }

    def add_finding(code: str, rows: list[int], detail: str) -> None:
        if rows:
            findings.append({"code": code, "rows": rows, "detail": detail})

    if "bar_start" in parsed and parsed["bar_start"].notna().any():
        starts = parsed["bar_start"]
        ends = parsed.get("bar_end")
        if ends is not None:
            bad = (
                (starts.notna() & ends.notna() & starts.ge(ends))
                .to_numpy()
                .nonzero()[0]
                .tolist()
            )
            add_finding(
                "invalid_bar_interval", bad, "bar_start must be earlier than bar_end"
            )
        reordered = starts.diff().dropna() < pd.Timedelta(0)
        add_finding(
            "reordered_bars",
            reordered[reordered].index.tolist(),
            "input bar_start values are not nondecreasing",
        )
        key_columns = [
            name
            for name in (
                "source_id",
                "instrument_id",
                "source",
                "symbol",
                "provider_symbol",
            )
            if name in frame.columns
        ]
        keys = pd.DataFrame(index=frame.index)
        for name in key_columns:
            keys[name] = frame[name]
        keys["bar_start_utc"] = starts
        duplicate = keys.duplicated(keep=False) & starts.notna()
        add_finding(
            "duplicate_bars",
            duplicate[duplicate].index.tolist(),
            "duplicate source/instrument/bar_start keys require explicit revision resolution",
        )

    if "bar_end" in parsed and "bar_completed_at" in parsed:
        bad = (
            (parsed["bar_completed_at"] < parsed["bar_end"])
            & parsed["bar_completed_at"].notna()
            & parsed["bar_end"].notna()
        )
        add_finding(
            "completion_before_bar_end",
            bad[bad].index.tolist(),
            "bar_completed_at precedes bar_end",
        )
    if "bar_completed_at" in parsed and "available_at" in parsed:
        bad = (
            (parsed["available_at"] < parsed["bar_completed_at"])
            & parsed["available_at"].notna()
            & parsed["bar_completed_at"].notna()
        )
        add_finding(
            "availability_before_completion",
            bad[bad].index.tolist(),
            "available_at precedes bar_completed_at",
        )

    if "is_complete" in frame.columns:
        complete = frame["is_complete"].map(_bool_value)
        incomplete_rows = complete.index[complete.eq(False)].tolist()
        unknown_rows = complete.index[complete.isna()].tolist()
        add_finding(
            "incomplete_bars", incomplete_rows, "bar is explicitly marked incomplete"
        )
        add_finding(
            "completion_status_unknown",
            unknown_rows,
            "bar completion flag is missing or unrecognized",
        )
        completion_status = (
            "ALL_COMPLETE"
            if complete.notna().all() and complete.eq(True).all()
            else "NOT_ALL_COMPLETE"
        )
    elif "complete" in frame.columns:
        complete = frame["complete"].map(_bool_value)
        incomplete_rows = complete.index[complete.eq(False)].tolist()
        unknown_rows = complete.index[complete.isna()].tolist()
        add_finding(
            "incomplete_bars", incomplete_rows, "bar is explicitly marked incomplete"
        )
        add_finding(
            "completion_status_unknown",
            unknown_rows,
            "bar completion flag is missing or unrecognized",
        )
        completion_status = (
            "ALL_COMPLETE"
            if complete.notna().all() and complete.eq(True).all()
            else "NOT_ALL_COMPLETE"
        )
    else:
        complete = None
        completion_status = "UNKNOWN"
        findings.append(
            {
                "code": "completion_flag_missing",
                "detail": "no is_complete/complete field is supplied",
            }
        )

    session_check: dict[str, Any] = {
        "status": "UNKNOWN",
        "checked_rows": 0,
        "violating_rows": [],
    }
    if {"session_start", "session_end", "bar_start", "bar_end"} <= set(frame.columns):
        try:
            session_start = strict_utc_series(
                frame["session_start"], "session_start", source_timezone=source_timezone
            )
            session_end = strict_utc_series(
                frame["session_end"], "session_end", source_timezone=source_timezone
            )
            if "bar_start" in parsed and "bar_end" in parsed:
                usable = (
                    session_start.notna()
                    & session_end.notna()
                    & parsed["bar_start"].notna()
                    & parsed["bar_end"].notna()
                )
                bad = usable & (
                    (parsed["bar_start"] < session_start)
                    | (parsed["bar_end"] > session_end)
                    | (session_start >= session_end)
                )
                rows = bad[bad].index.tolist()
                incomplete_rows = usable.index[~usable].tolist()
                session_check = {
                    "status": "INCONSISTENT"
                    if rows
                    else "INCOMPLETE_EVIDENCE"
                    if incomplete_rows
                    else "CONSISTENT_FOR_SUPPLIED_ROWS",
                    "checked_rows": int(usable.sum()),
                    "violating_rows": rows,
                    "missing_or_invalid_rows": [
                        _json_scalar(i) for i in incomplete_rows
                    ],
                    "interpretation": "checks only supplied session boundaries; no venue calendar is inferred",
                }
                add_finding(
                    "session_boundary_mismatch",
                    rows,
                    "bar interval falls outside the explicitly supplied session boundaries",
                )
                if incomplete_rows:
                    findings.append(
                        {
                            "code": "session_boundary_missing",
                            "rows": [_json_scalar(i) for i in incomplete_rows],
                            "detail": "one or more explicit session boundary values are missing or invalid",
                        }
                    )
        except ValueError as exc:
            session_check = {
                "status": "INVALID_SESSION_CLOCKS",
                "checked_rows": 0,
                "violating_rows": [],
                "detail": str(exc),
            }
            findings.append({"code": "invalid_session_clocks", "detail": str(exc)})

    freshness: dict[str, Any] = {
        "status": "UNKNOWN",
        "as_of_utc": None,
        "max_age": str(max_age) if max_age is not None else None,
    }
    if as_of is not None and max_age is not None:
        try:
            parsed_as_of = strict_utc_series(
                pd.Series([as_of]), "as_of", source_timezone=source_timezone
            ).iloc[0]
            freshness["as_of_utc"] = parsed_as_of.isoformat()
            freshness["max_age"] = (
                str(max_age_delta) if max_age_delta is not None else None
            )
            freshness_clock = parsed.get("bar_end")
            if max_age_delta is None:
                freshness["status"] = "INVALID_FRESHNESS_POLICY"
            elif freshness_clock is not None and freshness_clock.notna().any():
                latest = freshness_clock.max()
                future = latest > parsed_as_of
                stale = not future and parsed_as_of - latest > max_age_delta
                status = (
                    "FUTURE_BAR_RELATIVE_TO_AS_OF"
                    if future
                    else "STALE"
                    if stale
                    else "FRESH_WITHIN_POLICY"
                )
                freshness.update(
                    {"status": status, "latest_bar_end_utc": latest.isoformat()}
                )
                if future:
                    findings.append(
                        {
                            "code": "FUTURE_BAR_RELATIVE_TO_AS_OF",
                            "detail": "latest bar_end is later than the explicit as_of clock",
                        }
                    )
                elif stale:
                    findings.append(
                        {
                            "code": "stale_latest_bar",
                            "detail": "latest bar_end exceeds the explicit max_age policy",
                        }
                    )
        except (ValueError, TypeError) as exc:
            freshness["status"] = "INVALID_FRESHNESS_POLICY"
            findings.append({"code": "invalid_freshness_policy", "detail": str(exc)})

    if decision_time is None:
        decision_utc = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns, UTC]")
        decision_error_rows: list[Any] = frame.index.tolist()
        decision_status = "UNKNOWN"
    else:
        decision_values = (
            pd.Series([decision_time] * len(frame), index=frame.index)
            if not isinstance(decision_time, pd.Series)
            else decision_time.reindex(frame.index)
        )
        decision_values.index = frame.index
        decision_utc_values: list[pd.Timestamp | pd.NaT] = []
        decision_error_rows = []
        for index, value in decision_values.items():
            try:
                decision_utc_values.append(
                    _strict_utc_value(value, "decision_time", source_timezone=None)
                )
            except ValueError as exc:
                decision_utc_values.append(pd.NaT)
                decision_error_rows.append(index)
                findings.append(
                    {
                        "code": "invalid_decision_time",
                        "row": _json_scalar(index),
                        "detail": str(exc),
                    }
                )
        decision_utc = pd.Series(
            decision_utc_values, index=frame.index, dtype="datetime64[ns, UTC]"
        )
        decision_status = (
            "VALID" if decision_utc.notna().all() else "INVALID_OR_MISSING"
        )
    if decision_time is None:
        findings.append(
            {
                "code": "decision_time_required",
                "detail": "supply an explicit timezone-aware decision_time for every row",
            }
        )

    row_statuses = []
    for index in frame.index:
        row_reasons = []
        if decision_utc.loc[index] is pd.NaT or pd.isna(decision_utc.loc[index]):
            row_reasons.append(
                "explicit timezone-aware decision_time is missing or invalid"
            )
        unauthenticated_identity = [
            name
            for name in (
                "source_id",
                "instrument_id",
                "clock_timezone",
                "raw_time_encoding",
            )
            if identity[name]["status"] != "AUTHENTICATED"
        ]
        if unauthenticated_identity:
            row_reasons.append(
                "identity/time metadata lacks evidence-backed authentication: "
                + ", ".join(unauthenticated_identity)
            )
        for name in (
            "event_time",
            "bar_start",
            "bar_end",
            "bar_completed_at",
            "available_at",
        ):
            if name not in parsed:
                row_reasons.append(f"required clock {name} is absent")
            elif pd.isna(parsed[name].loc[index]):
                row_reasons.append(f"required clock {name} is missing or invalid")
            elif clocks[name]["status"] != "AUTHENTICATED":
                row_reasons.append(f"required clock {name} is not authenticated")
        if complete is None or pd.isna(complete.loc[index]):
            row_reasons.append("bar completion is not explicitly known")
        elif not bool(complete.loc[index]):
            row_reasons.append("bar is incomplete")
        cutoff = decision_utc.loc[index]
        if pd.notna(cutoff):
            for name in ("event_time", "bar_end", "bar_completed_at", "available_at"):
                if (
                    name in parsed
                    and pd.notna(parsed[name].loc[index])
                    and parsed[name].loc[index] > cutoff
                ):
                    row_reasons.append(f"{name} is later than decision_time")
            if (
                max_age_delta is not None
                and "bar_end" in parsed
                and pd.notna(parsed["bar_end"].loc[index])
            ):
                if cutoff - parsed["bar_end"].loc[index] > max_age_delta:
                    row_reasons.append(
                        "bar_end exceeds the explicit max_age from decision_time"
                    )
        row_statuses.append(
            {
                "row": _json_scalar(index),
                "decision_time_utc": decision_utc.loc[index].isoformat()
                if pd.notna(decision_utc.loc[index])
                else None,
                "status": "PIT_ELIGIBLE_FOR_REVIEW" if not row_reasons else "BLOCKED",
                "blocking_reasons": row_reasons,
            }
        )

    required_identity_ok = all(
        identity[name]["status"] == "AUTHENTICATED"
        for name in (
            "source_id",
            "instrument_id",
            "clock_timezone",
            "raw_time_encoding",
        )
    )
    required_clocks = (
        "event_time",
        "bar_start",
        "bar_end",
        "bar_completed_at",
        "available_at",
    )
    clocks_ok = all(
        clocks[name]["status"] == "AUTHENTICATED" for name in required_clocks
    )
    no_findings = not findings
    all_complete = completion_status == "ALL_COMPLETE"
    fresh = freshness["status"] in {"UNKNOWN", "FRESH_WITHIN_POLICY"}
    eligible = (
        required_identity_ok
        and clocks_ok
        and all_complete
        and no_findings
        and fresh
        and decision_status == "VALID"
        and all(item["status"] == "PIT_ELIGIBLE_FOR_REVIEW" for item in row_statuses)
    )
    reasons = []
    if not required_identity_ok:
        unauthenticated = [
            name
            for name in (
                "source_id",
                "instrument_id",
                "clock_timezone",
                "raw_time_encoding",
            )
            if identity[name]["status"] != "AUTHENTICATED"
        ]
        reasons.append(
            "these identity/time metadata fields need explicit evidence references: "
            + ", ".join(unauthenticated)
        )
    if not clocks_ok:
        reasons.append(
            "event/bar lifecycle and availability clocks require explicit timezone-aware source evidence"
        )
    if not all_complete:
        reasons.append("all bars must have an explicit true completion flag")
    if findings:
        reasons.append(
            "one or more clock, ordering, session, or freshness checks failed"
        )
    if freshness["status"] == "STALE":
        reasons.append("latest bar exceeds the caller-supplied freshness policy")
    if freshness["status"] == "FUTURE_BAR_RELATIVE_TO_AS_OF":
        reasons.append("latest bar_end is later than the caller-supplied as_of clock")
    row_level_reasons = sorted(
        {reason for row in row_statuses for reason in row["blocking_reasons"]}
    )
    reasons.extend(
        f"row-level PIT gate failed: {reason}" for reason in row_level_reasons
    )
    return {
        "schema_version": "1.0",
        "status": "PIT_ELIGIBLE_FOR_REVIEW" if eligible else "BLOCKED",
        "predictive_eligibility": "PENDING_INTEGRATION_REVIEW"
        if eligible
        else "BLOCKED",
        "source_identity": identity,
        "ingestion_semantics": "ingested_at is the observed pipeline ingestion clock; it never substitutes for source available_at or bar_completed_at",
        "clocks": clocks,
        "completion": {
            "status": completion_status,
            "explicit_flag_column": "is_complete"
            if "is_complete" in frame
            else "complete"
            if "complete" in frame
            else None,
            "true_rows": int(complete.eq(True).sum()) if complete is not None else 0,
            "false_rows": int(complete.eq(False).sum()) if complete is not None else 0,
            "unknown_rows": int(complete.isna().sum())
            if complete is not None
            else int(len(frame)),
        },
        "session_boundaries": session_check,
        "freshness": freshness,
        "decision_time": {
            "status": decision_status,
            "values_utc": [item["decision_time_utc"] for item in row_statuses],
            "invalid_row_indices": [_json_scalar(i) for i in decision_error_rows],
        },
        "row_statuses": row_statuses,
        "missingness": {
            name: clocks[name]["missing_rows"] for name in MARKET_CLOCK_FIELDS
        },
        "findings": findings,
        "blocking_reasons": reasons,
        "limitations": [
            "provider labels are observed values, not independent feed authentication",
            "a passing synthetic contract does not authenticate a real source",
            "session calendars and bar meaning are never inferred from date labels",
        ],
    }


def _bool_value(value: Any) -> bool | None:
    if pd.isna(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "complete", "completed"}:
            return True
        if normalized in {"false", "0", "no", "incomplete", "partial"}:
            return False
    return None


def _json_scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value
