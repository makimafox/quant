"""Cross-source capability inventory and fail-closed PIT market joins.

This module inventories what is physically present without upgrading provider
labels into authenticated claims. Verified-mode joins require evidence-backed
identity and explicit availability clocks; date labels and panel carry fields
are never used as substitutes.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from quant.eda.acquisition.contracts import (
    EvidenceClaim,
    EvidenceStatus,
    SessionSchedule,
    audit_session_gaps,
    evidence_artifact_status,
)
from quant.eda.provenance_contract import strict_utc_series


CAPABILITY_SCHEMA_VERSION = "1.0.0"

_MARKET_ASSETS = {
    "XAUUSD": "gold",
    "XAGUSD": "silver",
    "DX-Y.NYB": "DXY",
    "^GSPC": "equity_index",
    "^VIX": "VIX",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_source_capability_matrix(repo_root: str | Path) -> dict[str, Any]:
    """Inventory source coverage and missing PIT evidence from local files only."""
    root = Path(repo_root).resolve()
    clean = root / "src/quant/data/cleaned"
    required_market = clean / "cleaned_market_prices.csv"
    if not required_market.is_file():
        raise FileNotFoundError(f"market dataset is missing: {required_market}")
    market = pd.read_csv(required_market)
    for col in ("trade_date", "symbol", "open", "high", "low", "close", "source"):
        if col not in market:
            raise ValueError(f"market dataset missing required field: {col}")
    if market.duplicated(["symbol", "trade_date"]).any():
        raise ValueError("market dataset contains duplicate symbol/trade_date keys")

    records: list[dict[str, Any]] = []
    for symbol, asset in _MARKET_ASSETS.items():
        group = market.loc[market["symbol"].astype(str).eq(symbol)]
        records.append(_market_record(group, symbol, asset, required_market))

    macro_path = clean / "cleaned_macro_indicators.csv"
    if macro_path.is_file():
        macro = pd.read_csv(macro_path)
        for col in ("obs_date", "series_id", "value", "source"):
            if col not in macro:
                raise ValueError(f"macro dataset missing required field: {col}")
        for series, group in macro.groupby("series_id", sort=True):
            records.append(
                _dated_record(
                    group,
                    str(series),
                    "macro",
                    "obs_date",
                    macro_path,
                    required_clocks=("published_at", "available_at", "vintage_id"),
                    blockers=(
                        "release/publication clock absent",
                        "historical vintage/revision history absent",
                    ),
                )
            )
    else:
        records.append(_missing_record("macro", macro_path))

    cot_path = clean / "cleaned_cot_positioning.csv"
    if cot_path.is_file():
        cot = pd.read_csv(cot_path)
        for col in ("report_date", "commodity", "source"):
            if col not in cot:
                raise ValueError(f"COT dataset missing required field: {col}")
        for series, group in cot.groupby("commodity", sort=True):
            records.append(
                _dated_record(
                    group,
                    str(series),
                    "cot",
                    "report_date",
                    cot_path,
                    required_clocks=("published_at", "available_at", "revised_at"),
                    blockers=(
                        "report date is a reference period, not a publication clock",
                        "CFTC publication/revision history absent",
                    ),
                )
            )
    else:
        records.append(_missing_record("cot", cot_path))

    for record in records:
        record["predictive_eligibility"] = "BLOCKED"
        record["trust_class"] = (
            "UNVERIFIED_EXPLORATORY_REAL"
            if record["file_status"] == "PRESENT"
            else "UNAVAILABLE"
        )
    return {
        "schema_version": CAPABILITY_SCHEMA_VERSION,
        "classification": "UNVERIFIED_EXPLORATORY_REAL",
        "verified_pit_data_status": "BLOCKED",
        "predictive_eligibility": "BLOCKED",
        "sources": records,
        "policy": "Local source labels, row hashes, date alignment, ingestion timestamps and panel carry metadata do not authenticate identity, completed bars, availability, revisions, session compatibility or rights.",
    }


def _market_record(
    group: pd.DataFrame, symbol: str, asset: str, path: Path
) -> dict[str, Any]:
    fields = list(group.columns)
    available = [
        field
        for field in (
            "available_at",
            "published_at",
            "completed_at",
            "bar_start_time",
            "bar_end_time",
        )
        if field in fields
    ]
    dates = group["trade_date"].astype(str) if len(group) else pd.Series(dtype=str)
    date_gaps = {
        "observed_nonconsecutive_calendar_label_steps": None,
        "interpretation": "UNKNOWN_WITHOUT_AUTHENTICATED_SESSION_SCHEDULE",
    }
    if len(dates):
        parsed_dates = pd.to_datetime(
            dates, format="%Y-%m-%d", errors="coerce"
        ).sort_values()
        if not parsed_dates.isna().any():
            date_gaps["observed_nonconsecutive_calendar_label_steps"] = int(
                parsed_dates.diff().dropna().gt(pd.Timedelta(days=1)).sum()
            )
    raw_names = {
        "XAUUSD": "XAUUSD_raw.csv",
        "XAGUSD": "XAGUSD_raw.csv",
        "DX-Y.NYB": "DX-Y_NYB_raw.csv",
        "^GSPC": "GSPC_raw.csv",
        "^VIX": "VIX_raw.csv",
    }
    raw_path = path.parents[1] / "raw" / raw_names[symbol]
    raw_info: dict[str, Any] = {"status": "UNAVAILABLE"}
    if raw_path.is_file():
        raw = pd.read_csv(raw_path)
        raw_info = {
            "status": "PRESENT",
            "path": raw_path.relative_to(Path.cwd()).as_posix()
            if raw_path.is_relative_to(Path.cwd())
            else str(raw_path),
            "rows": int(len(raw)),
            "fields": list(raw.columns),
            "provider_labels": {
                name: sorted(raw[name].dropna().astype(str).unique().tolist())[:20]
                for name in (
                    "source",
                    "provider_symbol",
                    "source_exchange",
                    "source_interval",
                )
                if name in raw.columns
            },
            "timestamp_fields": [
                name
                for name in (
                    "timestamp",
                    "timestamp_utc",
                    "provider_timestamp_raw",
                    "ingested_at",
                )
                if name in raw.columns
            ],
            "timestamp_semantics": "field presence/values observed; event, finalization, publication and availability meanings are unverified",
            "sha256": _sha256(raw_path),
            "bytes": raw_path.stat().st_size,
        }
    missing = [
        "authenticated_provider_feed_id",
        "instrument_specification",
        "session_calendar",
        "completed_at",
        "published_at",
        "available_at",
        "revision_policy",
        "license_evidence",
    ]
    if available:
        missing = [
            name for name in missing if name not in available and name not in fields
        ]
    return {
        "asset_class": asset,
        "source_id": symbol,
        "provider_label": _first(group, "source"),
        "provider_symbol_label": _first(group, "provider_symbol"),
        "file_status": "PRESENT",
        "path": path.relative_to(Path.cwd()).as_posix()
        if path.is_relative_to(Path.cwd())
        else str(path),
        "sha256": _sha256(path),
        "rows": int(len(group)),
        "coverage": {
            "first_date_label": min(dates) if len(dates) else None,
            "last_date_label": max(dates) if len(dates) else None,
        },
        "fields": fields,
        "observed_clock_fields": available
        + (["ingested_at"] if "ingested_at" in fields else []),
        "raw_source": raw_info,
        "ohlc_fields_present": all(
            field in fields for field in ("open", "high", "low", "close")
        ),
        "volume_field_present": "volume" in fields,
        "observed_label_gap_diagnostics": date_gaps,
        "event_or_session_clock_status": "UNKNOWN_DATE_LABELS_ONLY",
        "missing_evidence": missing
        + [
            "authenticated provider/product/venue evidence",
            "rights/redistribution evidence",
        ],
        "cross_asset_alignment": "BLOCKED_UNKNOWN_SESSION_AND_AVAILABILITY",
        "status": "BLOCKED",
    }


def _dated_record(
    group: pd.DataFrame,
    source_id: str,
    asset: str,
    date_col: str,
    path: Path,
    *,
    required_clocks: Sequence[str],
    blockers: Sequence[str],
) -> dict[str, Any]:
    labels = group[date_col].astype(str)
    missing = [field for field in required_clocks if field not in group.columns]
    return {
        "asset_class": asset,
        "source_id": source_id,
        "provider_label": _first(group, "source"),
        "file_status": "PRESENT",
        "path": path.relative_to(Path.cwd()).as_posix()
        if path.is_relative_to(Path.cwd())
        else str(path),
        "sha256": _sha256(path),
        "rows": int(len(group)),
        "coverage": {
            "first_date_label": str(labels.min()) if len(labels) else None,
            "last_date_label": str(labels.max()) if len(labels) else None,
        },
        "fields": list(group.columns),
        "observed_clock_fields": [c for c in (date_col, "ingested_at") if c in group],
        "event_or_session_clock_status": "UNKNOWN_DATE_LABELS_ONLY",
        "missing_evidence": [f"required_clock_missing:{field}" for field in missing]
        + list(blockers)
        + ["license/redistribution evidence absent"],
        "cross_asset_alignment": "BLOCKED_UNKNOWN_AVAILABILITY",
        "status": "BLOCKED",
    }


def _missing_record(asset: str, path: Path) -> dict[str, Any]:
    return {
        "asset_class": asset,
        "source_id": None,
        "file_status": "MISSING",
        "path": str(path),
        "rows": 0,
        "coverage": None,
        "missing_evidence": ["source file absent"],
        "status": "FAIL",
    }


def _first(frame: pd.DataFrame, field: str) -> str | None:
    if field not in frame or frame.empty:
        return None
    values = frame[field].dropna().astype(str).unique()
    return str(values[0]) if len(values) == 1 else "MIXED"


def join_pit_market_observations(
    decisions: pd.DataFrame,
    observations: pd.DataFrame,
    *,
    decision_time: str,
    available_at: str,
    value_columns: Sequence[str],
    decision_id: str,
    observation_key: Sequence[str],
    evidence_claims: dict[str, EvidenceClaim] | None,
    max_age: str | pd.Timedelta,
    latency: str | pd.Timedelta = "0s",
    verified_mode: bool = True,
    output_prefix: str = "source",
    decision_session: str | None = None,
    observation_session: str | None = None,
    session_schedule: SessionSchedule | None = None,
) -> pd.DataFrame:
    """As-of join only observations known by decision time, with explicit status.

    Missing/naive clocks, duplicate keys, contradictory clock ordering or bad
    input ordering are FAIL. Verified-mode source evidence requires structured
    claims whose local artifact bytes match their recorded SHA-256; labels and
    caller-supplied status strings cannot authorize a join. A match must satisfy available_at + latency <= decision_time and
    decision_time - (available_at + latency) <= max_age.
    """
    if decision_time not in decisions or decision_id not in decisions:
        raise ValueError(
            "decision table must contain explicit decision_time and decision_id"
        )
    required = {available_at, *value_columns, *observation_key}
    missing = sorted(required - set(observations.columns))
    if missing:
        raise ValueError(f"observations missing required fields: {missing}")
    if verified_mode:
        if "bar_start_time" not in observations or "completed_at" not in observations:
            raise ValueError(
                "verified joins require explicit bar_start_time and completed_at clocks"
            )
        if "is_complete" not in observations:
            raise ValueError("verified joins require explicit is_complete status")
        source_fields = [
            name for name in ("source_id", "feed_id", "source") if name in observations
        ]
        if not source_fields:
            raise ValueError("verified joins require observed source/feed identity")
        identity_field = source_fields[0]
        identity_values = observations[identity_field].dropna().astype(str).unique()
        if observations[identity_field].isna().any() or len(identity_values) != 1:
            raise ValueError(
                "verified joins reject missing or mixed source/feed identities"
            )
        for semantic_field in (
            "instrument",
            "instrument_id",
            "symbol",
            "provider_symbol",
            "source_exchange",
            "source_interval",
            "price_basis",
        ):
            if semantic_field in observations:
                values = observations[semantic_field].dropna().astype(str).unique()
                if observations[semantic_field].isna().any() or len(values) != 1:
                    raise ValueError(
                        f"verified joins reject missing or mixed {semantic_field} semantics"
                    )
        malformed_completion = observations["is_complete"].map(
            lambda value: not (isinstance(value, (bool, np.bool_)) or pd.isna(value))
        )
        if malformed_completion.any():
            raise ValueError("is_complete values must be boolean or missing")
    if decisions[decision_id].duplicated().any():
        raise ValueError("decision_id values must be unique")
    if observations.duplicated(list(observation_key)).any():
        raise ValueError("duplicate observation keys")
    try:
        max_age_delta, latency_delta = pd.Timedelta(max_age), pd.Timedelta(latency)
    except (TypeError, ValueError) as exc:
        raise ValueError("max_age and latency must be valid timedeltas") from exc
    if max_age_delta < pd.Timedelta(0) or latency_delta < pd.Timedelta(0):
        raise ValueError("max_age and latency must be nonnegative")
    dclock = strict_utc_series(
        decisions[decision_time].reset_index(drop=True), decision_time
    )
    aclock = strict_utc_series(
        observations[available_at].reset_index(drop=True), available_at
    )
    if dclock.empty or dclock.isna().any() or aclock.empty or aclock.isna().any():
        raise ValueError(
            "decision and availability clocks must be present, explicit timezone-aware timestamps"
        )
    if not aclock.is_monotonic_increasing:
        raise ValueError("availability clocks must be monotonic in source record order")
    if (decision_session is None) != (observation_session is None):
        raise ValueError(
            "decision_session and observation_session must be supplied together"
        )
    if decision_session is not None and (
        decision_session not in decisions or observation_session not in observations
    ):
        raise ValueError("declared session fields must exist in both inputs")
    for final_col, start_col in (
        ("completed_at", "bar_start_time"),
        ("bar_end_time", "bar_start_time"),
    ):
        if final_col in observations and start_col in observations:
            start = strict_utc_series(
                observations[start_col].reset_index(drop=True), start_col
            )
            end = strict_utc_series(
                observations[final_col].reset_index(drop=True), final_col
            )
            if start.isna().any() or end.isna().any() or (end < start).any():
                raise ValueError(
                    f"contradictory or invalid {final_col}/{start_col} clocks"
                )
            if (aclock < end).any():
                raise ValueError("available_at cannot precede bar completion/end")
    schedule_audit = {"status": "BLOCKED_NO_EXPLICIT_SCHEDULE", "gaps": []}
    if session_schedule is not None:
        schedule_audit = audit_session_gaps(
            observations["bar_start_time"].tolist(),
            session_schedule,
            collection_start=session_schedule.coverage_start,
            collection_end=session_schedule.coverage_end,
        )
        if session_schedule.evidence.value != session_schedule.calendar_id:
            schedule_audit = {"status": "SCHEDULE_CONTRACT_CONFLICT", "gaps": []}
    for column in value_columns:
        numeric = pd.to_numeric(observations[column], errors="coerce")
        if (observations[column].notna() & numeric.isna()).any() or np.isinf(
            numeric.dropna().to_numpy(dtype=float)
        ).any():
            raise ValueError(
                f"{column} must contain only finite numeric values or missing values"
            )
    required_evidence = (
        "source_identity",
        "instrument_id",
        "clock_semantics",
        "session_calendar",
        "rights",
    )
    evidence_problems = []
    for name in required_evidence:
        claim = (evidence_claims or {}).get(name)
        if not isinstance(claim, EvidenceClaim):
            evidence_problems.append(f"missing:{name}")
        elif evidence_artifact_status(claim) is not EvidenceStatus.VERIFIED:
            evidence_problems.append(f"unverified_or_conflicted:{name}")
    if verified_mode and not evidence_problems and evidence_claims is not None:
        instrument_claim = evidence_claims["instrument_id"]
        for field in observation_key:
            if field.lower() in {"instrument", "instrument_id", "symbol"}:
                observed = set(observations[field].dropna().astype(str))
                if observed != {str(instrument_claim.value)}:
                    evidence_problems.append(
                        "instrument_identity_conflicts_with_observations"
                    )
    out = decisions.copy()
    matched: list[pd.Series | None] = []
    effective_available = aclock + latency_delta
    order = sorted(
        range(len(observations)), key=lambda i: (effective_available.iloc[i], i)
    )
    for i, decision in enumerate(dclock):
        eligible = [j for j in order if effective_available.iloc[j] <= decision]
        matched.append(observations.iloc[eligible[-1]] if eligible else None)
    for col in value_columns:
        out[f"{output_prefix}__{col}"] = [
            None if row is None else row[col] for row in matched
        ]
    matched_at = [
        None if row is None else pd.Timestamp(row[available_at]) for row in matched
    ]
    out[f"{output_prefix}__available_at"] = [
        None if value is None else value.isoformat() for value in matched_at
    ]
    out[f"{output_prefix}__session_gap_status"] = schedule_audit.get("status")
    statuses, reasons = [], []
    for i, value in enumerate(matched_at):
        if not verified_mode:
            statuses.append("BLOCKED")
            reasons.append(
                "verified_mode_disabled; exploratory joins cannot be PIT-eligible"
            )
        elif evidence_problems:
            statuses.append("BLOCKED")
            reasons.append(
                "source_evidence_not_verified:" + ",".join(evidence_problems)
            )
        elif str(observations[identity_field].iloc[0]) != str(
            evidence_claims["source_identity"].value
        ):
            statuses.append("BLOCKED")
            reasons.append("source_identity_conflicts_with_observations")
        elif schedule_audit.get("status") != "NO_MISSING_SCHEDULED_BARS":
            statuses.append("BLOCKED")
            reasons.append("session_schedule_or_gap_audit_not_verified")
        elif matched[i] is not None and (
            pd.isna(matched[i].get("is_complete"))
            or not bool(matched[i].get("is_complete"))
        ):
            statuses.append("BLOCKED")
            reasons.append("bar_completion_status_unknown_or_nonfinal")
        elif matched[i] is not None and any(
            pd.isna(matched[i][col]) or not np.isfinite(float(matched[i][col]))
            for col in value_columns
        ):
            statuses.append("BLOCKED")
            reasons.append("matched_feature_value_missing_or_nonfinite")
        elif value is None:
            statuses.append("BLOCKED")
            reasons.append("no_observation_available_by_decision_time")
        elif dclock.iloc[i] - (value + latency_delta) > max_age_delta:
            statuses.append("BLOCKED")
            reasons.append("matched_observation_stale")
        elif decision_session is not None and str(
            decisions.iloc[i][decision_session]
        ) != str(matched[i][observation_session]):
            statuses.append("BLOCKED")
            reasons.append("session_mismatch")
        else:
            statuses.append("PASS")
            reasons.append(None)
    out[f"{output_prefix}__pit_status"] = statuses
    out[f"{output_prefix}__pit_reason"] = reasons
    return out
