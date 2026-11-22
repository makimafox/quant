"""Native-grain quality and descriptive audits for optional macro and COT inputs."""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _finite(value: Any) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def _fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _portable_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return str(resolved)


def audit_historical_stationarity_search(path: Path | None) -> dict[str, Any]:
    """Adjust recorded sensitivities only within same-series/test/null families."""
    if path is None or not path.is_file():
        return {
            "status": "NOT_SUPPLIED",
            "path": _portable_path(path) if path else None,
            "families": [],
            "predictive_eligibility": "NOT_APPLICABLE_DIAGNOSTIC_ONLY",
        }
    required = {
        "series",
        "test",
        "deterministic",
        "role",
        "p_value",
        "p_value_relation",
        "null_hypothesis",
        "provenance_status",
    }
    frame = pd.read_csv(path)
    missing = sorted(required - set(frame.columns))
    result = {
        "status": "BLOCKED_INVALID_SCHEMA" if missing else "AUDITED",
        "path": _portable_path(path),
        "sha256": _fingerprint(path),
        "rows": int(len(frame)),
        "missing_required_columns": missing,
        "family_definition": "same transformed series, test, and exact null hypothesis; deterministic-term configurations are variants only when the null is unchanged",
        "predictive_eligibility": "NOT_APPLICABLE_DIAGNOSTIC_ONLY",
        "clock_status": "source timing and provenance are unverified; these archived diagnostics are not predictor evidence",
        "p_value_bound_policy": "less-than bounds use the reported upper bound; greater-than bounds use 1.0 conservatively; approximate values use the recorded value",
        "families": [],
    }
    if missing:
        return result
    for (series, test_name, null_hypothesis), group in frame.groupby(
        ["series", "test", "null_hypothesis"], dropna=False, sort=True
    ):
        hypotheses = []
        for index, row in group.iterrows():
            raw = _finite(row["p_value"])
            relation = str(row["p_value_relation"])
            if raw is not None and not 0 <= raw <= 1:
                raw = None
            adjustment_input = (
                1.0 if raw is None or "greater than" in relation.lower() else raw
            )
            hypotheses.append(
                {
                    "source_row": int(index),
                    "series": str(series),
                    "test": str(test_name),
                    "deterministic": str(row["deterministic"]),
                    "role": str(row["role"]),
                    "null_hypothesis": str(row["null_hypothesis"]),
                    "provenance_status": str(row["provenance_status"]),
                    "raw_reported_p_value": raw,
                    "p_value_relation": relation,
                    "adjustment_input_p_value": adjustment_input,
                    "holm_adjusted_p_value": None,
                }
            )
        order = sorted(
            range(len(hypotheses)),
            key=lambda i: hypotheses[i]["adjustment_input_p_value"],
        )
        running = 0.0
        family_size = len(order)
        for rank, position in enumerate(order):
            running = max(
                running,
                (family_size - rank) * hypotheses[position]["adjustment_input_p_value"],
            )
            hypotheses[position]["holm_adjusted_p_value"] = min(1.0, running)
        families = result["families"]
        families.append(
            {
                "family_id": f"{series}::{test_name}::{null_hypothesis}",
                "series": str(series),
                "test": str(test_name),
                "null_hypothesis": str(null_hypothesis),
                "adjustment": "Holm-Bonferroni",
                "hypothesis_count": family_size,
                "unavailable_or_conservative_p_values_counted_as_one": sum(
                    item["adjustment_input_p_value"] == 1.0 for item in hypotheses
                ),
                "hypotheses": hypotheses,
                "limitations": [
                    "correction covers only deterministic-term variants in this archived same-series/test family",
                    "does not cover prior adaptive exploration or unrelated notebook/manual tests",
                ],
            }
        )
    return result


def audit_fred_vintage_snapshots(path: Path | None) -> dict[str, Any]:
    """Validate FRED date-level vintage snapshots without treating them as PIT clocks."""
    if path is None:
        return {
            "status": "NOT_SUPPLIED",
            "path": None,
            "predictive_eligibility": "BLOCKED",
            "reason": "no FRED vintage snapshot file supplied",
        }
    required = [
        "date",
        "value",
        "symbol",
        "source",
        "vintage_date",
        "vintage_id",
        "realtime_start",
        "realtime_end",
        "availability_status",
        "ingested_at",
    ]
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [column for column in required if column not in frame]
    result: dict[str, Any] = {
        "path": _portable_path(path),
        "sha256": _fingerprint(path),
        "required_columns": required,
        "missing_required_columns": missing,
        "rows": int(len(frame)),
        "predictive_eligibility": "BLOCKED",
        "availability_status": "date-level vintage snapshot; intraday publication/availability is not established",
        "published_at": None,
        "available_at": None,
    }
    if missing:
        return result | {
            "status": "BLOCKED_INVALID_SCHEMA",
            "reason": "required vintage fields are missing",
        }
    observation_date = pd.to_datetime(frame["date"], errors="coerce")
    vintage_date = pd.to_datetime(frame["vintage_date"], errors="coerce")
    realtime_start = pd.to_datetime(frame["realtime_start"], errors="coerce")
    realtime_end = pd.to_datetime(frame["realtime_end"], errors="coerce")
    date_format_valid = {
        column: frame[column].str.fullmatch(r"\d{4}-\d{2}-\d{2}").fillna(False)
        for column in ("date", "vintage_date", "realtime_start", "realtime_end")
    }
    source_missing_value = frame["value"].isin([".", ""])
    numeric_value = pd.to_numeric(
        frame["value"].mask(source_missing_value), errors="coerce"
    )
    open_ended_realtime = frame["realtime_end"].eq("9999-12-31")
    realtime_end_valid = realtime_end.notna() | open_ended_realtime
    interval_valid = (
        realtime_start.notna()
        & realtime_end_valid
        & date_format_valid["realtime_start"]
        & date_format_valid["realtime_end"]
        & (frame["realtime_start"] <= frame["realtime_end"])
    )
    snapshot_inside_interval = (
        interval_valid
        & frame["vintage_date"].ge(frame["realtime_start"])
        & frame["vintage_date"].le(frame["realtime_end"])
    )
    expected_status = frame["availability_status"].eq(
        "date_level_vintage_intraday_publication_unknown"
    )
    source_valid = frame["source"].eq("fred")
    expected_vintage_id = frame["symbol"] + ":" + frame["vintage_date"]
    vintage_id_valid = frame["vintage_id"].eq(expected_vintage_id)
    duplicate_keys = frame.duplicated(["symbol", "date", "vintage_date"], keep=False)
    revisions = pd.DataFrame(
        {"symbol": frame["symbol"], "date": frame["date"], "value": numeric_value}
    )
    distinct_values = revisions.groupby(["symbol", "date"], dropna=False)[
        "value"
    ].nunique(dropna=False)
    revised_observations = int(distinct_values.gt(1).sum())
    ingested = pd.to_datetime(frame["ingested_at"], errors="coerce", utc=True)
    result.update(
        {
            "status": "AUDITED" if len(frame) and not missing else "EMPTY",
            "series_ids": sorted(frame["symbol"].dropna().unique().tolist()),
            "vintage_dates": sorted(frame["vintage_date"].dropna().unique().tolist()),
            "invalid_observation_date_rows": int(observation_date.isna().sum()),
            "invalid_vintage_date_rows": int(vintage_date.isna().sum()),
            "invalid_iso_date_format_rows": {
                column: int((~valid).sum())
                for column, valid in date_format_valid.items()
            },
            "invalid_realtime_intervals": int((~interval_valid).sum()),
            "vintage_outside_realtime_interval_rows": int(
                (interval_valid & ~snapshot_inside_interval).sum()
            ),
            "unexpected_source_rows": int((~source_valid).sum()),
            "invalid_vintage_id_rows": int((~vintage_id_valid).sum()),
            "unexpected_availability_status_rows": int((~expected_status).sum()),
            "duplicate_series_observation_vintage_rows": int(duplicate_keys.sum()),
            "source_missing_value_rows": int(source_missing_value.sum()),
            "invalid_numeric_value_rows": int(
                (numeric_value.isna() & ~source_missing_value).sum()
            ),
            "invalid_ingested_at_rows": int(ingested.isna().sum()),
            "ingested_at_min": ingested.min().isoformat()
            if ingested.notna().any()
            else None,
            "ingested_at_max": ingested.max().isoformat()
            if ingested.notna().any()
            else None,
            "unique_ingested_at_values": int(ingested.nunique()),
            "observation_value_revised_across_supplied_snapshots": revised_observations,
            "realtime_period_interpretation": "FRED real-time date bounds describe date-level vintages; they do not supply the time of day when each value became available",
            "admission_decision": "BLOCKED: a date-level vintage is not an intraday available_at timestamp",
        }
    )
    if (
        result["invalid_observation_date_rows"]
        or result["invalid_vintage_date_rows"]
        or any(result["invalid_iso_date_format_rows"].values())
        or result["invalid_realtime_intervals"]
        or result["vintage_outside_realtime_interval_rows"]
        or result["unexpected_source_rows"]
        or result["invalid_vintage_id_rows"]
        or result["unexpected_availability_status_rows"]
        or result["duplicate_series_observation_vintage_rows"]
        or result["invalid_numeric_value_rows"]
        or result["invalid_ingested_at_rows"]
    ):
        result["status"] = "AUDITED_WITH_DATA_ISSUES"
    return result


def _frequency(dates: pd.Series) -> dict[str, Any]:
    ordered = pd.Series(
        pd.to_datetime(dates, errors="coerce").dropna().sort_values().unique()
    )
    gaps = ordered.diff().dropna().dt.total_seconds() / 86400
    median = _finite(gaps.median()) if len(gaps) else None
    if median is None:
        label = "undetermined"
    elif median >= 20:
        label = "monthly-like"
    elif median >= 5:
        label = "weekly-like"
    else:
        label = "daily-like"
    return {
        "inferred_label": label,
        "median_interval_days": median,
        "interval_counts_days": {
            str(k): int(v) for k, v in gaps.round().value_counts().sort_index().items()
        },
    }


def _date_audit(
    frame: pd.DataFrame, date_column: str, group_column: str, key_columns: list[str]
) -> dict[str, Any]:
    parsed = pd.to_datetime(frame[date_column], errors="coerce")
    order_violations = 0
    for _, group in frame.assign(_parsed_date=parsed).groupby(
        group_column, dropna=False, sort=False
    ):
        order_violations += int(
            (group["_parsed_date"].diff().dropna() < pd.Timedelta(0)).sum()
        )
    valid = parsed.dropna()
    return {
        "rows": int(len(frame)),
        "invalid_date_rows": int(parsed.isna().sum()),
        "duplicate_key_rows": int(frame.duplicated(key_columns, keep=False).sum()),
        "out_of_order_transitions": order_violations,
        "date_min": str(valid.min().date()) if len(valid) else None,
        "date_max": str(valid.max().date()) if len(valid) else None,
        "missing_by_column": {str(k): int(v) for k, v in frame.isna().sum().items()},
        "frequency_by_group": {
            str(key): _frequency(group[date_column])
            for key, group in frame.assign(_parsed_date=parsed).groupby(
                group_column, sort=True
            )
            if pd.to_datetime(group[date_column], errors="coerce").notna().any()
        },
        "timestamp_semantics": "Date-only observation/reference labels; no time of day, timezone, release timestamp, or point-in-time availability is inferred.",
    }


def _save_distribution(
    values: pd.Series, path: Path, filename: str, title: str, xlabel: str
) -> bool:
    clean = pd.to_numeric(values, errors="coerce").dropna()
    if len(clean) < 2:
        return False
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(clean, bins=min(50, max(10, int(np.sqrt(len(clean))))), alpha=0.8)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Observation count")
    fig.tight_layout()
    try:
        fig.savefig(path / filename, dpi=140)
        return True
    except Exception:
        return False
    finally:
        plt.close(fig)


def _summary(values: pd.Series) -> dict[str, Any]:
    values = pd.to_numeric(values, errors="coerce").dropna()
    return {
        "n": int(len(values)),
        "mean": _finite(values.mean()),
        "std": _finite(values.std()),
        "min": _finite(values.min()),
        "median": _finite(values.median()),
        "max": _finite(values.max()),
        "skew": _finite(values.skew()),
        "excess_kurtosis": _finite(values.kurtosis()),
    }


def _audit_macro(
    path: Path, run_dir: Path
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    list[str],
    list[dict[str, str]],
    list[dict[str, Any]],
]:
    frame = pd.read_csv(path)
    required = [
        "obs_date",
        "series_id",
        "value",
        "value_status",
        "source",
        "source_obs_date",
    ]
    absent = [column for column in required if column not in frame]
    audit = {
        "path": str(path),
        "sha256": _fingerprint(path),
        "required_columns": required,
        "missing_required_columns": absent,
        "schema_valid": not absent,
    }
    if absent:
        return (
            audit,
            {},
            [],
            [
                {
                    "analysis": "macro_descriptives",
                    "reason": f"missing columns: {absent}",
                }
            ],
            [],
        )
    audit |= _date_audit(frame, "obs_date", "series_id", ["series_id", "obs_date"])
    audit["source_identifiers"] = sorted(
        frame["source"].dropna().astype(str).unique().tolist()
    )
    audit["series_ids"] = sorted(
        frame["series_id"].dropna().astype(str).unique().tolist()
    )
    numeric_value = pd.to_numeric(frame["value"], errors="coerce")
    audit["value_status_consistent"] = bool(
        frame["value"].isna().eq(frame["value_status"].eq("source_missing")).all()
    )
    audit["non_numeric_nonmissing_values"] = int(
        (frame["value"].notna() & numeric_value.isna()).sum()
    )
    audit["source_date_matches_observation_date"] = bool(
        pd.to_datetime(frame["obs_date"], errors="coerce")
        .eq(pd.to_datetime(frame["source_obs_date"], errors="coerce"))
        .all()
    )
    summaries: dict[str, Any] = {}
    figures: list[str] = []
    skipped: list[dict[str, str]] = []
    for series_id, group in frame.groupby("series_id", sort=True):
        group = group.assign(
            _date=pd.to_datetime(group["obs_date"], errors="coerce"),
            _value=pd.to_numeric(group["value"], errors="coerce"),
        ).sort_values("_date")
        valid = group.dropna(subset=["_date", "_value"])
        # Difference on the native grid: do not remove source-null rows before differencing.
        changes = group["_value"].diff().dropna()
        units = {"DFII10": "percent", "DFF": "percent", "CPIAUCSL": "index points"}.get(
            str(series_id), "source units not mapped"
        )
        summaries[str(series_id)] = {
            "n_rows": int(len(group)),
            "source_missing_values": int(group["value"].isna().sum()),
            "level": _summary(valid["_value"]),
            "first_difference": _summary(changes),
            "frequency": _frequency(group["_date"]),
            "units": units,
        }
        filename = (
            "macro_"
            + re.sub(r"[^A-Za-z0-9]+", "_", str(series_id)).strip("_").lower()
            + "_distribution.png"
        )
        if _save_distribution(
            valid["_value"],
            run_dir,
            filename,
            f"{series_id} native observation distribution",
            "Value (source units)",
        ):
            figures.append(filename)
        else:
            skipped.append(
                {
                    "analysis": filename,
                    "reason": "fewer than two valid numeric observations or figure save failed; run continues and this diagnostic is omitted",
                }
            )
    macro_candidates = {
        "DFII10": {
            "feature": "DFII10_change",
            "formula": "DFII10[t] - DFII10[t-1]",
            "input_columns": ["series_id", "value", "obs_date"],
            "window": "adjacent native weekday observations",
            "source_frequency": "daily-like",
            "rationale": "Real-yield changes are an economically motivated rates hypothesis.",
            "eligibility": "BLOCKED: release time, historical vintage, and availability are absent",
            "oos_evidence": None,
        },
        "DFF": {
            "feature": "DFF_change",
            "formula": "DFF[t] - DFF[t-1]",
            "input_columns": ["series_id", "value", "obs_date"],
            "window": "adjacent native calendar observations",
            "source_frequency": "daily-like",
            "rationale": "Policy-rate changes are a candidate macro state variable.",
            "eligibility": "BLOCKED: release time, historical vintage, and availability are absent",
            "oos_evidence": None,
        },
        "CPIAUCSL": {
            "feature": "CPIAUCSL_pct_change",
            "formula": "CPI[t] / CPI[t-1] - 1",
            "input_columns": ["series_id", "value", "obs_date"],
            "window": "adjacent monthly observations",
            "source_frequency": "monthly-like",
            "rationale": "Monthly inflation change is a candidate macro state variable.",
            "eligibility": "BLOCKED: publication timestamps/vintages are absent; reference month is not release time",
            "oos_evidence": None,
        },
    }
    available_series = set(frame["series_id"].dropna().astype(str))
    blocked = [
        candidate
        for series_id, candidate in macro_candidates.items()
        if series_id in available_series
    ]
    return audit, summaries, figures, skipped, blocked


def _audit_cot(
    path: Path, run_dir: Path
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    list[str],
    list[dict[str, str]],
    list[dict[str, Any]],
]:
    frame = pd.read_csv(path)
    required = [
        "report_date",
        "commodity",
        "market_name",
        "open_interest",
        "net_speculative_position",
        "noncomm_long",
        "noncomm_short",
        "source",
    ]
    absent = [column for column in required if column not in frame]
    audit = {
        "path": str(path),
        "sha256": _fingerprint(path),
        "required_columns": required,
        "missing_required_columns": absent,
        "schema_valid": not absent,
    }
    if absent:
        return (
            audit,
            {},
            [],
            [{"analysis": "cot_descriptives", "reason": f"missing columns: {absent}"}],
            [],
        )
    audit |= _date_audit(
        frame, "report_date", "commodity", ["commodity", "report_date"]
    )
    audit["source_identifiers"] = sorted(
        frame["source"].dropna().astype(str).unique().tolist()
    )
    audit["commodities"] = sorted(
        frame["commodity"].dropna().astype(str).unique().tolist()
    )
    numeric = [
        column
        for column in frame.columns
        if column
        in {
            "open_interest",
            "net_speculative_position",
            "noncomm_long",
            "noncomm_short",
            "noncomm_spread",
            "comm_long",
            "comm_short",
            "reportable_long",
            "reportable_short",
            "nonreportable_long",
            "nonreportable_short",
        }
    ]
    values = frame[numeric].apply(pd.to_numeric, errors="coerce")
    audit["non_numeric_nonmissing_cells"] = {
        column: int((frame[column].notna() & values[column].isna()).sum())
        for column in numeric
    }
    audit["missing_numeric_cells"] = {
        column: int(frame[column].isna().sum()) for column in numeric
    }
    contract_counts = [
        column for column in numeric if column != "net_speculative_position"
    ]
    audit["negative_contract_count_cells"] = {
        column: int(values[column].lt(0).sum()) for column in contract_counts
    }
    audit["net_position_identity_valid"] = bool(
        (
            values["net_speculative_position"]
            == values["noncomm_long"] - values["noncomm_short"]
        ).all()
    )
    if {"reportable_long", "nonreportable_long"}.issubset(values.columns):
        audit["open_interest_long_identity_valid"] = bool(
            (
                values["open_interest"]
                == values["reportable_long"] + values["nonreportable_long"]
            ).all()
        )
    summaries: dict[str, Any] = {}
    figures: list[str] = []
    skipped: list[dict[str, str]] = []
    for commodity, group in frame.groupby("commodity", sort=True):
        summaries[str(commodity)] = {
            column: _summary(group[column])
            for column in ("open_interest", "net_speculative_position")
            if column in group
        }
        if "net_speculative_position" in group:
            filename = (
                "cot_"
                + re.sub(r"[^A-Za-z0-9]+", "_", str(commodity)).strip("_").lower()
                + "_net_position_distribution.png"
            )
            if _save_distribution(
                group["net_speculative_position"],
                run_dir,
                filename,
                f"{commodity} weekly net positioning distribution",
                "Net contracts",
            ):
                figures.append(filename)
            else:
                skipped.append(
                    {
                        "analysis": filename,
                        "reason": "fewer than two valid numeric observations",
                    }
                )
    cot_candidates = [
        {
            "feature": "COT_net_position_change",
            "formula": "net_speculative_position[t] - net_speculative_position[t-1]",
            "input_columns": ["net_speculative_position", "report_date"],
            "window": "adjacent weekly reports",
            "source_frequency": "weekly-like",
            "rationale": "Position changes may proxy speculative positioning changes.",
            "eligibility": "BLOCKED: historical CFTC release timestamps and availability are absent",
            "oos_evidence": None,
        },
        {
            "feature": "COT_net_position_share",
            "formula": "net_speculative_position / open_interest",
            "input_columns": [
                "net_speculative_position",
                "open_interest",
                "report_date",
            ],
            "window": "weekly report",
            "source_frequency": "weekly-like",
            "rationale": "Denominator-normalized positioning may improve comparability over time.",
            "eligibility": "BLOCKED: historical CFTC release timestamps and availability are absent",
            "oos_evidence": None,
        },
    ]
    blocked = (
        cot_candidates if "GOLD" in set(frame["commodity"].dropna().astype(str)) else []
    )
    return audit, summaries, figures, skipped, blocked


def audit_supplemental_inputs(
    macro_path: Path | None, cot_path: Path | None, run_dir: Path
) -> dict[str, Any]:
    """Audit native macro/COT tables and return non-PIT descriptive outputs."""
    result: dict[str, Any] = {
        "datasets": {},
        "descriptives": {},
        "figures": [],
        "skipped_analyses": [],
        "blocked_feature_hypotheses": [],
    }
    for name, path, auditor in (
        ("macro", macro_path, _audit_macro),
        ("cot", cot_path, _audit_cot),
    ):
        if path is None:
            result["skipped_analyses"].append(
                {"analysis": f"{name}_native_audit", "reason": "no input path supplied"}
            )
            continue
        audit, summaries, figures, skipped, blocked = auditor(Path(path), run_dir)
        result["datasets"][name] = audit
        result["descriptives"][name] = summaries
        result["figures"].extend(figures)
        result["skipped_analyses"].extend(skipped)
        result["blocked_feature_hypotheses"].extend(blocked)
        result["skipped_analyses"].append(
            {
                "analysis": f"{name}_predictive_screen",
                "reason": "native observations audited descriptively; point-in-time availability is not established",
            }
        )
    result["figures"] = sorted(set(result["figures"]))
    return result
