"""Local-file financial EDA with causal candidate features and run-scoped artifacts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from io import BytesIO
import hashlib
from importlib.metadata import PackageNotFoundError, version as package_version
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any
import warnings as python_warnings

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "quant-eda-mplconfig"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from quant.eda.supplemental import (audit_fred_vintage_snapshots,
                                    audit_historical_stationarity_search, audit_supplemental_inputs)
from quant.eda.provenance_contract import audit_market_time_contract
from quant.eda.forward import (claim_one_time_unseal, forward_collection_status,
                               record_one_time_evaluation_outcome, verify_precommit_protocol)


RUN_ID_FORMAT = "%Y-%m-%d_%H-%M-%S"

# Row-level source labels retained for audit only; none are predictor inputs.
SOURCE_AUDIT_COLUMNS = {
    "source": "source_identity_observed",
    "provider_symbol": "provider_symbol_observed",
    "source_exchange": "source_exchange_observed",
    "source_interval": "source_interval_observed",
    "provider_timestamp_raw": "provider_timestamp_observed_raw",
    "source_timestamp_th": "source_timestamp_observed_raw",
    "timestamp_utc": "timestamp_utc_observed_raw",
    "ingested_at": "ingested_at_observed_raw",
}


PIT_SOURCE_CONTRACTS: dict[str, dict[str, Any]] = {
    "market": {
        "grain": "one instrument bar/observation; date labels alone do not identify a tradable close",
        "fields": {
            "instrument_key": {"column": "symbol", "required": True},
            "source_identity": {"column": "source", "required": True},
            "reference_label": {"column": "trade_date", "required": True, "meaning": "date label only"},
            "bar_open_time": {"column": "bar_open_time", "required": True},
            "bar_close_time": {"column": "bar_close_time", "required": True},
            "available_at": {"column": "available_at", "required": True},
            "is_complete": {"column": "is_complete", "required": True},
            "revision_id": {"column": "revision_id", "required": True},
            "unverified_source_timestamp": {"column": "source_timestamp_th", "required": False,
                                            "meaning": "observed field; not assumed to be open, close, publication, or availability time"},
            "ingested_at": {"column": "ingested_at", "required": False},
        },
        "admission_rule": "require explicit timezone-aware bar_close_time and available_at no later than decision_time, is_complete=true, plus stable instrument/source identity and revision policy",
    },
    "macro": {
        "grain": "one native economic series observation/reference period",
        "fields": {
            "series_key": {"column": "series_id", "required": True},
            "source_identity": {"column": "source", "required": True},
            "reference_period": {"column": "obs_date", "required": True, "meaning": "reference period, not publication time"},
            "published_at": {"column": "published_at", "required": True},
            "available_at": {"column": "available_at", "required": True},
            "vintage_id": {"column": "vintage_id", "required": True},
            "ingested_at": {"column": "ingested_at", "required": False},
        },
        "admission_rule": "require vintage-specific value with explicit timezone-aware publication/availability times not later than decision_time; observation period is not availability",
    },
    "cot": {
        "grain": "one market/reporting-period COT record and its vintage",
        "fields": {
            "market_key": {"column": "market_name", "required": True},
            "source_identity": {"column": "source", "required": True},
            "report_period": {"column": "report_date", "required": True, "meaning": "report reference date, not publication time"},
            "published_at": {"column": "published_at", "required": True},
            "available_at": {"column": "available_at", "required": True},
            "vintage_id": {"column": "vintage_id", "required": True},
            "ingested_at": {"column": "ingested_at", "required": False},
        },
        "admission_rule": "require report-vintage-specific value with explicit timezone-aware publication/availability times not later than decision_time; report date is not availability",
    },
}


@dataclass(frozen=True)
class EDAConfig:
    input_path: Path
    date_column: str = "trade_date"
    value_column: str = "close"
    asset_column: str | None = "symbol"
    asset: str | None = "XAUUSD"
    horizon: int = 1
    rolling_window: int = 20
    macro_input_path: Path | None = None
    cot_input_path: Path | None = None
    holdout_input_path: Path | None = None
    fred_vintages_input_path: Path | None = None


def _utc_run_start(run_start: datetime | None = None) -> datetime:
    value = run_start or datetime.now(timezone.utc)
    if value.tzinfo is None:
        raise ValueError("run_start must be timezone-aware")
    return value.astimezone(timezone.utc).replace(microsecond=0)


def _runtime_environment() -> dict[str, Any]:
    versions = {}
    for package in ("numpy", "pandas", "scipy", "matplotlib", "statsmodels",
                    "tvDatafeed", "yfinance", "requests"):
        try:
            versions[package] = package_version(package)
        except PackageNotFoundError:
            versions[package] = None
    return {"python": sys.version.split()[0], "packages": versions}


def _portable_path(path: Path | None) -> str | None:
    if path is None:
        return None
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(resolved)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _timing_schema_audit(dataset: str, path: Path | None) -> dict[str, Any]:
    contract = PIT_SOURCE_CONTRACTS[dataset]
    if path is None:
        return {"status": "NOT_SUPPLIED", "grain": contract["grain"], "fields": {},
                "missing_required_fields": [name for name, spec in contract["fields"].items() if spec["required"]],
                "admission_rule": contract["admission_rule"]}
    columns = set(pd.read_csv(path, nrows=0).columns)
    fields = {}
    missing = []
    for logical_name, spec in contract["fields"].items():
        present = spec["column"] in columns
        fields[logical_name] = {**spec, "present_in_input": present}
        if spec["required"] and not present:
            missing.append(logical_name)
    return {"status": "SCHEMA_FIELDS_PRESENT_CLOCKS_UNVERIFIED" if not missing else "BLOCKED_MISSING_REQUIRED_FIELDS",
            "path": _portable_path(path), "grain": contract["grain"], "fields": fields,
            "missing_required_fields": missing, "admission_rule": contract["admission_rule"]}


def _observed_clock_metadata(path: Path | None, date_label_column: str,
                             source_timestamp_column: str | None = None) -> dict[str, Any]:
    """Summarize timestamps present in a file without assigning source-time semantics."""
    if path is None:
        return {"date_label": {"status": "unknown", "column": date_label_column, "value": None},
                "source_timestamp": {"status": "unknown", "column": source_timestamp_column, "value": None},
                "ingested_at": {"status": "unknown", "column": "ingested_at", "value": None}}
    columns = set(pd.read_csv(path, nrows=0).columns)

    def summarize(column: str, kind: str) -> dict[str, Any]:
        if column not in columns:
            return {"status": "unknown", "column": column, "value": None,
                    "reason": "column absent from supplied file"}
        values = pd.read_csv(path, usecols=[column])[column].dropna().astype(str)
        values = values[values.str.strip().ne("")]
        if kind == "ingestion":
            parsed = pd.to_datetime(values, errors="coerce", utc=True)
            valid = parsed.dropna()
            return {"status": "observed_ingestion_metadata" if len(valid) else "unknown",
                    "column": column, "value": valid.iloc[0].isoformat() if len(valid) and valid.nunique() == 1 else None,
                    "minimum": valid.min().isoformat() if len(valid) else None,
                    "maximum": valid.max().isoformat() if len(valid) else None,
                    "unique_values": int(valid.nunique()), "valid_rows": int(len(valid)),
                    "invalid_rows": int(len(values) - len(valid)),
                    "interpretation": "pipeline ingestion metadata; not source publication, bar completion, or feature availability"}
        return {"status": "observed_date_label" if kind == "date_label" else "observed_timestamp_semantics_unverified",
                "column": column, "value": None, "minimum": values.min() if len(values) else None,
                "maximum": values.max() if len(values) else None, "non_null_rows": int(len(values)),
                "interpretation": ("date/reference label only; not asserted to be an event or availability time"
                                   if kind == "date_label" else
                                   "source timestamp field preserved as observed; provider meaning is not authenticated")}

    return {"date_label": summarize(date_label_column, "date_label"),
            "source_timestamp": summarize(source_timestamp_column, "source_timestamp") if source_timestamp_column else
                                {"status": "unknown", "column": None, "value": None},
            "ingested_at": summarize("ingested_at", "ingestion")}


def _strict_utc_series(values: pd.Series, field_name: str) -> pd.Series:
    """Parse timestamps only when every populated value explicitly carries a timezone."""
    parsed: list[pd.Timestamp | pd.NaT] = []
    for value in values:
        if pd.isna(value):
            parsed.append(pd.NaT)
            continue
        timestamp = pd.Timestamp(value)
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError(f"{field_name} must contain timezone-aware timestamps")
        parsed.append(timestamp.tz_convert("UTC"))
    return pd.Series(parsed, index=values.index, dtype="datetime64[ns, UTC]")


def pit_asof_join(decisions: pd.DataFrame, observations: pd.DataFrame, *,
                  decision_time_column: str, event_time_column: str,
                  available_at_column: str, key_columns: list[str],
                  value_columns: list[str], complete_column: str | None = None,
                  max_age: str | pd.Timedelta | None = None,
                  published_at_column: str | None = None,
                  ingested_at_column: str | None = None,
                  vintage_id_column: str | None = None) -> pd.DataFrame:
    """Attach latest source event/revision provably available by each decision time.

    Revision identity is ``key_columns + event_time_column``; the latest revision
    with every supplied knowledge clock at or before ``decision_time`` is used.
    For retrospective macro/COT data, supply publication, ingestion, and vintage
    columns: effective knowledge time is the maximum of available, published,
    and ingested timestamps. Records with unknown clocks,
    future event times, future availability, or a false/missing completion flag
    are ineligible. Naive timestamps fail closed rather than being assumed UTC.
    """
    required_decisions = [decision_time_column, *key_columns]
    clock_columns = [available_at_column, *[column for column in
                     (published_at_column, ingested_at_column) if column is not None]]
    required_observations = [event_time_column, *clock_columns, *key_columns, *value_columns]
    if vintage_id_column is not None:
        required_observations.append(vintage_id_column)
    if complete_column:
        required_observations.append(complete_column)
    missing_decisions = [column for column in required_decisions if column not in decisions]
    missing_observations = [column for column in required_observations if column not in observations]
    if missing_decisions or missing_observations:
        raise ValueError(f"missing PIT columns: decisions={missing_decisions}, observations={missing_observations}")
    if len(set(required_observations)) != len(required_observations):
        raise ValueError("PIT observation column names must be distinct")
    missing_flag_columns = [f"pit_value_missing_{column}" for column in value_columns]
    generated_columns = [*value_columns, *missing_flag_columns,
                         "pit_event_time", "pit_available_at", "pit_known_at", "pit_vintage_id",
                         "pit_age", "pit_status"]
    if len(set(generated_columns)) != len(generated_columns):
        raise ValueError("PIT output column names must be distinct")
    collisions = set(generated_columns) & set(decisions.columns)
    if collisions:
        raise ValueError(f"PIT output columns already exist in decisions: {sorted(collisions)}")

    left = decisions.copy().reset_index(drop=True)
    right = observations.copy().reset_index(drop=True)
    left["_pit_decision_utc"] = _strict_utc_series(left[decision_time_column], decision_time_column)
    right["_pit_event_utc"] = _strict_utc_series(right[event_time_column], event_time_column)
    parsed_clock_columns = {}
    for column in clock_columns:
        parsed_name = f"_pit_clock_{len(parsed_clock_columns)}_utc"
        right[parsed_name] = _strict_utc_series(right[column], column)
        parsed_clock_columns[column] = parsed_name
    right["_pit_available_utc"] = right[parsed_clock_columns[available_at_column]]
    right["_pit_known_utc"] = right[list(parsed_clock_columns.values())].max(axis=1)
    if complete_column:
        complete = right[complete_column].eq(True).fillna(False)
    else:
        complete = pd.Series(True, index=right.index)
    revision_key = [*key_columns, "_pit_event_utc", "_pit_known_utc"]
    if vintage_id_column is not None:
        vintage_valid = right[vintage_id_column].notna() & right[vintage_id_column].astype(str).str.strip().ne("")
    else:
        vintage_valid = pd.Series(True, index=right.index)
    every_clock_known = right[list(parsed_clock_columns.values())].notna().all(axis=1)
    known = right[revision_key].notna().all(axis=1) & every_clock_known & vintage_valid
    if right.loc[known].duplicated(revision_key, keep=False).any():
        raise ValueError("ambiguous duplicate PIT revision keys; resolve source duplicates first")
    age_limit = pd.Timedelta(max_age) if max_age is not None else None
    output = left.copy()
    result_columns = {column: [] for column in [*value_columns, *missing_flag_columns,
                                                  "pit_event_time", "pit_available_at", "pit_known_at",
                                                  "pit_vintage_id", "pit_age", "pit_status"]}
    for _, decision in left.iterrows():
        decision_time = decision["_pit_decision_utc"]
        candidates = right.loc[known & complete].copy()
        for key in key_columns:
            candidates = candidates.loc[candidates[key].eq(decision[key])]
        candidates = candidates.loc[(candidates["_pit_known_utc"] <= decision_time) &
                                    (candidates["_pit_event_utc"] <= decision_time)]
        if age_limit is not None:
            candidates = candidates.loc[(decision_time - candidates["_pit_event_utc"]) <= age_limit]
        if candidates.empty:
            selected = None
        else:
            # Resolve revisions independently for each event before choosing the newest event.
            candidates = candidates.sort_values(["_pit_event_utc", "_pit_known_utc"], kind="stable")
            candidates = candidates.drop_duplicates([*key_columns, "_pit_event_utc"], keep="last")
            selected = candidates.sort_values(["_pit_event_utc", "_pit_known_utc"], kind="stable").iloc[-1]
        if selected is None:
            for column in value_columns:
                result_columns[column].append(np.nan)
                result_columns[f"pit_value_missing_{column}"].append(True)
            result_columns["pit_event_time"].append(pd.NaT)
            result_columns["pit_available_at"].append(pd.NaT)
            result_columns["pit_known_at"].append(pd.NaT)
            result_columns["pit_vintage_id"].append(None)
            result_columns["pit_age"].append(pd.NaT)
            result_columns["pit_status"].append("no_eligible_observation")
        else:
            missing_values = []
            for column in value_columns:
                result_columns[column].append(selected[column])
                value_missing = bool(pd.isna(selected[column]))
                result_columns[f"pit_value_missing_{column}"].append(value_missing)
                missing_values.append(value_missing)
            result_columns["pit_event_time"].append(selected["_pit_event_utc"])
            result_columns["pit_available_at"].append(selected["_pit_available_utc"])
            result_columns["pit_known_at"].append(selected["_pit_known_utc"])
            result_columns["pit_vintage_id"].append(selected[vintage_id_column] if vintage_id_column else None)
            result_columns["pit_age"].append(decision_time - selected["_pit_event_utc"])
            result_columns["pit_status"].append("eligible_with_missing_values" if any(missing_values)
                                                else "eligible_as_of_decision")
    for column, values in result_columns.items():
        output[column] = values
    return output.drop(columns=["_pit_decision_utc"])


def _source_provenance(config: EDAConfig, quality: dict[str, Any], supplemental: dict[str, Any],
                       external_quality: dict[str, Any] | None,
                       fred_vintage_audit: dict[str, Any]) -> dict[str, Any]:
    """Describe observed file provenance without upgrading unknown clocks to facts."""
    unknown_clocks = {key: {"status": "unknown", "value": None} for key in
                      ("event_or_reference_time", "bar_open_time", "bar_close_time", "published_at",
                       "available_at", "ingested_at", "decision_time")}
    market_path = config.input_path
    timing_contracts = {"market": _timing_schema_audit("market", config.input_path),
                        "macro": _timing_schema_audit("macro", config.macro_input_path),
                        "cot": _timing_schema_audit("cot", config.cot_input_path),
                        "external_holdout": _timing_schema_audit("market", config.holdout_input_path)}
    market_clocks = dict(unknown_clocks)
    market_clock_metadata = _observed_clock_metadata(market_path, config.date_column,
                                                      "source_timestamp_th" if "source_timestamp_th" in quality.get("source_fields", []) else
                                                      "timestamp_utc" if "timestamp_utc" in quality.get("source_fields", []) else None)
    market_clocks["event_or_reference_time"] = market_clock_metadata["date_label"]
    market_clocks["source_timestamp"] = market_clock_metadata["source_timestamp"]
    market_clocks["ingested_at"] = market_clock_metadata["ingested_at"]
    market = {"dataset": "market", "path": _portable_path(market_path), "sha256": _sha256(market_path),
              "rows": quality.get("rows"), "date_min": quality.get("date_min"), "date_max": quality.get("date_max"),
              "source_identifier": config.asset or market_path.name, "grain": "selected asset native observations",
              "clocks": market_clocks, "observed_clock_metadata": market_clock_metadata, "source_status": "UNVERIFIED",
              "observed_provider_metadata": quality.get("observed_provider_metadata", {"status": "not_supplied", "fields": {}}),
              "timestamp_label_profile": quality.get("timestamp_label_profile", {"status": "NOT_SUPPLIED"}),
              "timing_schema": timing_contracts["market"],
              "revision_policy": "unknown; no source vintage or correction history supplied",
              "session_timezone_and_bar_completion": "unknown; timestamp normalization does not authenticate session or finalization",
              "provider_evidence": {"status": "context_only_not_feed_authentication",
                                    "evidence_reviewed_on": "2026-11-06",
                                    "references": [
                                        {"url": "https://www.tradingview.com/support/solutions/43000729030-trading-sessions/",
                                         "finding": "TradingView documents that session start/end times use a selected timezone, defaulting to the symbol exchange's IANA timezone when blank, and recommends IANA zones for DST-aware behavior."},
                                        {"url": "https://www.tradingview.com/support/solutions/43000476526-is-there-a-way-to-change-chart-timezone-or-clock-time-at-the-bottom-of-the-chart/",
                                         "finding": "TradingView chart display timezone can be changed in chart settings."},
                                        {"url": "https://www.tradingview.com/charting-library-docs/latest/api/interfaces/Datafeed.Bar/",
                                         "finding": "TradingView Charting Library documents daily bar time as a UTC trading-day label at 00:00 UTC; this describes that library interface, not the tvDatafeed response used here."}],
                                    "inference": "These materials establish that TradingView distinguishes session timezone, chart display timezone, and daily date labels; they do not establish the semantics, completion time, availability time, or revision history of the legacy tvDatafeed/OANDA rows. Keep all such fields unknown and predictive use blocked."},
              "descriptive_eligibility": "eligible for file-level and descriptive analysis",
              "predictive_eligibility": "BLOCKED", "blockers": ["feed identity/venue not authenticated",
                  "bar close/finalization and per-record available_at are unknown", "historical revisions are unknown"]}
    datasets: dict[str, Any] = {"market": market,
                                "fred_vintages": {"dataset": "fred_vintages",
                                                  "path": fred_vintage_audit.get("path"),
                                                  "sha256": fred_vintage_audit.get("sha256"),
                                                  "rows": fred_vintage_audit.get("rows"),
                                                  "source_status": ("NOT_SUPPLIED" if config.fred_vintages_input_path is None else
                                                                    "PARTIAL" if fred_vintage_audit.get("status") == "AUDITED" else "UNVERIFIED"),
                                                  "vintage_audit_status": fred_vintage_audit.get("status"),
                                                  "vintage_dates": fred_vintage_audit.get("vintage_dates", []),
                                                  "clocks": {"vintage_date": {"status": "date_level_snapshot_only" if config.fred_vintages_input_path else "unknown",
                                                                                "value": None},
                                                             "published_at": {"status": "unknown", "value": None},
                                                             "available_at": {"status": "unknown", "value": None},
                                                             "ingested_at": {"status": "observed_if_present" if config.fred_vintages_input_path else "unknown",
                                                                             "value": fred_vintage_audit.get("ingested_at_min")}},
                                                  "predictive_eligibility": "BLOCKED",
                                                  "blockers": ["vintage date is not intraday available_at",
                                                               "provider publication/availability time is not represented"]}}
    for name in ("macro", "cot"):
        supplied_path = getattr(config, f"{name}_input_path")
        summary = supplemental["datasets"].get(name)
        if supplied_path is None or summary is None:
            datasets[name] = {"dataset": name, "source_status": "NOT_SUPPLIED", "clocks": unknown_clocks,
                              "timing_schema": timing_contracts[name],
                              "descriptive_eligibility": "not available", "predictive_eligibility": "BLOCKED",
                              "blockers": ["input not supplied"]}
            continue
        is_macro = name == "macro"
        date_column = "obs_date" if is_macro else "report_date"
        source_fields = _observed_clock_metadata(supplied_path, date_column)
        dataset_clocks = dict(unknown_clocks)
        dataset_clocks["event_or_reference_time"] = source_fields["date_label"]
        dataset_clocks["ingested_at"] = source_fields["ingested_at"]
        date_min, date_max = summary.get("date_min"), summary.get("date_max")
        datasets[name] = {"dataset": name, "path": _portable_path(supplied_path), "sha256": summary.get("sha256"),
                          "rows": summary.get("rows", summary.get("n_rows")), "date_min": date_min, "date_max": date_max,
                          "source_identifiers": summary.get("source_identifiers", []),
                          "grain": "native observation/reference-date rows" if is_macro else "native weekly report-date rows",
                          "clocks": dataset_clocks, "observed_clock_metadata": source_fields,
                          "source_status": "PARTIAL" if summary.get("schema_valid") else "UNVERIFIED",
                          "timing_schema": timing_contracts[name],
                          "revision_policy": "unknown; current snapshot does not establish historical vintages",
                          "provider_evidence": ({"provider": "U.S. Commodity Futures Trading Commission",
                                                 "evidence_reviewed_on": "2026-11-06",
                                                 "references": [
                                                     {"url": "https://www.cftc.gov/MarketReports/CommitmentsofTraders/index.htm",
                                                      "finding": "CFTC states COT is generally published Friday at 3:30 p.m. Eastern using the prior Tuesday's data; holidays can change release timing; its FAQ says only release dates for the rolling 13 months are listed."},
                                                     {"url": "https://www.cftc.gov/MarketReports/CommitmentsofTraders/HistoricalViewable/index.htm",
                                                      "finding": "Historical viewable page explicitly says its dates are report dates, not release dates."},
                                                     {"url": "https://www.cftc.gov/MarketReports/CommitmentsofTraders/HistoricalSpecialAnnouncements/index.htm",
                                                      "finding": "Special announcements document schedule disruptions and adjustments for selected historical reports; they are not a complete row-level release log."}],
                                                 "inference": "The public materials reviewed do not establish actual historical publication timestamps for the full input history. The usual weekly schedule must not be assigned to report rows as available_at."} if not is_macro else None),
                          "descriptive_eligibility": "eligible at native grain with date labels only",
                          "predictive_eligibility": "BLOCKED",
                          "blockers": (["release/publication timestamps absent", "historical vintages/revisions unavailable",
                                        "reference/report date is not available_at"] if is_macro else
                                       ["per-report publication timestamps absent", "historical vintages/revisions unavailable",
                                        "report date is not available_at"])}
    if config.holdout_input_path is None:
        datasets["external_holdout"] = {"dataset": "external_holdout", "source_status": "NOT_SUPPLIED",
                                         "clocks": unknown_clocks, "predictive_eligibility": "BLOCKED",
                                         "timing_schema": timing_contracts["external_holdout"],
                                         "blockers": ["no separate later-dated input supplied"]}
    else:
        datasets["external_holdout"] = {"dataset": "external_holdout", "path": _portable_path(config.holdout_input_path),
                                         "sha256": _sha256(config.holdout_input_path),
                                         "rows": (external_quality or {}).get("rows"),
                                         "date_min": (external_quality or {}).get("date_min"),
                                         "date_max": (external_quality or {}).get("date_max"),
                                         "source_status": "UNVERIFIED", "clocks": unknown_clocks,
                                         "timing_schema": timing_contracts["external_holdout"],
                                         "predictive_eligibility": "BLOCKED",
                                         "blockers": ["source identity and bar completion remain unauthenticated",
                                                      "separate later dates do not establish untouched governance"]}
    return {"schema_version": 1, "overall_g1_source_provenance": "UNVERIFIED",
            "overall_g2_point_in_time": "NO-GO",
            "clock_field_meaning": "Unknown means the input does not establish the timestamp; no time is inferred.",
            "assembly_contract": {"function": "quant.eda.pipeline.pit_asof_join",
                                  "required_observation_clocks": ["event_time", "available_at"],
                                  "completion_gate": "optional input flag; when supplied, only explicit true rows pass",
                                  "revision_key": "source key + event_time; latest available_at not later than decision_time wins",
                                  "timezone_rule": "all populated clock values must carry explicit timezone offsets",
                                  "source_evidence_warning": "The function enforces declared clock fields; it does not authenticate their source semantics."},
            "source_contracts": timing_contracts,
            "datasets": datasets}


def _output_inventory(run_dir: Path) -> list[dict[str, Any]]:
    return [{"path": path.relative_to(run_dir).as_posix(), "bytes": path.stat().st_size,
             "sha256": _sha256(path)} for path in sorted(run_dir.rglob("*"))
            if path.is_file() and path.name != "manifest.json"]


def _write_json_atomic(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n")
    temporary.replace(path)


def _holdout_collection_plan(config: EDAConfig, development_end: Any, input_sha256: str,
                            external_quality: dict[str, Any] | None = None) -> dict[str, Any]:
    """Describe the prospective same-feed collection needed by the current scorer."""
    horizon = int(config.horizon)
    supplied = config.holdout_input_path is not None
    external_input = ({"path": _portable_path(config.holdout_input_path),
                       "sha256": _sha256(config.holdout_input_path),
                       "rows": (external_quality or {}).get("rows"),
                       "date_min": (external_quality or {}).get("observed_date_min"),
                       "date_max": (external_quality or {}).get("observed_date_max"),
                       "status_only": True}
                      if supplied else None)
    return {
        "schema_version": 1,
        "status": ("BLOCKED_HOLDOUT_SOURCE_AND_GOVERNANCE_UNVERIFIED" if supplied else
                   "BLOCKED_NO_SEPARATE_HOLDOUT_SUPPLIED"),
        "development_cutoff": pd.Timestamp(development_end).isoformat(),
        "development_input_sha256": input_sha256,
        "asset": config.asset,
        "minimum_labeled_external_rows_per_feature": 10,
        "minimum_development_rows_per_feature": 30,
        "horizon_native_observations": horizon,
        "minimum_contiguous_external_observations_for_ten_labels": 10 + horizon,
        "minimum_observation_rule": "At least ten external origin rows must each have a nonmissing target through t+h; with a contiguous native grid this requires 10+h observations. Recheck actual eligible rows after collection.",
        "source_requirements": [
            f"Continue the same {config.asset or 'selected asset'} provider, feed, instrument identifier, and native observation interval as development; record provider symbol/venue and units.",
            "Retain original provider payload and timestamps; separately record bar close/completion, available_at, ingested_at, completeness, and revision identifiers with timezone offsets.",
            "Do not substitute another feed or infer availability/finalization from the date label or snapshot ingestion time.",
        ],
        "provider_capture_guidance": {
            "oanda_v20": {
                "applicability": "separate OANDA REST v20 capture only; not evidence that the current TradingView/tvDatafeed file came from this API",
                "official_documentation": [
                    "https://developer.oanda.com/rest-live-v20/instrument-df/",
                    "https://developer.oanda.com/rest-live-v20/pricing-ep/",
                ],
                "preserve_request_fields": ["instrument", "granularity", "price", "smooth", "dailyAlignment",
                                            "alignmentTimezone", "weeklyAlignment", "from", "to", "includeFirst"],
                "preserve_response_fields": ["instrument", "granularity", "candles[].time", "candles[].complete",
                                             "candles[].volume", "candles[].mid", "candles[].bid", "candles[].ask"],
                "clock_interpretation": {
                    "candles[].time": "provider-documented candle start time",
                    "candles[].complete": "provider flag that candle end time is not in the future; preserve raw flag",
                    "bar_close_time": "not returned by the cited schema; do not synthesize without a separately validated calendar rule",
                    "available_at": "not returned by the cited schema; record capture/first-observed time separately and do not label it provider publication time",
                },
                "equivalence_gate": "Do not append or compare this stream as the legacy TradingView series until instrument, price component, daily alignment, timezone, and value equivalence are independently established.",
            }
        },
        "separate_holdout_input": external_input,
        "governance_protocol": [
            "Before collection, freeze and hash this development input, code, horizon, candidate catalog, and scoring configuration.",
            "Collect only observations strictly later than the recorded development cutoff; preserve the raw append-only capture and its hash.",
            "Keep the holdout access restricted; do not inspect outcomes, tune candidates, or rerun scoring during collection.",
            "A separately precommitted forward collection and explicit one-time unseal are required before any evaluation; --holdout-input alone is status-only.",
        ],
        "current_gate": "BLOCKED",
        "blocking_evidence": ("A separate holdout input was supplied, but this pipeline cannot establish provider identity, bar completion/availability, historical revisions, or whether outcomes were previously inspected; assess observed rows and eligible labels against the stated floor." if supplied else
                              "No separate holdout input was supplied to this run; source identity, bar completion/availability, and untouched governance must also be established before the gate can pass."),
    }


def _status_only_holdout(path: Path, date_column: str, asset_column: str | None,
                        asset: str | None, development_end: Any) -> dict[str, Any]:
    """Read only keys for a safe coverage report; never load prices or targets."""
    header = pd.read_csv(path, nrows=0).columns
    required = [date_column] + ([asset_column] if asset_column else [])
    missing = [column for column in required if column not in header]
    if missing:
        return {"status": "BLOCKED_INVALID_STATUS_INPUT", "blocking_reasons": [f"missing columns: {missing}"]}
    rows = pd.read_csv(path, usecols=required)
    if asset_column and asset and asset_column in rows:
        rows = rows.loc[rows[asset_column].astype(str).eq(str(asset))]
    timestamps = pd.to_datetime(rows[date_column], errors="coerce", utc=True)
    valid = timestamps.dropna()
    overlap_count = int((valid <= pd.Timestamp(development_end)).sum())
    reasons = []
    if valid.empty:
        reasons.append("no parseable timestamp labels")
    if overlap_count:
        reasons.append("one or more timestamp labels overlap the development period")
    return {"status": "BLOCKED_STATUS_ONLY" if reasons or len(valid) < len(rows) else "BLOCKED_UNVERIFIED_SOURCE_AND_GOVERNANCE",
            "rows": int(len(rows)), "timestamp_rows": int(len(valid)),
            "observed_date_min": valid.min().isoformat() if len(valid) else None,
            "observed_date_max": valid.max().isoformat() if len(valid) else None,
            "overlap_rows_vs_development": overlap_count,
            "blocking_reasons": reasons or ["source identity, completion/availability clocks, revisions, and untouched governance are unverified"],
            "performance_visibility": "PROHIBITED"}


def _write_failure_manifest(run_dir: Path, failure: dict[str, Any]) -> bool:
    """Persist failure evidence atomically, with a direct-write fallback."""
    path = run_dir / "failure_manifest.json"
    failure["failure_manifest_write_mode"] = "atomic"
    try:
        _write_json_atomic(path, failure)
        return True
    except Exception as atomic_error:
        temporary = path.with_name(f".{path.name}.tmp")
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        failure["failure_manifest_write_mode"] = "direct_fallback"
        failure["failure_manifest_atomic_write_error"] = {
            "type": type(atomic_error).__name__, "message": str(atomic_error)[:500]}
        try:
            path.write_text(json.dumps(failure, indent=2, allow_nan=False, default=str) + "\n")
            return True
        except Exception:
            return False


def _persisted_suite_history_adjustment(output_root: Path, family: list[dict[str, Any]],
                                        reference_manifest: dict[str, Any]) -> dict[str, Any]:
    """Adjust a declared horizon suite against all matching prior per-run tests."""
    reference_input = reference_manifest.get("input", {})
    reference_config = reference_manifest.get("config", {})
    current_run_ids = {item.get("run_id") for item in family}
    targets_by_horizon = {item.get("horizon_native_observations"): item.get("target") for item in family}
    prior_suites: dict[str, dict[str, Any]] = {}
    prior_runs: list[dict[str, Any]] = []
    historical: list[dict[str, Any]] = []
    for run_dir in sorted(Path(output_root).iterdir()) if Path(output_root).exists() else []:
        manifest_path = run_dir / "manifest.json"
        evaluation_path = run_dir / "evaluation.json"
        if not run_dir.is_dir() or not manifest_path.is_file() or not evaluation_path.is_file():
            continue
        try:
            manifest = json.loads(manifest_path.read_text())
            prior_evaluation = json.loads(evaluation_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        suite = manifest.get("multi_horizon_suite")
        prior_input = manifest.get("input", {})
        prior_config = manifest.get("config", {})
        if (prior_input.get("sha256") != reference_input.get("sha256") or
                any(prior_input.get(key) != reference_input.get(key)
                    for key in ("asset_column", "asset", "date_column", "value_column")) or
                prior_config.get("rolling_window") != reference_config.get("rolling_window")):
            continue
        run_id = manifest.get("run_id", run_dir.name)
        horizon = prior_config.get("horizon")
        if run_id in current_run_ids or horizon not in targets_by_horizon:
            continue
        if prior_evaluation.get("target") != targets_by_horizon[horizon]:
            continue
        prior_runs.append({"run_id": run_id, "horizon_native_observations": horizon,
                           "evaluation_sha256": _sha256(evaluation_path),
                           "candidate_count": len(prior_evaluation.get("features", []))})
        if isinstance(suite, dict) and suite.get("suite_id"):
            prior_suites.setdefault(suite["suite_id"], {
                "suite_id": suite["suite_id"], "manifest_sha256": _sha256(manifest_path),
                "horizons_native_observations": suite.get("horizons_native_observations", []),
            })
        for item in prior_evaluation.get("features", []):
            historical.append({"run_id": run_id, "suite_id": suite.get("suite_id") if isinstance(suite, dict) else None,
                               "horizon_native_observations": horizon,
                               "target": prior_evaluation.get("target"), "feature": item.get("feature"),
                               "status": item.get("status"), "raw_p_value": item.get("validation_loss_p_value")})
    combined = [*family, *historical]
    _holm_adjust(combined)
    for item in combined[:len(family)]:
        item["research_suite_history_holm_p_value"] = item["validation_loss_p_value_holm"]
    return {"adjustment": "Holm-Bonferroni",
            "family_scope": "current declared horizons plus every matching prior per-run evaluation in this output_root for those horizons, input hash, asset/columns, target, and rolling window",
            "input_sha256": reference_input.get("sha256"),
            "matching_prior_suite_count": len(prior_suites),
            "matching_prior_run_count": len(prior_runs),
            "matching_prior_hypothesis_count": len(historical),
            "current_hypothesis_count": len(family),
            "family_hypothesis_count": len(combined),
            "reported_raw_p_value_count": sum(item.get("raw_p_value") is not None for item in combined),
            "unavailable_p_values_counted_as_one": sum(item.get("raw_p_value") is None for item in combined),
            "prior_suites": [{key: value for key, value in suite.items() if key != "hypotheses"}
                             for suite in prior_suites.values()],
            "prior_runs": prior_runs,
            "prior_hypotheses": [{key: item.get(key) for key in
                                  ("run_id", "suite_id", "horizon_native_observations", "target", "feature", "raw_p_value",
                                   "holm_adjustment_input_p_value", "holm_adjustment_input_status",
                                   "validation_loss_p_value_holm")} for item in combined[len(family):]],
            "limitations": ["only completed matching per-run evaluations under this output_root are discoverable; other roots, notebooks and manual hypotheses are outside this family",
                            "this correction does not remove adaptivity from repeated research or authenticate source availability"]}


def run_eda_horizons(config: EDAConfig, output_root: Path, horizons: list[int], *,
                     _unsealed_holdout: pd.DataFrame | None = None,
                     _forward_protocol_sha256: str | None = None,
                     _forward_collection_root: Path | None = None,
                     _forward_embargo_native_observations: int = 0) -> list[dict[str, Any]]:
    """Run a declared horizon suite and jointly adjust its return-feature hypotheses."""
    if not horizons or any(not isinstance(horizon, int) or isinstance(horizon, bool) or horizon < 1 for horizon in horizons):
        raise ValueError("horizons must contain one or more positive integers")
    if len(set(horizons)) != len(horizons):
        raise ValueError("horizons must be distinct")

    results = [run_eda(replace(config, horizon=horizon), output_root,
                       _unsealed_holdout=_unsealed_holdout,
                       _forward_protocol_sha256=_forward_protocol_sha256,
                       _forward_collection_root=_forward_collection_root,
                       _forward_embargo_native_observations=_forward_embargo_native_observations) for horizon in horizons]
    family: list[dict[str, Any]] = []
    for result in results:
        for index, feature in enumerate(result["evaluation"].get("features", [])):
            family.append({"horizon_native_observations": result["manifest"]["config"]["horizon"],
                           "target": result["evaluation"].get("target"), "feature": feature.get("feature"),
                           "status": feature.get("status"), "raw_p_value": feature.get("validation_loss_p_value"),
                           "current_feature_index": index, "run_id": result["run_id"]})
    _holm_adjust(family)
    suite_id = hashlib.sha256(json.dumps(
        {"run_ids": [result["run_id"] for result in results], "horizons": horizons},
        sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]
    records = [{key: row[key] for key in ("horizon_native_observations", "target", "feature", "status",
                                          "raw_p_value", "holm_adjustment_input_p_value",
                                          "holm_adjustment_input_status", "validation_loss_p_value_holm", "run_id")}
               for row in family]
    suite_history = _persisted_suite_history_adjustment(output_root, family, results[0]["manifest"])
    reported = sum(row["raw_p_value"] is not None for row in family)
    suite = {"suite_id": suite_id, "adjustment": "Holm-Bonferroni step-down",
             "family_scope": "all current return-feature hypotheses across the explicitly declared horizons in this suite; each horizon has a separately constructed target, chronological folds, and label purge",
             "horizons_native_observations": horizons, "family_hypothesis_count": len(family),
             "reported_raw_p_value_count": reported,
             "unavailable_p_values_counted_as_one": len(family) - reported,
             "hypotheses": records,
             "limitations": ["same-root prior declared suites are included in research_suite_history_adjustment; other roots, notebooks and manual hypotheses remain outside the family",
                             "horizons have different overlapping targets and remain exploratory; h>1 costs are not portfolio P&L"]}
    for result in results:
        evaluation = result["evaluation"]
        for row in family:
            if row["run_id"] == result["run_id"]:
                evaluation["features"][row["current_feature_index"]]["multi_horizon_holm_p_value"] = row["validation_loss_p_value_holm"]
                evaluation["features"][row["current_feature_index"]]["research_suite_history_holm_p_value"] = row["research_suite_history_holm_p_value"]
        evaluation["multi_horizon_search_adjustment"] = suite
        evaluation["persisted_suite_history_adjustment"] = suite_history
        run_dir = result["run_dir"]
        _write_json_atomic(run_dir / "evaluation.json", evaluation)
        catalog_path = run_dir / "feature_catalog.json"
        catalog = json.loads(catalog_path.read_text())
        evidence_by_name = {row["feature"]: row for row in evaluation.get("features", [])}
        for item in catalog:
            evidence = evidence_by_name.get(item.get("feature"))
            if evidence is not None:
                item["oos_evidence"] = evidence
        _write_json_atomic(catalog_path, catalog)
        _write_json_atomic(run_dir / "prioritized_shortlist.json", _prioritized_shortlist(evaluation, catalog))
        manifest = result["manifest"]
        manifest["multi_horizon_suite"] = {key: value for key, value in suite.items() if key != "hypotheses"}
        manifest["multi_horizon_suite"]["hypotheses"] = records
        manifest["persisted_suite_history_adjustment"] = {key: value for key, value in suite_history.items()
                                                           if key != "prior_hypotheses"}
        manifest["output_inventory"] = _output_inventory(run_dir)
        _write_json_atomic(run_dir / "manifest.json", manifest)
        result["manifest"] = manifest
    return results


def _save_figure(fig: Any, path: Path, filename: str, skipped: list[dict[str, str]]) -> bool:
    try:
        fig.savefig(path / filename, dpi=140)
    except Exception as exc:
        skipped.append({"analysis": filename, "reason": f"figure save failed: {type(exc).__name__}: {exc}"})
        return False
    finally:
        plt.close(fig)
    return True


def create_run_dir(output_root: Path, run_start: datetime | None = None) -> tuple[str, Path]:
    """Create a unique immutable UTC run directory; add deterministic collision suffixes."""
    start = _utc_run_start(run_start)
    base_id = start.strftime(RUN_ID_FORMAT)
    for suffix in range(10000):
        run_id = base_id if suffix == 0 else f"{base_id}_{suffix:02d}"
        path = Path(output_root) / run_id
        try:
            path.mkdir(parents=True, exist_ok=False)
            return run_id, path
        except FileExistsError:
            continue
    raise FileExistsError(f"Could not allocate a unique EDA run directory for {base_id}")


def _ingestion_timing_audit(raw: pd.DataFrame) -> dict[str, Any]:
    """Compare source timestamp and ingestion timestamp without inferring bar finalization."""
    source_column = next((name for name in ("source_timestamp_th", "source_timestamp", "timestamp_utc")
                          if name in raw.columns), None)
    if source_column is None or "ingested_at" not in raw.columns:
        return {"status": "unavailable", "reason": "source timestamp and ingested_at columns are not both available"}
    source_time = pd.to_datetime(raw[source_column], errors="coerce", utc=True)
    ingested_at = pd.to_datetime(raw["ingested_at"], errors="coerce", utc=True)
    valid = source_time.notna() & ingested_at.notna()
    if not valid.any():
        return {"status": "unavailable", "source_timestamp_column": source_column,
                "reason": "no valid source/ingestion timestamp pairs"}
    delay_hours = (ingested_at.loc[valid] - source_time.loc[valid]).dt.total_seconds() / 3600
    unique_ingestion_times = int(ingested_at.loc[valid].nunique())
    return {"status": "completed", "source_timestamp_column": source_column,
            "ingested_at_column": "ingested_at", "paired_rows": int(valid.sum()),
            "invalid_timestamp_pairs": int((~valid).sum()),
            "unique_ingestion_timestamps": unique_ingestion_times,
            "ingestion_mode": "single_snapshot_timestamp" if unique_ingestion_times == 1 else "multiple_ingestion_timestamps",
            "source_timestamp_after_ingestion_rows": int(delay_hours.lt(0).sum()),
            "median_source_timestamp_age_at_ingestion_hours": _safe_float(delay_hours.median()),
            "p95_source_timestamp_age_at_ingestion_hours": _safe_float(delay_hours.quantile(.95)),
            "interpretation": "Timestamp difference only. A single shared ingestion timestamp measures snapshot age, not feed latency; source field semantics, bar completion, and point-in-time availability are not authenticated."}


def _observed_source_metadata(raw: pd.DataFrame) -> dict[str, Any]:
    """Summarize provider labels as observed; do not interpret their semantics."""
    fields = ("provider_symbol", "source_exchange", "source_interval", "provider_timestamp_raw")
    summary: dict[str, Any] = {}
    for field in fields:
        if field not in raw.columns:
            continue
        values = raw[field].fillna("").astype(str).str.strip()
        present = values.ne("") & values.ne("not_supplied")
        unique = sorted(values.loc[present].unique().tolist())
        summary[field] = {"present_rows": int(present.sum()), "missing_rows": int((~present).sum()),
                          "unique_values": unique[:100], "unique_value_count": len(unique),
                          "values_truncated": len(unique) > 100}
    source_values = set(raw["source"].dropna().astype(str).str.lower()) if "source" in raw else set()
    field_provenance: dict[str, Any] = {}
    if "tradingview" in source_values:
        tv_version = _runtime_environment()["packages"].get("tvDatafeed")
        field_provenance = {
            "provider_symbol": {"status": "client_echo_of_requested_symbol",
                                "origin": "TradingViewSource copies the tvDatafeed DataFrame symbol field; the installed client version constructs that field from its formatted request symbol.",
                                "client": "tvDatafeed", "runtime_client_version": tv_version,
                                "record_generation_client_version": None,
                                "version_interpretation": "runtime_client_version describes this EDA environment only; the source file's generation version is unknown",
                                "limitation": "This is not an independent provider attestation of the instrument."},
            "source_exchange": {"status": "requested_value",
                                "origin": "TradingViewSource.fetch_raw exchange argument",
                                "limitation": "The request label does not authenticate the returned feed or venue."},
            "source_interval": {"status": "requested_value",
                                "origin": "TradingViewSource.fetch_raw interval argument",
                                "limitation": "The request label does not authenticate the returned bar convention."},
            "provider_timestamp_raw": {"status": "decoded_provider_timestamp_value",
                                       "origin": "Stringified from the tvDatafeed DataFrame timestamp before project timezone normalization; tvDatafeed decodes response Unix seconds to a local datetime.",
                                       "client": "tvDatafeed", "runtime_client_version": tv_version,
                                       "record_generation_client_version": None,
                                       "version_interpretation": "runtime_client_version describes this EDA environment only; the source file's generation version is unknown",
                                       "event_semantics": "unknown",
                                       "limitation": "It does not establish bar open, close, completion, publication, or availability time."},
        }
    return {"status": "observed_labels_only" if summary else "not_supplied", "fields": summary,
            "field_provenance": field_provenance,
            "interpretation": "Provider metadata is preserved as supplied. Timestamp, symbol, exchange and interval semantics are not independently authenticated. Runtime client versions describe the current EDA environment, not necessarily source file generation."}


def _timestamp_label_profile(raw: pd.DataFrame, date_column: str) -> dict[str, Any]:
    """Report timestamp values against date labels without assigning bar semantics."""
    timestamp_column = next((column for column in
                             ("source_timestamp_th", "timestamp_utc", "provider_timestamp_raw")
                             if column in raw.columns), None)
    if timestamp_column is None:
        return {"status": "NOT_SUPPLIED", "timestamp_column": None,
                "interpretation": "No source timestamp field is present; no timestamp semantics are inferred."}
    hour_counts: dict[str, int] = {}
    date_relation = {"before_label": 0, "same_utc_date": 0, "after_label": 0}
    invalid_rows = naive_rows = 0
    for label, value in zip(raw[date_column], raw[timestamp_column]):
        try:
            label_date = pd.Timestamp(label).date()
            timestamp = pd.Timestamp(value)
            if timestamp.tzinfo is None or timestamp.utcoffset() is None:
                naive_rows += 1
                continue
            utc_timestamp = timestamp.tz_convert("UTC")
        except (TypeError, ValueError, OverflowError):
            invalid_rows += 1
            continue
        hour = str(utc_timestamp.hour)
        hour_counts[hour] = hour_counts.get(hour, 0) + 1
        relation = ((utc_timestamp.date() < label_date, "before_label"),
                    (utc_timestamp.date() == label_date, "same_utc_date"),
                    (utc_timestamp.date() > label_date, "after_label"))
        for matches, name in relation:
            if matches:
                date_relation[name] += 1
                break
    valid_rows = sum(hour_counts.values())
    return {"status": "OBSERVED_VALUES_ONLY" if valid_rows else "UNVERIFIED_TIMESTAMP_VALUES",
            "timestamp_column": timestamp_column, "date_label_column": date_column,
            "valid_timezone_aware_pairs": valid_rows, "naive_timestamp_rows": naive_rows,
            "invalid_pairs": invalid_rows, "source_timestamp_utc_hour_counts": hour_counts,
            "source_timestamp_utc_date_vs_label": date_relation,
            "interpretation": "Descriptive comparison of supplied values only. UTC conversion standardizes represented offsets; it does not establish whether the field marks bar open, close, session date, publication, or availability."}


def load_series(config: EDAConfig) -> tuple[pd.DataFrame, dict[str, Any]]:
    raw = pd.read_csv(config.input_path)
    needed = [config.date_column, config.value_column]
    if config.asset_column:
        needed.append(config.asset_column)
    absent = [column for column in needed if column not in raw.columns]
    if absent:
        raise ValueError(f"Missing required input columns: {', '.join(absent)}")
    if config.asset_column and config.asset is not None:
        raw = raw.loc[raw[config.asset_column].astype(str).eq(config.asset)].copy()
        if raw.empty:
            raise ValueError(f"No rows found for {config.asset_column}={config.asset!r}")
    original_dates = pd.to_datetime(raw[config.date_column], errors="coerce", utc=True)
    invalid_dates = int(original_dates.isna().sum())
    if invalid_dates:
        raise ValueError(f"Input contains {invalid_dates} invalid timestamps")
    values = pd.to_numeric(raw[config.value_column], errors="coerce")
    if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError("Input values must be present and finite")
    order_violations = int((original_dates.diff().dropna() < pd.Timedelta(0)).sum())
    frame = pd.DataFrame({"timestamp": original_dates, "close": values.to_numpy()})
    for source_column, audit_column in SOURCE_AUDIT_COLUMNS.items():
        if source_column in raw.columns:
            frame[audit_column] = raw[source_column].astype("string").to_numpy()
    if frame["timestamp"].duplicated().any():
        duplicates = int(frame["timestamp"].duplicated(keep=False).sum())
        raise ValueError(f"Input contains duplicate timestamps ({duplicates} rows)")
    if (frame["close"] <= 0).any():
        raise ValueError("Close values must be positive to calculate log returns")
    frame = frame.sort_values("timestamp", kind="stable").reset_index(drop=True)
    gaps = frame["timestamp"].diff().dropna().dt.total_seconds() / 3600
    quality_ohlc: dict[str, Any] = {"ohlc_columns_available": all(c in raw.columns for c in ("open", "high", "low", "close")),
                                    "invalid_ohlc_rows": None, "negative_volume_rows": None, "zero_volume_rows": None}
    if quality_ohlc["ohlc_columns_available"]:
        ohlc = raw[["open", "high", "low", "close"]].apply(pd.to_numeric, errors="coerce")
        invalid = (ohlc.isna().any(axis=1) | (ohlc["high"] < ohlc[["open", "close"]].max(axis=1)) |
                   (ohlc["low"] > ohlc[["open", "close"]].min(axis=1)) | (ohlc["high"] < ohlc["low"])).sum()
        quality_ohlc["invalid_ohlc_rows"] = int(invalid)
    if "volume" in raw.columns:
        volume = pd.to_numeric(raw["volume"], errors="coerce")
        quality_ohlc["negative_volume_rows"] = int(volume.lt(0).sum())
        quality_ohlc["zero_volume_rows"] = int(volume.eq(0).sum())
    quality: dict[str, Any] = {
        "rows": int(len(frame)),
        "duplicate_timestamps": 0,
        "out_of_order_transitions": order_violations,
        "invalid_timestamps": invalid_dates,
        "missing_values": 0,
        "date_min": frame["timestamp"].min().isoformat(),
        "date_max": frame["timestamp"].max().isoformat(),
        "timezone_normalization": "timestamps parsed as UTC; date-only labels remain midnight UTC labels",
        "source_fields": [str(c) for c in raw.columns],
        "missing_by_column": {str(column): int(count) for column, count in raw.isna().sum().items()},
        "source_identifiers": sorted(raw["source"].dropna().astype(str).unique().tolist()) if "source" in raw.columns else [],
        "observed_provider_metadata": _observed_source_metadata(raw),
        "timestamp_label_profile": _timestamp_label_profile(raw, config.date_column),
        "ingestion_timing_audit": _ingestion_timing_audit(raw),
        "market_field_checks": quality_ohlc,
        "median_observation_interval_hours": _safe_float(gaps.median()) if len(gaps) else None,
        "long_intervals_over_three_times_median": int((gaps > 3 * gaps.median()).sum()) if len(gaps) and gaps.median() > 0 else 0,
        "calendar_note": "Long intervals are flagged descriptively; exchange/venue calendars are not inferred.",
    }
    return frame, quality


def build_features(frame: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """Build features from observations strictly before origin t and a forward label."""
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    source_audit_columns = [column for column in SOURCE_AUDIT_COLUMNS.values() if column in frame]
    result = frame[["timestamp", "close", *source_audit_columns]].copy()
    # An observation label is not a known tradable decision clock. Keep this
    # explicitly missing until source-backed availability is supplied.
    result["decision_time"] = pd.Series(pd.NaT, index=result.index, dtype="datetime64[ns, UTC]")
    result["decision_time_status"] = "unknown_source_availability"
    weekday_phase = 2 * np.pi * result["timestamp"].dt.dayofweek / 7
    month_phase = 2 * np.pi * (result["timestamp"].dt.month - 1) / 12
    result["weekday_sin"] = np.sin(weekday_phase)
    result["weekday_cos"] = np.cos(weekday_phase)
    result["month_sin"] = np.sin(month_phase)
    result["month_cos"] = np.cos(month_phase)
    returns = np.log(result["close"] / result["close"].shift(1))
    prior = returns.shift(1)
    for lag in (1, 2, 5, 20):
        result[f"return_lag_{lag}"] = returns.shift(lag)
    for window in (5, 20, 60):
        result[f"momentum_{window}"] = prior.rolling(window, min_periods=window).sum()
        result[f"volatility_{window}"] = prior.rolling(window, min_periods=window).std(ddof=1)
    prior_close = result["close"].shift(1)
    mean_20 = prior_close.rolling(20, min_periods=20).mean()
    std_20 = prior_close.rolling(20, min_periods=20).std(ddof=1)
    result["mean_reversion_z_20"] = (prior_close - mean_20) / std_20
    peak_20 = prior_close.rolling(20, min_periods=20).max()
    result["drawdown_20"] = prior_close / peak_20 - 1
    result["absolute_return_q95_60"] = prior.abs().rolling(60, min_periods=60).quantile(.95)
    def lag1_autocorrelation(values: np.ndarray) -> float:
        left, right = values[:-1], values[1:]
        if np.std(left) == 0 or np.std(right) == 0:
            return np.nan
        return float(np.corrcoef(left, right)[0, 1])
    result["return_autocorr_20"] = prior.rolling(20, min_periods=20).apply(lag1_autocorrelation, raw=True)
    volatility_20 = result["volatility_20"]
    trailing_volatility_q75 = volatility_20.shift(1).rolling(252, min_periods=60).quantile(.75)
    result["high_volatility_regime"] = (volatility_20 > trailing_volatility_q75).astype(float).where(trailing_volatility_q75.notna())
    result[f"future_log_return_{horizon}"] = np.log(
        result["close"].shift(-horizon) / result["close"]
    )
    result["label_start"] = result["timestamp"].shift(-1)
    result["label_end"] = result["timestamp"].shift(-horizon)
    return result


def add_cross_asset_features(features: pd.DataFrame, config: EDAConfig,
                             market_data: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Add prior-date, bounded-age market returns; date labels do not prove availability."""
    if not config.asset_column or config.asset is None:
        return features, {}
    raw = (pd.read_csv(config.input_path, usecols=[config.asset_column, config.date_column, config.value_column])
           if market_data is None else market_data[[config.asset_column, config.date_column, config.value_column]].copy())
    raw["timestamp"] = pd.to_datetime(raw[config.date_column], errors="coerce", utc=True)
    raw["close"] = pd.to_numeric(raw[config.value_column], errors="coerce")
    raw = raw.dropna(subset=[config.asset_column, "timestamp", "close"])
    raw = raw.loc[raw["close"] > 0]
    raw = raw.sort_values([config.asset_column, "timestamp"])
    additions = features.sort_values("timestamp", kind="stable").copy()
    specs: dict[str, dict[str, Any]] = {}
    for asset, series in raw.groupby(config.asset_column, sort=True):
        if str(asset) == config.asset:
            continue
        returns = np.log(series["close"] / series["close"].shift(1))
        column = "asset_return_" + re.sub(r"[^A-Za-z0-9]+", "_", str(asset)).strip("_")
        right = pd.DataFrame({"source_timestamp": series["timestamp"].to_numpy(), column: returns.to_numpy()})
        joined = pd.merge_asof(additions[["timestamp"]], right.dropna(subset=[column]).sort_values("source_timestamp"),
                               left_on="timestamp", right_on="source_timestamp", direction="backward",
                               allow_exact_matches=False, tolerance=pd.Timedelta(days=3))
        additions[column] = joined[column].to_numpy()
        additions[f"{column}_source_timestamp"] = joined["source_timestamp"].to_numpy()
        specs[column] = {"formula": f"latest {asset} log return with source date strictly before origin",
                         "input_columns": [f"{asset}.close"], "window": "latest prior native return, maximum 3 calendar days old",
                         "availability": "source date strictly before gold date label; historical session finalization remains unverified",
                         "rationale": "Cross-market return hypothesis motivated by descriptive same-label relationships.",
                         "stability_concerns": ["calendar/session mismatch", "historical availability unverified", "fold-to-fold variation", "multiple comparisons"],
                         "caveat": "Date-label lag is not proof of point-in-time availability or profitability."}
        spread_column = "relative_return_spread_" + re.sub(r"[^A-Za-z0-9]+", "_", str(asset)).strip("_")
        additions[spread_column] = additions["return_lag_1"] - additions[column]
        specs[spread_column] = {"formula": f"gold return_lag_1 minus latest {asset} log return with source date strictly before gold origin",
                               "input_columns": ["XAUUSD.close", f"{asset}.close"],
                               "window": "one prior return per asset; cross-asset observation maximum 3 calendar days old",
                               "availability": "both source date labels precede gold origin; actual close finalization and cross-market clock remain unverified",
                               "rationale": "Lagged relative strength/spread hypothesis between gold and a supported native market series.",
                               "stability_concerns": ["cross-asset session/calendar mismatch", "historical availability unverified", "fold-to-fold variation", "redundancy with component returns", "multiple comparisons"],
                               "caveat": "A date-label spread is not an executable spread or proof of predictive value."}
    return additions, specs


def add_bar_field_features(features: pd.DataFrame, config: EDAConfig,
                           market_data: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict[str, dict[str, Any]], list[dict[str, str]]]:
    """Add prior-bar OHLC range and volume candidates when their source fields are valid."""
    raw = pd.read_csv(config.input_path) if market_data is None else market_data.copy()
    if config.asset_column and config.asset is not None:
        raw = raw.loc[raw[config.asset_column].astype(str).eq(config.asset)].copy()
    if config.date_column not in raw:
        return features, {}, [{"analysis": "bar_field_features", "reason": "input has no selected-asset date field"}]
    raw["timestamp"] = pd.to_datetime(raw[config.date_column], errors="coerce", utc=True)
    raw = raw.sort_values("timestamp")
    additions = features.copy()
    specs: dict[str, dict[str, Any]] = {}
    skipped: list[dict[str, str]] = []

    if "volume" not in raw:
        skipped.append({"analysis": "volume_feature", "reason": "input has no selected-asset volume field"})
    else:
        raw["volume"] = pd.to_numeric(raw["volume"], errors="coerce")
        status_ok = "volume_status" not in raw or raw["volume_status"].eq("observed").all()
        if raw["volume"].isna().any() or not raw["volume"].gt(0).all() or not status_ok:
            skipped.append({"analysis": "volume_feature",
                            "reason": "volume includes missing, non-positive, or non-observed values"})
        else:
            aligned = pd.merge(features[["timestamp"]], raw[["timestamp", "volume"]], on="timestamp",
                               how="left", validate="one_to_one")
            additions["log_volume_lag_1"] = np.log(aligned["volume"]).shift(1).to_numpy()
            specs["log_volume_lag_1"] = {
                "formula": "log(volume[t-1])", "input_columns": ["volume"],
                "window": "one prior native bar",
                "availability": "prior date label only; volume units and historical bar finalization remain unverified",
                "rationale": "Candidate activity proxy where positive observed volume exists.",
                "stability_concerns": ["provider volume semantics", "fold-to-fold variation", "multiple comparisons"],
                "caveat": "Volume is not certified executable liquidity; prediction use remains blocked.",
            }

    if not {"high", "low"}.issubset(raw.columns):
        skipped.append({"analysis": "range_volatility_feature", "reason": "input has no selected-asset high/low fields"})
    else:
        ohlc = raw[["timestamp", "high", "low"]].copy()
        ohlc["high"] = pd.to_numeric(ohlc["high"], errors="coerce")
        ohlc["low"] = pd.to_numeric(ohlc["low"], errors="coerce")
        valid = (ohlc["high"].notna() & ohlc["low"].notna() &
                 np.isfinite(ohlc["high"]) & np.isfinite(ohlc["low"]) &
                 ohlc["low"].gt(0) & ohlc["high"].ge(ohlc["low"]))
        if "ohlc_valid" in raw:
            raw_ohlc_valid = raw["ohlc_valid"]
            if not pd.api.types.is_bool_dtype(raw_ohlc_valid):
                raw_ohlc_valid = raw_ohlc_valid.astype(str).str.strip().str.lower().isin({"true", "1"})
            valid &= raw_ohlc_valid.fillna(False).to_numpy()
        if not valid.any():
            skipped.append({"analysis": "range_volatility_feature", "reason": "no valid positive high/low observations"})
        else:
            ohlc["log_high_low"] = np.log(ohlc["high"] / ohlc["low"]).where(valid)
            aligned = pd.merge(features[["timestamp"]], ohlc[["timestamp", "log_high_low"]], on="timestamp",
                               how="left", validate="one_to_one")
            prior_range_square = aligned["log_high_low"].pow(2).shift(1)
            additions["parkinson_volatility_20"] = np.sqrt(
                prior_range_square.rolling(20, min_periods=20).mean() / (4 * np.log(2))
            ).to_numpy()
            specs["parkinson_volatility_20"] = {
                "formula": "sqrt(mean(log(high[t-k]/low[t-k])^2, k=1..20) / (4*log(2)))",
                "input_columns": ["high", "low"],
                "window": "20 prior native OHLC bars; per-bar Parkinson volatility, not annualized",
                "availability": "uses only high/low values from 20 prior date-label rows; source bar completion and available_at remain unverified",
                "rationale": "Range-based volatility uses intrabar high-low information and complements close-to-close return volatility.",
                "stability_concerns": ["sensitive to bad or session-misaligned OHLC ranges", "estimator omits drift and may be biased under jumps", "fold-to-fold variation", "multiple comparisons"],
                "caveat": "Exploratory candidate only; OHLC provenance and bar finalization remain unauthenticated, so predictive eligibility stays blocked.",
            }
    return additions, specs, skipped


def _safe_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if np.isfinite(result) else None


def _hac_mean_test(values: np.ndarray, lags: int) -> tuple[float | None, float | None]:
    """Normal-approximation HAC test of a paired loss differential mean."""
    values = np.asarray(values, dtype=float)
    if len(values) < 3 or not np.isfinite(values).all():
        return None, None
    centered = values - values.mean()
    n = len(centered)
    long_run_variance = float(np.dot(centered, centered) / n)
    max_lag = min(max(0, lags), n - 1)
    for lag in range(1, max_lag + 1):
        covariance = float(np.dot(centered[lag:], centered[:-lag]) / n)
        long_run_variance += 2 * (1 - lag / (max_lag + 1)) * covariance
    if long_run_variance <= 0:
        return None, None
    statistic = float(values.mean() / np.sqrt(long_run_variance / n))
    return statistic, float(2 * stats.norm.sf(abs(statistic)))


def _holm_adjust(results: list[dict[str, Any]]) -> None:
    """Adjust across the declared candidate family; unavailable tests count as p=1."""
    tested = []
    for index, item in enumerate(results):
        raw_p = item.get("validation_loss_p_value", item.get("raw_p_value"))
        effective_p = raw_p if raw_p is not None and np.isfinite(raw_p) and 0 <= raw_p <= 1 else 1.0
        item["holm_adjustment_input_p_value"] = float(effective_p)
        item["holm_adjustment_input_status"] = "reported_p_value" if effective_p != 1.0 or raw_p == 1.0 else "conservative_p_equals_1_unavailable"
        tested.append((index, float(effective_p)))
    tested.sort(key=lambda pair: (pair[1], pair[0]))
    running = 0.0
    total = len(tested)
    for rank, (index, p_value) in enumerate(tested):
        running = max(running, min(1.0, (total - rank) * p_value))
        results[index]["validation_loss_p_value_holm"] = running


def _persisted_search_history_adjustment(output_root: Path, current_evaluation: dict[str, Any],
                                         config: EDAConfig, input_sha256: str) -> dict[str, Any]:
    """Conservatively adjust current tests over matching persisted prior-run hypotheses."""
    current_features = current_evaluation.get("features", [])
    family: list[dict[str, Any]] = []
    for index, item in enumerate(current_features):
        raw_p = item.get("validation_loss_p_value")
        family.append({"run_id": "CURRENT_RUN", "feature": item.get("feature"), "status": item.get("status"),
                       "raw_p_value": raw_p, "current_feature_index": index,
                       "validation_loss_p_value": raw_p})

    prior_runs: list[dict[str, Any]] = []
    signature = {"asset": config.asset, "asset_column": config.asset_column,
                 "date_column": config.date_column, "value_column": config.value_column,
                 "horizon": config.horizon}
    for run_dir in sorted(Path(output_root).iterdir()) if Path(output_root).exists() else []:
        if not run_dir.is_dir():
            continue
        manifest_path, evaluation_path = run_dir / "manifest.json", run_dir / "evaluation.json"
        if not manifest_path.is_file() or not evaluation_path.is_file():
            continue
        try:
            manifest = json.loads(manifest_path.read_text())
            prior_evaluation = json.loads(evaluation_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        prior_config = manifest.get("config", {})
        if (manifest.get("input", {}).get("sha256") != input_sha256 or
                any(prior_config.get(key) != value for key, value in signature.items()) or
                prior_evaluation.get("target") != current_evaluation.get("target")):
            continue
        features = prior_evaluation.get("features", [])
        prior_runs.append({"run_id": manifest.get("run_id", run_dir.name),
                           "evaluation_sha256": _sha256(evaluation_path),
                           "candidate_count": len(features)})
        for item in features:
            family.append({"run_id": manifest.get("run_id", run_dir.name), "feature": item.get("feature"),
                           "status": item.get("status"), "raw_p_value": item.get("validation_loss_p_value"),
                           "validation_loss_p_value": item.get("validation_loss_p_value")})

    _holm_adjust(family)
    for item in family:
        if item["run_id"] == "CURRENT_RUN":
            index = item["current_feature_index"]
            current_features[index]["research_history_holm_p_value"] = item["validation_loss_p_value_holm"]
    prior_candidate_count = sum(run["candidate_count"] for run in prior_runs)
    reported_raw_p_count = sum(item.get("raw_p_value") is not None for item in family)
    return {"adjustment": "Holm-Bonferroni",
            "family_scope": "current candidate hypotheses plus all persisted matching runs in output_root with the same input SHA-256, selected asset/columns, target, and horizon",
            "input_sha256": input_sha256, "target": current_evaluation.get("target"),
            "horizon_native_observations": config.horizon, "matching_prior_run_count": len(prior_runs),
            "matching_prior_candidate_count": prior_candidate_count,
            "current_candidate_count": len(current_features), "family_hypothesis_count": len(family),
            "reported_raw_p_value_count": int(reported_raw_p_count),
            "unavailable_p_values_counted_as_one": int(len(family) - reported_raw_p_count),
            "current_hypotheses": [{"feature": item.get("feature"),
                                    "raw_p_value": item.get("validation_loss_p_value"),
                                    "holm_adjusted_p_value": item.get("research_history_holm_p_value")}
                                   for item in current_features],
            "prior_runs": prior_runs,
            "historical_hypotheses": [{"run_id": item["run_id"], "feature": item["feature"],
                                        "status": item["status"], "raw_p_value": item.get("raw_p_value"),
                                        "adjustment_input_p_value": item["holm_adjustment_input_p_value"],
                                        "holm_adjusted_p_value": item["validation_loss_p_value_holm"]}
                                       for item in family if item["run_id"] != "CURRENT_RUN"],
            "limitations": ["only persisted matching runs under this output_root are included; notebook/manual/other-root analyses are not discoverable",
                            "repeated candidate tests across runs are counted separately; HAC p-values and repeated adaptive research remain exploratory"]}


def _persisted_garch_search_adjustment(output_root: Path, current_evaluation: dict[str, Any],
                                       config: EDAConfig, input_sha256: str) -> dict[str, Any]:
    """Adjust GARCH QLIKE fold tests across persisted runs as a separate target family."""
    current_garch = current_evaluation.get("garch_volatility_oos", {})
    current_folds = current_garch.get("folds", [])
    family: list[dict[str, Any]] = []
    for index, fold in enumerate(current_folds):
        p_value = fold.get("qlike_improvement_p_value")
        family.append({"run_id": "CURRENT_RUN", "fold": fold.get("fold", index + 1),
                       "status": fold.get("status"), "raw_p_value": p_value,
                       "current_fold_index": index, "validation_loss_p_value": p_value})

    signature = {"asset": config.asset, "asset_column": config.asset_column,
                 "date_column": config.date_column, "value_column": config.value_column,
                 "horizon": config.horizon}
    prior_runs: list[dict[str, Any]] = []
    root = Path(output_root)
    for run_dir in sorted(root.iterdir()) if root.exists() else []:
        if not run_dir.is_dir():
            continue
        manifest_path, evaluation_path = run_dir / "manifest.json", run_dir / "evaluation.json"
        if not manifest_path.is_file() or not evaluation_path.is_file():
            continue
        try:
            manifest = json.loads(manifest_path.read_text())
            prior_evaluation = json.loads(evaluation_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        prior_config = manifest.get("config", {})
        if (manifest.get("input", {}).get("sha256") != input_sha256 or
                any(prior_config.get(key) != value for key, value in signature.items())):
            continue
        garch = prior_evaluation.get("garch_volatility_oos", {})
        folds = garch.get("folds", [])
        if not folds:
            continue
        run_id = manifest.get("run_id", run_dir.name)
        prior_runs.append({"run_id": run_id, "evaluation_sha256": _sha256(evaluation_path),
                           "fold_hypothesis_count": len(folds)})
        for fold in folds:
            p_value = fold.get("qlike_improvement_p_value")
            family.append({"run_id": run_id, "fold": fold.get("fold"), "status": fold.get("status"),
                           "raw_p_value": p_value, "validation_loss_p_value": p_value})

    _holm_adjust(family)
    for item in family:
        if item["run_id"] == "CURRENT_RUN":
            fold = current_folds[item["current_fold_index"]]
            fold["qlike_improvement_p_value_persisted_holm"] = item["validation_loss_p_value_holm"]
            fold["qlike_improvement_adjustment_input_p_value"] = item["holm_adjustment_input_p_value"]
            fold["qlike_improvement_adjustment_input_status"] = item["holm_adjustment_input_status"]
    raw_count = sum(item.get("raw_p_value") is not None for item in family)
    return {"adjustment": "Holm-Bonferroni",
            "target": "next_observation_squared_log_return_variance via QLIKE",
            "family_scope": "current GARCH fold hypotheses plus persisted matching runs with identical input SHA-256, asset/columns and horizon",
            "input_sha256": input_sha256, "horizon_native_observations": config.horizon,
            "matching_prior_run_count": len(prior_runs),
            "matching_prior_fold_hypothesis_count": sum(item["fold_hypothesis_count"] for item in prior_runs),
            "current_fold_hypothesis_count": len(current_folds), "family_hypothesis_count": len(family),
            "reported_raw_p_value_count": raw_count,
            "unavailable_p_values_counted_as_one": len(family) - raw_count,
            "current_folds": [{"fold": fold.get("fold"), "status": fold.get("status"),
                               "raw_p_value": fold.get("qlike_improvement_p_value"),
                               "holm_adjusted_p_value": fold.get("qlike_improvement_p_value_persisted_holm")}
                              for fold in current_folds],
            "prior_runs": prior_runs,
            "historical_fold_hypotheses": [{"run_id": item["run_id"], "fold": item["fold"],
                                              "status": item["status"], "raw_p_value": item.get("raw_p_value"),
                                              "adjustment_input_p_value": item["holm_adjustment_input_p_value"],
                                              "holm_adjusted_p_value": item["validation_loss_p_value_holm"]}
                                             for item in family if item["run_id"] != "CURRENT_RUN"],
            "limitations": ["only persisted matching GARCH fold tests under this output_root are included",
                            "fold tests and repeated adaptive use of inspected history remain exploratory"]}


def _highly_correlated_pairs(training_rows: pd.DataFrame, feature_names: list[str],
                             threshold: float = .90) -> list[dict[str, Any]]:
    """Report redundant candidate pairs using training rows only."""
    if len(feature_names) < 2 or len(training_rows) < 3:
        return []
    correlation = training_rows[feature_names].corr(min_periods=3)
    pairs = []
    for left_index, left in enumerate(feature_names):
        for right in feature_names[left_index + 1:]:
            value = correlation.loc[left, right]
            if pd.notna(value) and abs(value) >= threshold:
                pairs.append({"feature_a": left, "feature_b": right,
                              "training_correlation": float(value),
                              "absolute_correlation_threshold": threshold})
    return pairs


def _cost_sensitivity(actual: np.ndarray, prediction: np.ndarray,
                      cost_bps: tuple[float, ...] = (0, 1, 5, 10, 20),
                      segments: list[tuple[np.ndarray, np.ndarray]] | None = None) -> dict[str, Any]:
    """Illustrative sign-position turnover scenarios; not executable P&L."""
    actual = np.asarray(actual, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    if len(actual) != len(prediction) or len(actual) == 0:
        return {"status": "skipped", "reason": "actual and prediction arrays must be non-empty and aligned"}
    segments = segments or [(actual, prediction)]
    gross_parts = []
    turnover_parts = []
    for segment_actual, segment_prediction in segments:
        segment_actual = np.asarray(segment_actual, dtype=float)
        segment_prediction = np.asarray(segment_prediction, dtype=float)
        if len(segment_actual) != len(segment_prediction) or len(segment_actual) == 0:
            return {"status": "skipped", "reason": "each cost sensitivity segment must contain aligned observations"}
        positions = np.sign(segment_prediction)
        turnover_parts.append(np.abs(np.diff(np.r_[0.0, positions])))
        gross_parts.append(segment_actual * 10_000.0 * positions)
    gross_bps = np.concatenate(gross_parts)
    turnover = np.concatenate(turnover_parts)
    total_turnover = float(turnover.sum())
    scenarios = []
    for cost in cost_bps:
        net_bps = gross_bps - turnover * cost
        scenarios.append({"assumed_cost_bps_per_unit_turnover": float(cost),
                          "gross_return_bps_per_observation": float(gross_bps.mean()),
                          "net_return_bps_per_observation": float(net_bps.mean()),
                          "cumulative_net_return_bps": float(net_bps.sum()),
                          "total_turnover_units": total_turnover,
                          "turnover_units_per_observation": total_turnover / len(turnover),
                          "observations": int(len(actual))})
    return {"status": "illustrative_only",
            "position_rule": "sign of one-feature linear forecast; -1 short, 0 flat, +1 long",
            "turnover_rule": "absolute position change, including initial transition from flat at each segment boundary",
            "return_proxy": "close-to-close research label converted to basis points; no executable fill model",
            "scenarios": scenarios}


def _evaluation_partitions(frame: pd.DataFrame, evaluation: dict[str, Any]) -> pd.Series:
    """Tag table rows with the evaluation role used by the chronological screen."""
    labels = pd.Series("warmup_purged_or_unscored", index=frame.index, dtype="object")
    if evaluation.get("status") != "completed":
        labels[:] = "not_evaluated"
        return labels
    timestamps = pd.to_datetime(frame["timestamp"], utc=True)
    split = evaluation["split"]
    first_validation = pd.to_datetime(split["validation_start"], utc=True)
    diagnostic_start = pd.to_datetime(split["diagnostic_start"], utc=True)
    labels.loc[timestamps < first_validation] = "development_training"
    for fold in evaluation["folds"]:
        start = pd.to_datetime(fold["validation_start"], utc=True)
        end = pd.to_datetime(fold["validation_end"], utc=True)
        labels.loc[timestamps.between(start, end)] = f"validation_fold_{fold['fold']}"
    labels.loc[timestamps >= diagnostic_start] = "previously_inspected_diagnostic_segment"
    return labels


def _fit_garch11(returns: pd.Series) -> tuple[dict[str, Any], pd.Series]:
    """Compare Gaussian and Student-t GARCH(1,1) in-sample likelihood diagnostics."""
    volatility = pd.Series(np.nan, index=returns.index, dtype=float)
    clean = returns.dropna().astype(float)
    if len(clean) < 100:
        return ({"status": "skipped", "reason": "at least 100 returns are required for GARCH(1,1) estimation"}, volatility)
    values = clean.to_numpy(dtype=float)
    mean = float(values.mean())
    centered = values - mean
    sample_variance = float(np.var(centered, ddof=1))
    if not np.isfinite(sample_variance) or sample_variance <= 0:
        return ({"status": "skipped", "reason": "returns have zero or invalid variance"}, volatility)

    def unpack(theta: np.ndarray) -> tuple[float, float, float]:
        omega = sample_variance * np.exp(np.clip(theta[0], -20, 5))
        alpha = 1 / (1 + np.exp(-np.clip(theta[1], -12, 12)))
        beta_fraction = 1 / (1 + np.exp(-np.clip(theta[2], -12, 12)))
        beta = (1 - alpha) * beta_fraction
        return float(omega), float(alpha), float(beta)

    def conditional_variance(theta: np.ndarray) -> np.ndarray:
        omega, alpha, beta = unpack(theta)
        variance = np.empty(len(centered), dtype=float)
        variance[0] = sample_variance
        for index in range(1, len(centered)):
            variance[index] = omega + alpha * centered[index - 1] ** 2 + beta * variance[index - 1]
        return variance

    def gaussian_nll(theta: np.ndarray) -> float:
        variance = conditional_variance(theta)
        if not np.isfinite(variance).all() or (variance <= 0).any():
            return np.finfo(float).max / 100
        return float(.5 * np.sum(np.log(2 * np.pi) + np.log(variance) + centered ** 2 / variance))

    def student_t_nll(theta: np.ndarray) -> float:
        from scipy.special import gammaln

        variance = conditional_variance(theta[:3])
        degrees = 2 + np.exp(np.clip(theta[3], np.log(.1), np.log(198)))
        if not np.isfinite(variance).all() or (variance <= 0).any():
            return np.finfo(float).max / 100
        constant = gammaln((degrees + 1) / 2) - gammaln(degrees / 2) - .5 * np.log(np.pi * (degrees - 2))
        log_density = constant - .5 * np.log(variance) - ((degrees + 1) / 2) * np.log1p(centered ** 2 / (variance * (degrees - 2)))
        return float(-np.sum(log_density))

    try:
        from scipy.optimize import minimize

        alpha_start, beta_start = .05, .9
        beta_fraction_start = beta_start / (1 - alpha_start)
        initial = np.array([np.log(.05), np.log(alpha_start / (1 - alpha_start)),
                            np.log(beta_fraction_start / (1 - beta_fraction_start))])
        options = {"maxiter": 3000, "ftol": 1e-12}
        gaussian_fit = minimize(gaussian_nll, initial, method="L-BFGS-B",
                                bounds=[(-20, 5), (-12, 12), (-12, 12)], options=options)
        student_fit = minimize(student_t_nll, np.r_[initial, np.log(6)], method="L-BFGS-B",
                               bounds=[(-20, 5), (-12, 12), (-12, 12), (np.log(.1), np.log(198))],
                               options=options)
        n = len(clean)
        fits: dict[str, dict[str, Any]] = {}
        for distribution, fitted, parameter_count in (("gaussian", gaussian_fit, 4), ("student_t", student_fit, 5)):
            if not fitted.success:
                fits[distribution] = {"status": "skipped", "reason": str(fitted.message)}
                continue
            omega, alpha, beta = unpack(fitted.x[:3])
            log_likelihood = -float(fitted.fun)
            row = {"status": "completed", "distribution": distribution, "omega": omega,
                   "alpha_1": alpha, "beta_1": beta, "persistence": alpha + beta,
                   "unconditional_volatility": float(np.sqrt(omega / (1 - alpha - beta))),
                   "log_likelihood": log_likelihood, "aic": 2 * parameter_count - 2 * log_likelihood,
                   "bic": np.log(n) * parameter_count - 2 * log_likelihood, "converged": True}
            if distribution == "student_t":
                row["degrees_of_freedom"] = float(2 + np.exp(fitted.x[3]))
            fits[distribution] = row
        completed = [row for row in fits.values() if row.get("status") == "completed"]
        if not completed:
            return ({"status": "skipped", "reason": "neither GARCH optimizer converged", "models": fits}, volatility)
        selected = min(completed, key=lambda row: row["bic"])
        fitted = gaussian_fit if selected["distribution"] == "gaussian" else student_fit
        variance = conditional_variance(fitted.x[:3])
        volatility.loc[clean.index] = np.sqrt(variance)
        return ({"status": "completed", "model": f"{selected['distribution']} GARCH(1,1) on demeaned native log returns",
                 "observations": n, "mean_return": mean, **selected, "models": fits,
                 "distribution_comparison": {"criterion": "minimum in-sample BIC",
                                             "selected_distribution": selected["distribution"],
                                             "interpretation": "descriptive in-sample comparison; not an out-of-sample distribution selection"},
                 "limitations": ["in-sample volatility diagnostic; not an out-of-sample forecast or candidate trading feature",
                                 "distribution choice is in-sample; parameter uncertainty and robust standard errors are not reported",
                                 "feed units and timestamp availability remain unverified"]}, volatility)
    except Exception as exc:
        return ({"status": "skipped", "reason": f"GARCH(1,1) estimation failed: {exc}"}, volatility)


def _holm_adjust_garch_folds(folds: list[dict[str, Any]]) -> None:
    family = [{"status": fold.get("status"),
               "validation_loss_p_value": fold.get("qlike_improvement_p_value")} for fold in folds]
    _holm_adjust(family)
    for fold, adjusted in zip(folds, family):
        fold["qlike_improvement_adjustment_input_p_value"] = adjusted["holm_adjustment_input_p_value"]
        fold["qlike_improvement_adjustment_input_status"] = adjusted["holm_adjustment_input_status"]
        fold["qlike_improvement_p_value_holm"] = adjusted["validation_loss_p_value_holm"]


def _garch_volatility_walk_forward(frame: pd.DataFrame,
                                   folds: list[tuple[pd.DataFrame, pd.DataFrame]],
                                   horizon: int) -> dict[str, Any]:
    """Compare one-step GARCH variance forecasts with a training variance baseline."""
    if horizon != 1:
        return {"status": "skipped", "reason": "GARCH variance scoring currently requires a one-observation target horizon"}
    ordered = frame.sort_values("timestamp", kind="stable").reset_index(drop=True)
    returns = np.log(ordered["close"] / ordered["close"].shift(1)).to_numpy(dtype=float)
    timestamps = pd.to_datetime(ordered["timestamp"], utc=True)
    timestamp_position = {timestamp: index for index, timestamp in enumerate(timestamps)}
    folds_result = []
    for fold_index, (train, validation) in enumerate(folds, start=1):
        train_end = pd.to_datetime(train["timestamp"].max(), utc=True)
        training_returns = pd.Series(returns[timestamps <= train_end]).dropna().reset_index(drop=True)
        fitted, _ = _fit_garch11(training_returns)
        if fitted.get("status") != "completed":
            folds_result.append({"fold": fold_index, "status": "skipped", "reason": fitted.get("reason", "GARCH fit failed")})
            continue
        sample_variance = float(training_returns.var(ddof=1))
        centered = np.nan_to_num(returns - fitted["mean_return"], nan=0.0, posinf=0.0, neginf=0.0)
        conditional_variance = np.empty(len(returns), dtype=float)
        conditional_variance[0] = sample_variance
        for index in range(1, len(returns)):
            conditional_variance[index] = (fitted["omega"] + fitted["alpha_1"] * centered[index - 1] ** 2 +
                                           fitted["beta_1"] * conditional_variance[index - 1])
        origins = [timestamp_position.get(pd.to_datetime(timestamp, utc=True))
                   for timestamp in validation["timestamp"]]
        usable = [(row_index, origin) for row_index, origin in enumerate(origins)
                  if origin is not None and origin + 1 < len(returns) and
                  np.isfinite(validation.iloc[row_index][f"future_log_return_{horizon}"])]
        if len(usable) < 10:
            folds_result.append({"fold": fold_index, "status": "skipped", "reason": "fewer than 10 aligned one-step volatility targets"})
            continue
        actual = np.array([validation.iloc[row_index][f"future_log_return_{horizon}"] for row_index, _ in usable], dtype=float)
        forecast = np.array([conditional_variance[origin + 1] for _, origin in usable], dtype=float)
        forecast = np.maximum(forecast, np.finfo(float).tiny)
        baseline_variance = max(sample_variance, np.finfo(float).tiny)
        model_losses = np.log(forecast) + actual ** 2 / forecast
        baseline_losses = np.log(baseline_variance) + actual ** 2 / baseline_variance
        improvement_series = baseline_losses - model_losses
        model_qlike = float(model_losses.mean())
        baseline_qlike = float(baseline_losses.mean())
        hac_lags = min(20, max(1, int(len(improvement_series) ** .25)))
        hac_statistic, hac_p_value = _hac_mean_test(improvement_series, hac_lags)
        folds_result.append({"fold": fold_index, "status": "completed", "distribution": fitted["distribution"],
                             "training_rows": int(len(training_returns)), "validation_rows": int(len(actual)),
                             "garch_qlike": model_qlike, "training_variance_baseline_qlike": baseline_qlike,
                             "qlike_improvement": baseline_qlike - model_qlike,
                             "qlike_improvement_hac_lags": hac_lags,
                             "qlike_improvement_hac_statistic": _safe_float(hac_statistic),
                             "qlike_improvement_p_value": _safe_float(hac_p_value),
                             "persistence": fitted["persistence"],
                             "validation_start": validation["timestamp"].iloc[0].isoformat(),
                             "validation_end": validation["timestamp"].iloc[-1].isoformat()})
    completed = [row for row in folds_result if row["status"] == "completed"]
    _holm_adjust_garch_folds(folds_result)
    return {"status": "completed" if completed else "skipped", "target": "next_observation_squared_log_return",
            "scoring_rule": "QLIKE = log(forecast variance) + realized squared return / forecast variance; lower is better",
            "inference": "per-fold HAC normal approximation of paired QLIKE improvement; Holm adjusted across all configured folds, with unavailable p-values counted as 1.0; exploratory on previously inspected history",
            "selection_policy": "GARCH distribution is selected by training-only BIC separately inside each fold; no validation/diagnostic segment is used to fit parameters",
            "folds": folds_result,
            "limitations": ["one-step conditional variance diagnostic only", "recursive volatility state uses actually observed prior returns during validation",
                            "no robust parameter uncertainty or executable trading interpretation"]}


def _volatility_regime_metrics(train: pd.DataFrame, validation: pd.DataFrame,
                               actual: np.ndarray, prediction: np.ndarray,
                               baseline_prediction: np.ndarray) -> dict[str, Any]:
    """Compute validation loss by state using a threshold learned on fold training data."""
    column = "volatility_20"
    if column not in train or column not in validation:
        return {"status": "skipped", "reason": "volatility_20 is unavailable"}
    threshold = float(train[column].quantile(.75))
    high = validation[column].to_numpy(dtype=float) > threshold
    states = {}
    for name, mask in (("low_or_normal", ~high), ("high_volatility", high)):
        count = int(mask.sum())
        states[name] = {"validation_rows": count,
                        "model_rmse": float(np.sqrt(np.mean((actual[mask] - prediction[mask]) ** 2))) if count else None,
                        "training_mean_baseline_rmse": float(np.sqrt(np.mean((actual[mask] - baseline_prediction[mask]) ** 2))) if count else None,
                        "improvement_vs_baseline": (float(np.sqrt(np.mean((actual[mask] - baseline_prediction[mask]) ** 2)) -
                                                           np.sqrt(np.mean((actual[mask] - prediction[mask]) ** 2))) if count else None)}
    return {"status": "completed", "threshold_feature": column, "threshold_quantile": .75,
            "threshold_value_from_training_only": threshold,
            "state_rule": "high_volatility when validation volatility_20 exceeds the training-fold 75th percentile",
            "states": states}


def _volatility_regime_diagnostics(frame: pd.DataFrame) -> dict[str, Any]:
    """Summarize persistence of the existing past-only high-volatility state."""
    required = {"timestamp", "volatility_20", "high_volatility_regime"}
    if not required.issubset(frame.columns):
        return {"status": "skipped", "reason": "past-only volatility state fields are unavailable"}
    rows = frame[["timestamp", "volatility_20", "high_volatility_regime"]].dropna().sort_values("timestamp", kind="stable").copy()
    if rows.empty:
        return {"status": "skipped", "reason": "no rows have an available past-only volatility state"}
    rows["state"] = np.where(rows["high_volatility_regime"] > 0, "high_volatility", "low_or_normal")
    state_names = ("low_or_normal", "high_volatility")
    state_counts = rows["state"].value_counts().reindex(state_names, fill_value=0)
    transitions = {source: {target: 0 for target in state_names} for source in state_names}
    for previous, current in zip(rows["state"].iloc[:-1], rows["state"].iloc[1:]):
        transitions[str(previous)][str(current)] += 1
    episode_id = rows["state"].ne(rows["state"].shift()).cumsum()
    episodes = rows.assign(episode_id=episode_id).groupby("episode_id", sort=False).agg(
        state=("state", "first"), observations=("state", "size"), start=("timestamp", "first"), end=("timestamp", "last"))
    episodes["elapsed_calendar_days"] = (episodes["end"] - episodes["start"]).dt.total_seconds() / 86400
    persistence = {}
    for state in state_names:
        state_episodes = episodes.loc[episodes["state"].eq(state)]
        lengths = state_episodes["observations"]
        elapsed = state_episodes["elapsed_calendar_days"]
        persistence[state] = {"episode_count": int(len(state_episodes)),
                              "mean_episode_observations": _safe_float(lengths.mean()) if len(lengths) else None,
                              "median_episode_observations": _safe_float(lengths.median()) if len(lengths) else None,
                              "max_episode_observations": int(lengths.max()) if len(lengths) else None,
                              "median_episode_elapsed_calendar_days": _safe_float(elapsed.median()) if len(elapsed) else None}
    return {"status": "completed", "definition": "high volatility when prior 20-observation sample volatility exceeds its trailing 75th percentile from up to 252 earlier observed volatility values (minimum 60); otherwise low/normal",
            "interpretation": "Descriptive persistence summary only; the quantile state is not a formal latent-state or structural-break model.",
            "observations": int(len(rows)), "date_start": rows["timestamp"].min().isoformat(),
            "date_end": rows["timestamp"].max().isoformat(),
            "state_counts": {state: int(state_counts[state]) for state in state_names},
            "state_fractions": {state: float(state_counts[state] / len(rows)) for state in state_names},
            "adjacent_observation_transition_counts": transitions,
            "episode_persistence": persistence}


def _variance_break_diagnostics(frame: pd.DataFrame, min_segment: int = 60) -> dict[str, Any]:
    """Locate the strongest single variance shift descriptively; do not infer a p-value."""
    returns = np.log(frame["close"] / frame["close"].shift(1))
    valid = returns.notna() & frame["timestamp"].notna()
    values = returns.loc[valid].to_numpy(dtype=float) ** 2
    timestamps = frame.loc[valid, "timestamp"].reset_index(drop=True)
    if min_segment < 2:
        raise ValueError("min_segment must be >= 2")
    if len(values) < min_segment * 2:
        return {"status": "skipped", "reason": f"at least {min_segment * 2} returns are required"}
    overall_mean = float(values.mean())
    centered = values - overall_mean
    bridge = np.cumsum(centered)
    candidates = np.arange(min_segment, len(values) - min_segment + 1)
    candidate_scores = bridge[candidates - 1]
    best_position = int(np.argmax(np.abs(candidate_scores)))
    split = int(candidates[best_position])
    left, right = values[:split], values[split:]
    left_mean, right_mean = float(left.mean()), float(right.mean())
    variance = float(values.var(ddof=1))
    normalized_cusum = (float(abs(candidate_scores[best_position]) / np.sqrt(len(values) * variance))
                        if variance > 0 else None)
    return {"status": "completed", "method": "maximum absolute centered CUSUM of squared native log returns with one candidate split",
            "observations": int(len(values)), "minimum_segment_observations": int(min_segment),
            "candidate_split_before_timestamp": timestamps.iloc[split].isoformat(),
            "left_observations": int(len(left)), "right_observations": int(len(right)),
            "left_mean_squared_return": left_mean, "right_mean_squared_return": right_mean,
            "right_to_left_mean_squared_return_ratio": _safe_float(right_mean / left_mean) if left_mean > 0 else None,
            "maximum_absolute_centered_cusum": float(abs(candidate_scores[best_position])),
            "standardized_cusum_descriptive_statistic": normalized_cusum,
            "inference": "No p-value reported: serial dependence/volatility clustering and single-break date search invalidate a naive iid interpretation; candidate date is exploratory, not a confirmed break."}


def _stationarity(returns: pd.Series) -> tuple[dict[str, Any], list[str]]:
    warnings: list[str] = []
    try:
        from statsmodels.tsa.stattools import adfuller, kpss
        from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

        clean = returns.dropna().astype(float)
        if len(clean) < 40:
            raise ValueError("at least 40 returns are required")
        with python_warnings.catch_warnings(record=True) as caught:
            python_warnings.simplefilter("always")
            adf = adfuller(clean, autolag="AIC", result_object=False)
            with np.errstate(invalid="ignore"):
                kpss_result = kpss(clean, regression="c", nlags="auto", result_object=False)
            max_lag = min(20, max(1, len(clean) // 5))
            lb = acorr_ljungbox(clean ** 2, lags=[lag for lag in (5, 10, 20) if lag <= len(clean) // 5], return_df=True)
            arch = het_arch(clean, nlags=max_lag, result_object=False)
        warnings.extend(f"Stationarity/volatility diagnostic warning: {item.message}" for item in caught)
        lb_hypotheses = [{"lag": int(lag), "raw_p_value": _safe_float(row.lb_pvalue),
                          "validation_loss_p_value": _safe_float(row.lb_pvalue)}
                         for lag, row in lb.iterrows()]
        _holm_adjust(lb_hypotheses)
        lb_by_lag = {str(item["lag"]): {
            "statistic": _safe_float(lb.loc[item["lag"], "lb_stat"]),
            "p_value": item["raw_p_value"],
            "p_value_holm": item["validation_loss_p_value_holm"],
            "adjustment_input_p_value": item["holm_adjustment_input_p_value"],
            "adjustment_input_status": item["holm_adjustment_input_status"],
        } for item in lb_hypotheses}
        return ({"ADF": {"statistic": _safe_float(adf[0]), "p_value": _safe_float(adf[1]), "null": "unit root"},
                 "KPSS": {"statistic": _safe_float(kpss_result[0]), "p_value": _safe_float(kpss_result[1]), "null": "level stationarity"},
                 "Ljung_Box_squared_returns": lb_by_lag,
                 "multiple_testing_adjustments": {"Ljung_Box_squared_returns": {
                     "adjustment": "Holm-Bonferroni",
                     "family_scope": "all configured Ljung-Box tests of squared returns at the listed lags in this run",
                     "hypothesis_count": len(lb_hypotheses),
                     "unavailable_p_values_counted_as_one": sum(item["raw_p_value"] is None for item in lb_hypotheses),
                     "hypotheses": [{"lag": item["lag"], "raw_p_value": item["raw_p_value"],
                                     "adjustment_input_p_value": item["holm_adjustment_input_p_value"],
                                     "adjustment_input_status": item["holm_adjustment_input_status"],
                                     "holm_adjusted_p_value": item["validation_loss_p_value_holm"]}
                                    for item in lb_hypotheses],
                     "limitations": ["adjustment is limited to configured squared-return Ljung-Box lags in this run; it does not correct other diagnostics or prior adaptive inspection"]}},
                 "ARCH_LM": {"statistic": _safe_float(arch[0]), "p_value": _safe_float(arch[1]), "lags": max_lag}}, warnings)
    except ImportError:
        warnings.append("Stationarity tests skipped: statsmodels is not installed")
        return ({}, warnings)
    except Exception as exc:  # Diagnostics may be undefined for short or degenerate samples.
        warnings.append(f"Stationarity tests skipped: {exc}")
        return ({}, warnings)


def _evaluate(frame: pd.DataFrame, horizon: int, feature_names: list[str]) -> dict[str, Any]:
    """Expanding walk-forward validation followed by a chronological final segment."""
    target = f"future_log_return_{horizon}"
    rows = frame.dropna(subset=feature_names + [target]).reset_index(drop=True)
    if len(rows) < 30:
        return {"status": "skipped", "reason": "fewer than 30 complete feature/label rows"}
    n = len(rows)
    initial_train_end, diagnostic_start = int(n * .6), int(n * .8)
    diagnostic = rows.iloc[diagnostic_start:]
    validation_blocks = [block for block in np.array_split(np.arange(initial_train_end, diagnostic_start), 3) if len(block)]
    folds = []
    fold_purge_stats = []
    for block_index, block in enumerate(validation_blocks):
        start, end = int(block[0]), int(block[-1] + 1)
        raw_train = rows.iloc[:start]
        validation = rows.iloc[start:end]
        # Purge by actual target intervals: complete-case rows can be non-consecutive.
        validation_label_start = validation["label_start"].min()
        train = raw_train.loc[raw_train["label_end"] < validation_label_start]
        next_start_index = (int(validation_blocks[block_index + 1][0])
                            if block_index + 1 < len(validation_blocks) else diagnostic_start)
        next_label_start = rows.iloc[next_start_index]["label_start"]
        raw_validation_count = len(validation)
        validation = validation.loc[validation["label_end"] < next_label_start]
        if train.empty or validation.empty:
            continue
        folds.append((train, validation))
        fold_purge_stats.append({"purged_training_rows": int(len(raw_train) - len(train)),
                                 "purged_validation_rows": int(raw_validation_count - len(validation))})
    final_train = rows.iloc[:diagnostic_start]
    final_train = final_train.loc[final_train["label_end"] < diagnostic["label_start"].min()]
    if not folds or final_train.empty or diagnostic.empty:
        return {"status": "skipped", "reason": "insufficient rows after expanding folds and overlap purging"}

    def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
        return float(np.sqrt(np.mean((actual - predicted) ** 2)))

    validation_actual = np.concatenate([valid[target].to_numpy(dtype=float) for _, valid in folds])
    validation_baseline = np.concatenate([
        np.full(len(valid), float(train[target].mean())) for train, valid in folds
    ])
    final_baseline_mean = float(final_train[target].mean())
    diagnostic_actual = diagnostic[target].to_numpy(dtype=float)
    no_change_validation_rmse = rmse(validation_actual, np.zeros(len(validation_actual)))
    no_change_train_rmse = rmse(final_train[target].to_numpy(), np.zeros(len(final_train)))
    no_change_diagnostic_rmse = rmse(diagnostic_actual, np.zeros(len(diagnostic)))
    result: dict[str, Any] = {
        "status": "completed",
        "target": target,
        "target_definition": f"log(close[t+{horizon}] / close[t]); origin at close[t], label starts at next observation",
        "label_interpretation": "Close-to-close research label; attainable execution prices and trading returns are not modeled.",
        "execution_timing_assumption": {"signal_origin": "current observation close at t",
                                        "label_interval": f"(t, t+{horizon}] native observations",
                                        "execution_delay": "not modeled",
                                        "limitation": "The close at t may not be attainable after feature calculation; no next-open/next-bar fill series is available, so this target is not executable P&L."},
        "split": {"method": "three expanding chronological validation folds with label-interval purging; final chronological segment excluded from ranking",
                  "train_rows_final_fit": int(len(final_train)), "validation_rows_total": int(len(validation_actual)), "diagnostic_rows": int(len(diagnostic)),
                  "train_end": final_train["timestamp"].iloc[-1].isoformat(),
                  "validation_start": folds[0][1]["timestamp"].iloc[0].isoformat(),
                  "validation_end": folds[-1][1]["timestamp"].iloc[-1].isoformat(),
                  "diagnostic_start": diagnostic["timestamp"].iloc[0].isoformat(),
                  "last_validation_label_end": folds[-1][1]["label_end"].max().isoformat(),
                  "first_diagnostic_label_start": diagnostic["label_start"].min().isoformat()},
        "purge_observations": horizon,
        "purging": {"method": "remove rows unless label_end < next split label_start",
                    "nominal_horizon_observations": horizon,
                    "note": "purged row count is data-dependent when complete-case feature rows are non-consecutive"},
        "folds": [{"fold": index + 1, "train_rows": int(len(train)), "validation_rows": int(len(valid)),
                   "train_end": train["timestamp"].iloc[-1].isoformat(),
                   "train_label_end": train["label_end"].max().isoformat(),
                   "validation_start": valid["timestamp"].iloc[0].isoformat(),
                   "validation_label_start": valid["label_start"].min().isoformat(),
                   "validation_end": valid["timestamp"].iloc[-1].isoformat(),
                   "validation_label_end": valid["label_end"].max().isoformat(),
                   "training_feature_redundancy": _highly_correlated_pairs(train, feature_names),
                   **fold_purge_stats[index]}
                  for index, (train, valid) in enumerate(folds)],
        "baseline": {"type": "training mean return, refit at each fold",
                     "validation_rmse": rmse(validation_actual, validation_baseline),
                     "train_rmse": rmse(final_train[target].to_numpy(), np.full(len(final_train), final_baseline_mean)),
                     "diagnostic_rmse": rmse(diagnostic_actual, np.full(len(diagnostic), final_baseline_mean))},
        "no_change_baseline": {"type": "zero forward return", "validation_rmse": no_change_validation_rmse,
                                "train_rmse": no_change_train_rmse, "diagnostic_rmse": no_change_diagnostic_rmse},
        "ranking_basis": "pooled expanding walk-forward validation RMSE improvement over fold-specific training-mean baseline; final segment is not used for ranking",
        "validation_loss_test": "two-sided normal approximation HAC test of the mean paired squared-error improvement",
        "cost_sensitivity_assumptions": {"cost_grid_bps_per_unit_turnover": [0, 1, 5, 10, 20],
                                         "position_rule": "sign of the fitted univariate forecast; -1/0/+1",
                                         "limitation": "Illustrative turnover and cost scenarios only; feed units, spread, slippage, funding, fills, and execution times are unavailable.",
                                         "overlapping_label_warning": "For horizon > 1, adjacent close-to-close labels overlap; summing per-observation returns is not portfolio P&L and may double-count exposure."},
        "features": [],
        "limitations": ["the final segment was previously inspected in project EDA and is not a genuinely untouched holdout",
                        "cost scenarios use assumed basis-point costs and close-to-close labels, not realized execution returns",
                        "for horizons greater than one, labels overlap and summed cost scenarios can double-count exposure; they are not portfolio P&L",
                        "predictive results are descriptive and not PIT-certified"],
    }
    for name in feature_names:
        valid_predictions = []
        fold_feature_rows = []
        failed = None
        for train, valid in folds:
            x_train = train[name].to_numpy(dtype=float)
            x_valid = valid[name].to_numpy(dtype=float)
            x_mean, x_std = float(x_train.mean()), float(x_train.std())
            if x_std == 0 or not np.isfinite(x_std):
                failed = "constant in at least one fold training split"
                break
            design = np.column_stack([np.ones(len(x_train)), (x_train - x_mean) / x_std])
            coefficients = np.linalg.lstsq(design, train[target].to_numpy(dtype=float), rcond=None)[0]
            prediction = coefficients[0] + ((x_valid - x_mean) / x_std) * coefficients[1]
            valid_predictions.append(prediction)
            valid_actual = valid[target].to_numpy(dtype=float)
            baseline_prediction = np.full(len(valid), float(train[target].mean()))
            baseline_fold_rmse = rmse(valid_actual, baseline_prediction)
            feature_fold_rmse = rmse(valid[target].to_numpy(), prediction)
            fold_feature_rows.append({"train_rows": int(len(train)), "validation_rows": int(len(valid)),
                                      "validation_rmse": feature_fold_rmse, "baseline_rmse": baseline_fold_rmse,
                                      "improvement_vs_baseline": baseline_fold_rmse - feature_fold_rmse,
                                      "volatility_regime_metrics": _volatility_regime_metrics(
                                          train, valid, valid_actual, prediction, baseline_prediction)})
        if failed:
            result["features"].append({"feature": name, "status": "skipped", "reason": failed})
            continue
        x_train = final_train[name].to_numpy(dtype=float)
        x_diagnostic = diagnostic[name].to_numpy(dtype=float)
        x_mean, x_std = float(x_train.mean()), float(x_train.std())
        if x_std == 0 or not np.isfinite(x_std):
            result["features"].append({"feature": name, "status": "skipped", "reason": "constant in final training split"})
            continue
        final_design = np.column_stack([np.ones(len(x_train)), (x_train - x_mean) / x_std])
        final_coefficients = np.linalg.lstsq(final_design, final_train[target].to_numpy(dtype=float), rcond=None)[0]
        diagnostic_prediction = final_coefficients[0] + ((x_diagnostic - x_mean) / x_std) * final_coefficients[1]
        pooled_validation_prediction = np.concatenate(valid_predictions)
        validation_rmse = rmse(validation_actual, pooled_validation_prediction)
        train_rmse = rmse(final_train[target].to_numpy(), final_design @ final_coefficients)
        diagnostic_rmse = rmse(diagnostic_actual, diagnostic_prediction)
        loss_improvement = (validation_actual - validation_baseline) ** 2 - (validation_actual - pooled_validation_prediction) ** 2
        regime_states = {}
        for state in ("low_or_normal", "high_volatility"):
            state_folds = [fold["volatility_regime_metrics"]["states"][state]
                           for fold in fold_feature_rows
                           if fold.get("volatility_regime_metrics", {}).get("status") == "completed" and
                           fold["volatility_regime_metrics"]["states"][state]["validation_rows"] > 0]
            observations = sum(item["validation_rows"] for item in state_folds)
            regime_states[state] = {"folds_with_observations": len(state_folds),
                                    "validation_rows": observations,
                                    "weighted_improvement_vs_baseline": (
                                        sum(item["improvement_vs_baseline"] * item["validation_rows"] for item in state_folds) / observations
                                        if observations else None),
                                    "folds_with_positive_improvement": sum(item["improvement_vs_baseline"] > 0 for item in state_folds)}
        validation_segments = [(valid[target].to_numpy(dtype=float), prediction)
                               for (_, valid), prediction in zip(folds, valid_predictions)]
        validation_cost_sensitivity = _cost_sensitivity(validation_actual, pooled_validation_prediction,
                                                        segments=validation_segments)
        diagnostic_cost_sensitivity = _cost_sensitivity(diagnostic_actual, diagnostic_prediction)
        hac_lags = min(20, max(horizon, int(len(loss_improvement) ** .25)))
        hac_statistic, hac_p_value = _hac_mean_test(loss_improvement, hac_lags)
        result["features"].append({"feature": name, "status": "completed", "train_rmse": train_rmse, "validation_rmse": validation_rmse,
                                   "validation_improvement_vs_baseline": result["baseline"]["validation_rmse"] - validation_rmse,
                                   "validation_improvement_vs_no_change": no_change_validation_rmse - validation_rmse,
                                   "diagnostic_rmse": diagnostic_rmse, "folds": fold_feature_rows,
                                   "volatility_regime_stability": {"state_definition": "per-fold training-only 75th percentile of prior volatility_20",
                                                                   "states": regime_states,
                                                                   "interpretation": "descriptive validation stability; low/high state membership uses lagged volatility only"},
                                   "cost_sensitivity": {"validation": validation_cost_sensitivity,
                                                        "previously_inspected_diagnostic_segment": diagnostic_cost_sensitivity},
                                   "folds_with_positive_improvement": sum(row["improvement_vs_baseline"] > 0 for row in fold_feature_rows),
                                   "fold_count": len(fold_feature_rows), "validation_mean_squared_error_improvement": _safe_float(loss_improvement.mean()),
                                   "validation_hac_lags": hac_lags, "validation_loss_hac_statistic": _safe_float(hac_statistic),
                                   "validation_loss_p_value": _safe_float(hac_p_value), "validation_loss_p_value_holm": None})
    result["features"].sort(key=lambda item: item.get("validation_improvement_vs_baseline", -np.inf), reverse=True)
    _holm_adjust(result["features"])
    effective_p_count = sum(item.get("validation_loss_p_value") is not None for item in result["features"])
    result["multiple_testing"] = {
        "adjustment": "Holm-Bonferroni step-down",
        "family_scope": "all candidate feature hypotheses supplied to this one _evaluate call at the configured target and horizon",
        "candidate_hypothesis_count": len(result["features"]),
        "reported_raw_p_value_count": effective_p_count,
        "unavailable_p_values_counted_as_one": len(result["features"]) - effective_p_count,
        "hypotheses": [{"feature": item["feature"], "status": item["status"],
                        "raw_p_value": item.get("validation_loss_p_value"),
                        "adjustment_input_p_value": item["holm_adjustment_input_p_value"],
                        "adjustment_input_status": item["holm_adjustment_input_status"],
                        "holm_adjusted_p_value": item.get("validation_loss_p_value_holm")}
                       for item in result["features"]],
        "limitations": ["prior exploratory runs, alternative horizons/configurations, and hypotheses not passed to this call are outside this family",
                        "repeated inspection and researcher degrees of freedom remain; adjusted p-values are exploratory, not confirmatory"]}
    result["tested_search_space"] = {"target": target, "horizon_native_observations": horizon,
                                     "candidate_features": list(feature_names),
                                     "candidate_count": len(feature_names),
                                     "validation_design": "three expanding chronological folds; actual label intervals purged",
                                     "primary_test": "two-sided HAC test of paired validation squared-error improvement over fold-specific training-mean baseline",
                                     "baselines": ["fold-specific training mean", "zero return"],
                                     "cost_scenarios_bps_per_unit_turnover": [0, 1, 5, 10, 20],
                                     "multiple_testing_adjustment": "Holm-Bonferroni across every candidate listed here; unavailable p-values use 1.0",
                                     "excluded_source_hypotheses": [],
                                     "scope_limitation": "per-run and per-horizon family only; historical runs/horizons are not jointly corrected"}
    result["multiple_testing_note"] = (f"Holm adjustment (Holm-Bonferroni) applied across all {len(result['features'])} declared candidate hypotheses; "
                                       f"{len(result['features']) - effective_p_count} unavailable p-values counted as 1.0. "
                                       "Adjustment is per-run/per-horizon only; inference remains exploratory.")
    result["garch_volatility_oos"] = _garch_volatility_walk_forward(frame, folds, horizon)
    return result


def _evaluate_external_holdout(development: pd.DataFrame, external: pd.DataFrame,
                               feature_names: list[str], horizon: int,
                               embargo_native_observations: int = 0) -> dict[str, Any]:
    """Score once; retain label purge and add a native-origin embargo before holdout."""
    if (not isinstance(embargo_native_observations, int) or isinstance(embargo_native_observations, bool)
            or embargo_native_observations < 0):
        raise ValueError("embargo_native_observations must be a non-negative integer")
    target = f"future_log_return_{horizon}"
    if external.empty:
        return {"status": "skipped", "reason": "external holdout has no rows",
                "embargo_native_observations": embargo_native_observations,
                "embargoed_native_origin_rows": 0}
    holdout_start = external["timestamp"].min()
    purge_eligible_origins = (development.loc[(development["timestamp"] < holdout_start) &
                                               (development["label_end"] < holdout_start), "timestamp"]
                              .drop_duplicates().sort_values(kind="stable"))
    embargoed_origins = set(purge_eligible_origins.tail(embargo_native_observations)) if embargo_native_observations else set()
    actual_embargoed_rows = len(embargoed_origins)
    results = []
    for name in feature_names:
        train = development.dropna(subset=[name, target]).copy()
        train = train.loc[(train["label_end"] < holdout_start) & ~train["timestamp"].isin(embargoed_origins)]
        test = external.dropna(subset=[name, target]).copy()
        if len(train) < 30 or len(test) < 10:
            results.append({"feature": name, "status": "skipped",
                            "reason": "requires at least 30 development rows and 10 labeled external rows",
                            "development_rows": int(len(train)), "holdout_rows": int(len(test)),
                            "embargoed_native_origin_rows": actual_embargoed_rows})
            continue
        x_train = train[name].to_numpy(dtype=float)
        x_test = test[name].to_numpy(dtype=float)
        x_mean, x_std = float(x_train.mean()), float(x_train.std())
        if x_std == 0 or not np.isfinite(x_std):
            results.append({"feature": name, "status": "skipped", "reason": "constant in development sample",
                            "embargoed_native_origin_rows": actual_embargoed_rows})
            continue
        design = np.column_stack([np.ones(len(x_train)), (x_train - x_mean) / x_std])
        coefficients = np.linalg.lstsq(design, train[target].to_numpy(dtype=float), rcond=None)[0]
        prediction = coefficients[0] + ((x_test - x_mean) / x_std) * coefficients[1]
        actual = test[target].to_numpy(dtype=float)
        baseline = np.full(len(test), float(train[target].mean()))
        rmse = lambda predicted: float(np.sqrt(np.mean((actual - predicted) ** 2)))
        results.append({"feature": name, "status": "scored_once_no_selection",
                        "development_rows": int(len(train)), "holdout_rows": int(len(test)),
                        "embargoed_native_origin_rows": actual_embargoed_rows,
                        "development_end": train["timestamp"].max().isoformat(),
                        "holdout_start": test["timestamp"].min().isoformat(),
                        "holdout_end": test["timestamp"].max().isoformat(),
                        "model_rmse": rmse(prediction), "training_mean_baseline_rmse": rmse(baseline),
                        "zero_return_baseline_rmse": rmse(np.zeros(len(test))),
                        "cost_sensitivity": _cost_sensitivity(actual, prediction)})
    scored = [item for item in results if item["status"] == "scored_once_no_selection"]
    return {"status": "completed" if scored else "skipped",
            "purpose": "final diagnostic only; do not use to choose, tune, or reorder features",
            "target": target, "holdout_start": holdout_start.isoformat(),
            "embargo_native_observations": embargo_native_observations,
            "embargoed_native_origin_rows": actual_embargoed_rows,
            "features": results,
            "limitation": "A separate input path and later timestamps do not prove that the holdout was never previously inspected."}


def _plot(figures: dict[str, Any], path: Path, skipped: list[dict[str, str]], filename: str, title: str) -> None:
    try:
        fig, ax = plt.subplots(figsize=(9, 5))
        figures[filename](ax)
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(path / filename, dpi=140)
        plt.close(fig)
    except Exception as exc:
        plt.close("all")
        skipped.append({"analysis": filename, "reason": str(exc)})


def _make_figures(frame: pd.DataFrame, returns: pd.Series, config: EDAConfig, path: Path) -> tuple[list[str], list[dict[str, str]]]:
    generated: list[str] = []
    skipped: list[dict[str, str]] = []

    def save(name: str, title: str, draw: Any, xlabel: str, ylabel: str) -> None:
        before = (path / name).exists()
        def labelled(ax: Any) -> None:
            draw(ax)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
        _plot({name: labelled}, path, skipped, name, title)
        if (path / name).exists() and not before:
            generated.append(name)

    asset_label = config.asset or "selected asset"
    save("close_series.png", f"{asset_label} close series (native observations)", lambda ax: ax.plot(frame["timestamp"], frame["close"]),
         "Date label (normalized to UTC)", "Close price (source unit unverified)")
    if returns.notna().sum() >= 2:
        save("returns_distribution.png", f"{asset_label} log return distribution", lambda ax: ax.hist(returns.dropna(), bins=60, density=True, alpha=.8),
             "Log return (decimal)", "Density")
    else:
        skipped.append({"analysis": "returns_distribution.png", "reason": "fewer than two valid returns"})
    if returns.notna().sum() >= 8:
        theoretical, observed = stats.probplot(returns.dropna(), dist="norm", fit=False)
        slope, intercept, _ = stats.probplot(returns.dropna(), dist="norm", fit=True)[1]
        save("returns_qq.png", f"{asset_label} log returns versus normal quantiles",
             lambda ax: (ax.scatter(theoretical, observed, s=10, alpha=.6),
                         ax.plot(theoretical, intercept + slope * np.asarray(theoretical), color="red")),
             "Theoretical normal quantile", "Observed log return (decimal)")
    else:
        skipped.append({"analysis": "returns_qq.png", "reason": "fewer than eight valid returns"})
    if returns.notna().sum() >= config.rolling_window:
        rolling = returns.rolling(config.rolling_window, min_periods=config.rolling_window).std()
        save("rolling_volatility.png", f"{asset_label} rolling return volatility ({config.rolling_window} native observations)", lambda ax: ax.plot(frame["timestamp"], rolling),
             "Date label (normalized to UTC)", "Std. dev. of log returns (decimal)")
    else:
        skipped.append({"analysis": "rolling_volatility.png", "reason": f"fewer than {config.rolling_window} returns"})
    regime_volatility = returns.shift(1).rolling(20, min_periods=20).std(ddof=1)
    regime_threshold = regime_volatility.shift(1).rolling(252, min_periods=60).quantile(.75)
    if regime_threshold.notna().any():
        def draw_regimes(ax: Any) -> None:
            ax.plot(frame["timestamp"], regime_volatility, label="20-observation volatility")
            ax.plot(frame["timestamp"], regime_threshold, label="prior 252-observation 75th percentile")
            ax.fill_between(frame["timestamp"], regime_volatility, regime_threshold,
                            where=regime_volatility.gt(regime_threshold), alpha=.2, label="high-volatility state")
            ax.legend()
        save("volatility_regimes.png", f"{asset_label} past-only volatility states", draw_regimes,
             "Date label (normalized to UTC)", "Std. dev. of log returns (decimal)")
    else:
        skipped.append({"analysis": "volatility_regimes.png", "reason": "at least 60 prior rolling-volatility observations are required"})
    clean = returns.dropna().to_numpy(dtype=float)
    if len(clean) >= 3:
        max_lag = min(40, len(clean) - 1)
        centered = clean - clean.mean()
        denom = float(np.dot(centered, centered))
        acf = [float(np.dot(centered[:-lag], centered[lag:]) / denom) if denom else np.nan for lag in range(1, max_lag + 1)]
        save("acf_returns.png", f"{asset_label} return autocorrelation", lambda ax: ax.bar(np.arange(1, max_lag + 1), acf),
             "Lag (native observations)", "Autocorrelation")
    else:
        skipped.append({"analysis": "acf_returns.png", "reason": "fewer than three returns"})
    try:
        from statsmodels.tsa.stattools import pacf

        max_pacf_lag = min(40, len(clean) // 2 - 1)
        if max_pacf_lag >= 1:
            partial = pacf(clean, nlags=max_pacf_lag, method="ywm")
            save("pacf_returns.png", f"{asset_label} return partial autocorrelation",
                 lambda ax: ax.bar(np.arange(1, max_pacf_lag + 1), partial[1:]),
                 "Lag (native observations)", "Partial autocorrelation")
        else:
            skipped.append({"analysis": "pacf_returns.png", "reason": "at least four returns are required"})
    except ImportError:
        skipped.append({"analysis": "pacf_returns.png", "reason": "statsmodels is not installed"})
    if len(clean):
        wealth = np.exp(pd.Series(clean).cumsum())
        drawdown = wealth / wealth.cummax() - 1
        save("drawdown.png", f"{asset_label} cumulative log-return drawdown", lambda ax: ax.plot(frame["timestamp"].iloc[1:1 + len(drawdown)], drawdown),
             "Date label (normalized to UTC)", "Drawdown from cumulative-return peak")
    return generated, skipped


def _cross_asset_analysis(config: EDAConfig, path: Path) -> tuple[dict[str, Any], list[str], list[dict[str, str]]]:
    """Descriptive same-label return relationships; not an availability-aware feature join."""
    if not config.asset_column:
        return {}, [], [{"analysis": "cross_asset_relationships", "reason": "asset column was not configured"}]
    raw = pd.read_csv(config.input_path)
    required = {config.asset_column, config.date_column, config.value_column}
    if not required.issubset(raw.columns):
        return {}, [], [{"analysis": "cross_asset_relationships", "reason": "input lacks asset/date/value columns"}]
    raw = raw[[config.asset_column, config.date_column, config.value_column]].copy()
    raw["timestamp"] = pd.to_datetime(raw[config.date_column], errors="coerce", utc=True)
    raw["close"] = pd.to_numeric(raw[config.value_column], errors="coerce")
    raw = raw.dropna(subset=[config.asset_column, "timestamp", "close"])
    raw = raw.loc[raw["close"] > 0]
    duplicated = raw.duplicated([config.asset_column, "timestamp"])
    if duplicated.any():
        return {}, [], [{"analysis": "cross_asset_relationships", "reason": "duplicate asset/timestamp keys in panel"}]
    raw = raw.sort_values([config.asset_column, "timestamp"])
    raw["log_return"] = raw.groupby(config.asset_column, sort=False)["close"].transform(lambda s: np.log(s / s.shift(1)))
    panel = raw.pivot(index="timestamp", columns=config.asset_column, values="log_return")
    primary = config.asset
    if primary not in panel.columns or len(panel.columns) < 2:
        return {}, [], [{"analysis": "cross_asset_relationships", "reason": "at least two assets including the selected primary are required"}]
    corr = panel.corr(min_periods=20)
    records = []
    for other in panel.columns:
        if other == primary:
            continue
        paired = panel[[primary, other]].dropna()
        records.append({"primary_asset": primary, "other_asset": str(other), "same_label_return_correlation": _safe_float(paired[primary].corr(paired[other])),
                        "paired_observations": int(len(paired)), "timing_status": "descriptive_same_date_label_only_availability_unverified"})
    csv_path = path / "asset_return_correlations.csv"
    pd.DataFrame(records).to_csv(csv_path, index=False)
    generated = []
    skipped = []
    if not corr.empty:
        fig, ax = plt.subplots(figsize=(7, 6))
        matrix = corr.to_numpy(dtype=float)
        image = ax.imshow(matrix, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_xticks(np.arange(len(corr.columns)), labels=[str(x) for x in corr.columns], rotation=45, ha="right")
        ax.set_yticks(np.arange(len(corr.index)), labels=[str(x) for x in corr.index])
        ax.set_title("Same date-label native return correlations")
        fig.colorbar(image, ax=ax, label="Pearson correlation")
        fig.tight_layout()
        if _save_figure(fig, path, "asset_return_correlation_heatmap.png", skipped):
            generated.append("asset_return_correlation_heatmap.png")
    else:
        skipped.append({"analysis": "asset_return_correlation_heatmap.png", "reason": "no asset pairs met the minimum overlap"})
    rolling_series = {}
    for other in panel.columns:
        if other == primary:
            continue
        pair = panel[[primary, other]].dropna()
        if len(pair) >= 20:
            rolling_series[str(other)] = pair[primary].rolling(60, min_periods=20).corr(pair[other])
    if rolling_series:
        fig, ax = plt.subplots(figsize=(10, 5))
        for name, values in rolling_series.items():
            ax.plot(values.index, values, label=name)
        ax.axhline(0, color="black", linewidth=.7)
        ax.set_ylim(-1, 1)
        ax.set_title("Rolling same-label native return correlations (60 paired observations)")
        ax.set_ylabel("Pearson correlation")
        ax.set_xlabel("Date label; session availability unverified")
        ax.legend()
        fig.tight_layout()
        if _save_figure(fig, path, "rolling_cross_asset_correlations.png", skipped):
            generated.append("rolling_cross_asset_correlations.png")
    else:
        skipped.append({"analysis": "rolling_cross_asset_correlations.png", "reason": "fewer than 20 paired observations"})
    result = {"assets": [str(name) for name in panel.columns], "pairwise_same_label_correlations": records,
              "interpretation": "Descriptive date-label alignment only; session clocks and historical availability are not authenticated."}
    return result, generated, skipped


def _feature_coverage(frame: pd.DataFrame | None, name: str) -> dict[str, Any] | None:
    if frame is None or name not in frame:
        return None
    observed = frame[name].notna()
    result: dict[str, Any] = {"available_rows": int(observed.sum()), "total_rows": int(len(frame)),
                              "fraction_available": _safe_float(observed.mean()) if len(frame) else None}
    if "evaluation_partition" in frame:
        result["by_partition"] = {}
        for partition, indices in frame.groupby("evaluation_partition", sort=True).groups.items():
            part_observed = frame.loc[indices, name].notna()
            result["by_partition"][str(partition)] = {"available_rows": int(part_observed.sum()),
                                                        "total_rows": int(len(indices)),
                                                        "fraction_available": _safe_float(part_observed.mean()) if len(indices) else None}
    return result


def _feature_catalog(evaluation: dict[str, Any], horizon: int, cross_specs: dict[str, dict[str, Any]],
                     feature_frame: pd.DataFrame | None = None) -> list[dict[str, Any]]:
    specs = {
        "return_lag_1": ("log(close[t-1]/close[t-2])", "1 prior native return", "past return history; actual bar availability unverified"),
        "return_lag_2": ("log(close[t-2]/close[t-3])", "2 prior native returns", "past return history; actual bar availability unverified"),
        "return_lag_5": ("log(close[t-5]/close[t-6])", "5 prior native returns", "past return history; actual bar availability unverified"),
        "return_lag_20": ("log(close[t-20]/close[t-21])", "20 prior native returns", "past return history; actual bar availability unverified"),
        "momentum_5": ("sum of five log returns ending at t-1", "5 native observations", "past-only; actual bar availability unverified"),
        "momentum_20": ("sum of twenty log returns ending at t-1", "20 native observations", "past-only; actual bar availability unverified"),
        "momentum_60": ("sum of sixty log returns ending at t-1", "60 native observations", "past-only; actual bar availability unverified"),
        "volatility_5": ("sample standard deviation of prior five log returns", "5 native observations", "past-only; actual bar availability unverified"),
        "volatility_20": ("sample standard deviation of prior twenty log returns", "20 native observations", "past-only; actual bar availability unverified"),
        "volatility_60": ("sample standard deviation of prior sixty log returns", "60 native observations", "past-only; actual bar availability unverified"),
        "mean_reversion_z_20": ("(close[t-1] - mean(close[t-20:t-1])) / std(close[t-20:t-1])", "20 prior closes", "past-only; actual bar availability unverified"),
        "drawdown_20": ("close[t-1] / max(close[t-20:t-1]) - 1", "20 prior closes", "past-only; actual bar availability unverified"),
        "absolute_return_q95_60": ("95th percentile of absolute log returns over t-60..t-1", "60 prior returns", "past-only; actual bar availability unverified"),
        "return_autocorr_20": ("Pearson correlation of adjacent returns within returns t-20..t-1", "20 prior log returns", "past-only; actual bar availability unverified"),
        "high_volatility_regime": ("volatility_20[t] > trailing 75th percentile of prior volatility_20 values", "20-return volatility; threshold uses up to 252 prior observations", "past-only; actual bar availability unverified"),
        "weekday_sin": ("sin(2*pi*weekday(timestamp[t])/7)", "current date label", "date label only; provider session timezone and weekday calendar meaning unverified"),
        "weekday_cos": ("cos(2*pi*weekday(timestamp[t])/7)", "current date label", "date label only; provider session timezone and weekday calendar meaning unverified"),
        "month_sin": ("sin(2*pi*(month(timestamp[t])-1)/12)", "current date label", "date label only; provider session timezone and calendar meaning unverified"),
        "month_cos": ("cos(2*pi*(month(timestamp[t])-1)/12)", "current date label", "date label only; provider session timezone and calendar meaning unverified"),
    }
    evidence = {row["feature"]: row for row in evaluation.get("features", [])}
    catalog = []
    for name, (formula, window, availability) in specs.items():
        calendar_feature = name in {"weekday_sin", "weekday_cos", "month_sin", "month_cos"}
        rationale = (
            "Tests recurring weekday or month seasonality using a continuous cyclic encoding."
            if calendar_feature else
            "Tests whether lagged volatility state contributes to next-return prediction."
            if name == "high_volatility_regime" else
            "Tests whether distance from a recent prior peak contains information about future return or risk."
            if name == "drawdown_20" else
            "Tests whether the trailing upper tail of absolute returns contains information about future risk."
            if name == "absolute_return_q95_60" else
            "Tests whether short-run linear dependence in prior returns contains information about future returns."
            if name == "return_autocorr_20" else
            "Tests whether the prior close's deviation from its trailing mean predicts reversal or continuation."
            if name == "mean_reversion_z_20" else
            "Prespecified univariate price-history hypothesis for descriptive screening."
        )
        catalog.append({"feature": name, "formula": formula, "input_columns": ["timestamp"] if calendar_feature else ["close"], "window": window,
                        "target": f"future_log_return_{horizon}", "horizon_native_observations": horizon,
                        "availability_lag": availability, "rationale": rationale,
                        "coverage": _feature_coverage(feature_frame, name),
                        "oos_evidence": evidence.get(name, {}), "stability_concerns": ["three expanding validation folds may disagree", "nonstationarity and regime drift", "many correlated candidate tests"],
                        "caveat": ("Candidate only; session timezone and calendar meaning are unverified, and execution timing, turnover and profitability are not established." if calendar_feature else "Candidate only; forecast availability, execution timing, turnover and profitability are not established."),
                        "decision": "exploratory_candidate_not_selected"})
    for name, spec in cross_specs.items():
        catalog.append({"feature": name, "formula": spec["formula"],
                        "input_columns": spec["input_columns"],
                        "window": spec["window"], "target": f"future_log_return_{horizon}", "horizon_native_observations": horizon,
                        "availability_lag": spec["availability"],
                        "coverage": _feature_coverage(feature_frame, name),
                        "rationale": spec["rationale"],
                        "oos_evidence": evidence.get(name, {}),
                        "stability_concerns": spec["stability_concerns"],
                        "caveat": spec["caveat"],
                        "decision": "exploratory_candidate_not_selected"})
    for row in catalog:
        row["origin_time_semantics"] = "timestamp is the input observation label; it is not asserted to be a decision time"
        row["decision_time_column"] = "decision_time"
        row["decision_time_status"] = "unknown_source_availability"
        calendar_feature = row["feature"].startswith(("weekday_", "month_"))
        cross_asset = row["feature"].startswith(("cross_", "relative_", "spread_"))
        name = row["feature"]
        if calendar_feature:
            failure_modes = ["date label may not match the provider session calendar or local timezone",
                             "cyclic calendar patterns can be unstable and are exposed to multiple testing"]
            leakage_checks = ["derived only from the current date label", "no future price values enter the encoding"]
        elif cross_asset:
            failure_modes = ["source sessions may be asynchronous or mismatched", "prior date label does not prove source observation was available",
                             "stale cross-asset observations can distort the relationship"]
            leakage_checks = ["source date label is strictly before gold origin", "cross-asset observation age is capped at three calendar days",
                              "source finalization and available_at remain unverified"]
        elif name == "log_volume_lag_1":
            failure_modes = ["provider volume may not represent executable liquidity", "missing, non-positive or non-observed volume excludes the candidate"]
            leakage_checks = ["volume is shifted by one native row", "only positive observed volume is admitted", "bar completion remains unverified"]
        elif name == "parkinson_volatility_20":
            failure_modes = ["invalid or session-misaligned high/low values distort the range estimator",
                             "the estimator omits drift and may be biased under jumps",
                             "OHLC source provenance and bar completion remain unverified"]
            leakage_checks = ["feature uses the 20 high/low ranges strictly before the origin row",
                              "invalid OHLC observations create missing windows rather than being filled",
                              "source availability and bar completion remain unverified"]
        elif name == "drawdown_20":
            failure_modes = ["short lookback can make drawdown highly path-dependent",
                             "20-row close history inherits any source-session or revision errors"]
            leakage_checks = ["rolling peak uses only closes from t-20 through t-1",
                              "current and future closes are excluded from the predictor"]
        elif name == "absolute_return_q95_60":
            failure_modes = ["upper-tail quantile is noisy with a 60-observation window",
                             "one extreme return can dominate the estimate",
                             "historical bar timing remains unverified"]
            leakage_checks = ["absolute-return sample uses returns t-60 through t-1",
                              "current and future returns are excluded from the predictor"]
        elif name == "return_autocorr_20":
            failure_modes = ["lag-one correlation is noisy with only 19 adjacent return pairs",
                             "near-constant returns make the statistic undefined",
                             "linear dependence may miss nonlinear predictability"]
            leakage_checks = ["20-return window contains only returns t-20 through t-1",
                              "current and future returns are excluded from the predictor",
                              "zero-variance pair sequences remain missing"]
        elif name == "mean_reversion_z_20":
            failure_modes = ["price levels may be nonstationary", "rolling mean and scale can shift across regimes", "near-zero rolling scale may make z-scores unstable"]
            leakage_checks = ["window contains only the 20 prior closes through t-1", "feature is not fit using validation or diagnostic rows"]
        elif name == "high_volatility_regime":
            failure_modes = ["threshold may drift as volatility regimes change", "state classification can be sensitive to the trailing sample"]
            leakage_checks = ["volatility uses prior returns", "75th-percentile threshold uses only trailing prior volatility observations"]
        elif name.startswith("volatility_"):
            failure_modes = ["sample standard deviation is sensitive to outliers", "volatility clustering and regime changes can weaken stability"]
            leakage_checks = ["rolling sample uses only prior returns ending at t-1", "scaling/selection is computed within training partitions"]
        else:
            failure_modes = ["return predictability may be weak or nonstationary", "overlapping targets and correlated candidate tests reduce effective information"]
            leakage_checks = ["input returns end before origin t", "chronological folds purge overlapping label intervals"]
        row.update({"source_dataset": "timestamp_labels" if calendar_feature else "market_prices" if not cross_asset else "cross_asset_market_prices",
                    "source_key": "timestamp" if calendar_feature else "asset,timestamp",
                    "source_grain": "date-label observation" if calendar_feature else "native asset observation",
                    "units": "dimensionless cyclic encoding" if calendar_feature else "log return / decimal-price-derived statistic",
                    "clock_semantics": "date label only; source clock and available_at unknown",
                    "structural_timing_status": "date_label_only" if calendar_feature else "uses_prior_rows_by_construction",
                    "uses_only_prior_rows": not calendar_feature,
                    "point_in_time_status": "UNVERIFIED",
                    "predictive_eligibility": "BLOCKED",
                    "eligibility_reason": "source bar completion and per-record available_at are not authenticated",
                    "maximum_observation_age": row.get("availability_lag", "unknown"),
                    "null_policy": "retain missing values; report coverage; no silent forward fill or imputation",
                    "missingness": {"coverage": row.get("coverage"),
                                    "policy": "retain missing values and report overall/partition coverage; no silent forward fill or imputation"},
                    "revision_policy": "unknown; source vintage and correction history unavailable",
                    "expected_latency": "unknown",
                    "compute_cost": "O(n) rolling features; exact per-feature cost depends on window",
                    "computational_cost": {"time_complexity": "O(n) over selected native observations",
                                           "memory_complexity": "O(n) for the materialized feature column",
                                           "notes": "cross-asset candidates also require keyed time alignment" if cross_asset else
                                                   "rolling window sizes are fixed in the candidate definition"},
                    "timing_assumption": row.get("availability_lag"),
                    "expected_mechanism": row.get("rationale"),
                    "failure_modes": failure_modes,
                    "leakage_checks": leakage_checks,
                    "label_interval": f"(timestamp[t], timestamp[t+{horizon}]] native observations",
                    "execution_delay": "unknown; no executable decision/fill timestamp"})
    return catalog


def _prioritized_shortlist(evaluation: dict[str, Any], catalog: list[dict[str, Any]], limit: int = 5) -> dict[str, Any]:
    """Create an explicit research queue from validation rankings without selecting features."""
    if limit < 1:
        raise ValueError("limit must be >= 1")
    catalog_by_name = {row["feature"]: row for row in catalog}
    ranked = sorted((row for row in evaluation.get("features", []) if row.get("status") == "completed"),
                    key=lambda row: row.get("validation_improvement_vs_baseline", -np.inf), reverse=True)
    candidates = []
    for rank, evidence in enumerate(ranked[:limit], start=1):
        spec = catalog_by_name.get(evidence["feature"], {})
        candidates.append({"rank": rank, "feature": evidence["feature"],
                           "formula": spec.get("formula"), "input_columns": spec.get("input_columns"),
                           "window": spec.get("window"), "availability_lag": spec.get("availability_lag"),
                           "target": spec.get("target"), "horizon_native_observations": spec.get("horizon_native_observations"),
                           "rationale": spec.get("rationale"), "coverage": spec.get("coverage"),
                           "validation_rmse_improvement_vs_baseline": evidence.get("validation_improvement_vs_baseline"),
                           "folds_with_positive_improvement": evidence.get("folds_with_positive_improvement"),
                           "fold_count": evidence.get("fold_count"),
                           "validation_loss_p_value_holm": evidence.get("validation_loss_p_value_holm"),
                           "research_history_holm_p_value": evidence.get("research_history_holm_p_value"),
                           "multi_horizon_holm_p_value": evidence.get("multi_horizon_holm_p_value"),
                           "research_suite_history_holm_p_value": evidence.get("research_suite_history_holm_p_value"),
                           "fold_evidence": evidence.get("folds"),
                           "stability_concerns": spec.get("stability_concerns"),
                           "caveat": spec.get("caveat"),
                           "decision": "exploratory_research_queue_not_selected"})
    return {"status": "completed" if candidates else "skipped",
            "ranking_basis": evaluation.get("ranking_basis"), "limit": limit,
            "multiplicity_context": {"within_run": evaluation.get("multiple_testing"),
                                     "persisted_matching_history": {
                                         key: evaluation.get("persisted_search_history_adjustment", {}).get(key)
                                         for key in ("family_scope", "matching_prior_run_count", "matching_prior_candidate_count",
                                                     "family_hypothesis_count", "reported_raw_p_value_count",
                                                     "unavailable_p_values_counted_as_one", "limitations")},
                                     "persisted_garch_fold_history": {
                                         key: evaluation.get("persisted_garch_search_adjustment", {}).get(key)
                                         for key in ("family_scope", "matching_prior_run_count",
                                                     "matching_prior_fold_hypothesis_count", "family_hypothesis_count",
                                                     "reported_raw_p_value_count", "unavailable_p_values_counted_as_one",
                                                     "limitations")},
                                     "multi_horizon_suite": {
                                         key: evaluation.get("multi_horizon_search_adjustment", {}).get(key)
                                         for key in ("suite_id", "family_scope", "horizons_native_observations",
                                                     "family_hypothesis_count", "reported_raw_p_value_count",
                                                     "unavailable_p_values_counted_as_one", "limitations")},
                                     "persisted_suite_history": {
                                         key: evaluation.get("persisted_suite_history_adjustment", {}).get(key)
                                         for key in ("family_scope", "matching_prior_suite_count",
                                                     "matching_prior_run_count", "matching_prior_hypothesis_count",
                                                     "current_hypothesis_count",
                                                     "family_hypothesis_count", "reported_raw_p_value_count",
                                                     "unavailable_p_values_counted_as_one", "limitations")}},
            "selection_status": "No feature is selected by this shortlist; candidates require independent availability validation and prospective confirmation.",
            "candidates": candidates}


def _seasonality_diagnostics(frame: pd.DataFrame, returns: pd.Series) -> dict[str, Any]:
    """Summarize return distributions by date-label weekday and month, without inference."""
    observed = pd.DataFrame({"timestamp": frame["timestamp"], "log_return": returns}).dropna()

    def grouped(column: str, labels: list[str]) -> list[dict[str, Any]]:
        summary = observed.groupby(column, observed=True)["log_return"].agg(
            observations="count", mean="mean", median="median", std="std",
            positive_fraction=lambda values: values.gt(0).mean(),
        )
        return [{"label": label,
                 "observations": int(summary.loc[label, "observations"]) if label in summary.index else 0,
                 "mean": _safe_float(summary.loc[label, "mean"]) if label in summary.index else None,
                 "median": _safe_float(summary.loc[label, "median"]) if label in summary.index else None,
                 "std": _safe_float(summary.loc[label, "std"]) if label in summary.index else None,
                 "positive_fraction": _safe_float(summary.loc[label, "positive_fraction"]) if label in summary.index else None}
                for label in labels]

    observed["weekday"] = observed["timestamp"].dt.day_name()
    observed["month"] = observed["timestamp"].dt.month.astype(str)
    return {
        "status": "completed" if not observed.empty else "skipped",
        "return_definition": "log(close[t] / close[t-1]) on native selected-asset observations",
        "weekday": grouped("weekday", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]),
        "month": grouped("month", [str(month) for month in range(1, 13)]),
        "interpretation": "Descriptive grouping by UTC-normalized source date label only. No exchange calendar, session timezone, release availability, seasonal adjustment, serial-dependence correction, or multiple-comparison inference is applied.",
    }


def _run_eda_impl(config: EDAConfig, output_root: Path, run_start: datetime | None = None,
                 run_context: dict[str, Any] | None = None,
                 unsealed_holdout: pd.DataFrame | None = None,
                 forward_protocol_sha256: str | None = None,
                 forward_embargo_native_observations: int = 0) -> dict[str, Any]:
    started_at = _utc_run_start(run_start)
    if config.horizon < 1:
        raise ValueError("horizon must be >= 1")
    if config.rolling_window < 2:
        raise ValueError("rolling_window must be >= 2")
    frame, quality = load_series(config)
    external_frame: pd.DataFrame | None = None
    external_quality: dict[str, Any] | None = None
    market_data: pd.DataFrame | None = None
    feature_source = frame
    if unsealed_holdout is not None:
        required = {"timestamp", "close"}
        missing = sorted(required - set(unsealed_holdout.columns))
        if missing:
            raise ValueError(f"unsealed forward data is missing scoring columns: {missing}")
        external_frame = unsealed_holdout.copy().reset_index(drop=True)
        external_frame["timestamp"] = _strict_utc_series(external_frame["timestamp"], "forward bar_start")
        if external_frame.empty or external_frame["timestamp"].min() <= frame["timestamp"].max():
            raise ValueError("unsealed forward bars must be non-empty and strictly later than development")
        if external_frame["timestamp"].duplicated().any() or not external_frame["timestamp"].is_monotonic_increasing:
            raise ValueError("unsealed forward bars must have unique, increasing timestamps")
        feature_source = pd.concat([frame, external_frame], ignore_index=True, sort=False).sort_values(
            "timestamp", kind="stable").reset_index(drop=True)
        external_quality = {"status": "UNSEALED_ONCE", "rows": int(len(external_frame)),
                            "observed_date_min": external_frame["timestamp"].min().isoformat(),
                            "observed_date_max": external_frame["timestamp"].max().isoformat(),
                            "performance_visibility": "ONE_TIME_EVALUATION"}
    if config.holdout_input_path is not None:
        development_end = frame["timestamp"].max()
        external_quality = _status_only_holdout(config.holdout_input_path, config.date_column,
                                                config.asset_column, config.asset, development_end)
    run_id, run_dir = create_run_dir(output_root, started_at)
    if run_context is not None:
        run_context.update({"run_id": run_id, "run_dir": run_dir, "started_at": started_at.isoformat(),
                            "failed_phase": "analysis"})
    returns = np.log(frame["close"] / frame["close"].shift(1))
    features = build_features(feature_source, config.horizon)
    features, cross_feature_specs = add_cross_asset_features(features, config, market_data)
    features, bar_feature_specs, bar_skipped = add_bar_field_features(features, config, market_data)
    development_end = frame["timestamp"].max()
    development_context = features.loc[features["timestamp"] <= development_end].copy()
    development_boundary_crossing = development_context["label_end"] > development_end
    development_features = development_context.loc[~development_boundary_crossing].copy()
    external_features = features.loc[features["timestamp"] > development_end].copy() if external_frame is not None else None
    regime_diagnostics = _volatility_regime_diagnostics(development_context)
    break_diagnostics = _variance_break_diagnostics(frame)
    extra_feature_specs = cross_feature_specs | bar_feature_specs
    clean_returns = returns.dropna()
    quantiles = clean_returns.quantile([.01, .05, .5, .95, .99]).to_dict()
    return_q1, return_q3 = clean_returns.quantile([.25, .75])
    return_iqr = return_q3 - return_q1
    outlier_lower, outlier_upper = return_q1 - 1.5 * return_iqr, return_q3 + 1.5 * return_iqr
    stats_summary = {
        "n_returns": int(len(clean_returns)), "mean": _safe_float(clean_returns.mean()),
        "std": _safe_float(clean_returns.std()), "skew": _safe_float(clean_returns.skew()),
        "excess_kurtosis": _safe_float(clean_returns.kurtosis()),
        "normaltest_p_value": _safe_float(stats.normaltest(clean_returns).pvalue) if len(clean_returns) >= 8 else None,
        "quantiles": {str(k): _safe_float(v) for k, v in quantiles.items()},
        "squared_return_lag1_autocorrelation": _safe_float(clean_returns.pow(2).autocorr(1)) if len(clean_returns) >= 3 else None,
        "iqr_outlier_flags": int((clean_returns.lt(outlier_lower) | clean_returns.gt(outlier_upper)).sum()),
        "iqr_outlier_fences": {"lower": _safe_float(outlier_lower), "upper": _safe_float(outlier_upper), "policy": "descriptive 1.5*IQR; rows are flagged, never removed"},
        "return_mean_by_weekday": {str(k): _safe_float(v) for k, v in pd.DataFrame({"return": returns, "weekday": frame["timestamp"].dt.day_name()}).groupby("weekday")["return"].mean().items()},
    }
    seasonality = _seasonality_diagnostics(frame, returns)
    stationarity, warnings = _stationarity(returns)
    if run_context is not None:
        run_context["failed_phase"] = "generating figures and diagnostics"
    figures, skipped = _make_figures(frame, returns, config, run_dir)
    garch_summary, garch_volatility = _fit_garch11(returns)
    if garch_summary.get("status") == "completed":
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(frame["timestamp"], garch_volatility, label="GARCH(1,1) conditional volatility")
        ax.set_title(f"{config.asset or 'Selected asset'} in-sample GARCH(1,1) volatility")
        ax.set_xlabel("Date label (normalized to UTC)")
        ax.set_ylabel("Conditional std. dev. of log returns (decimal per native observation)")
        ax.legend()
        fig.tight_layout()
        if _save_figure(fig, run_dir, "garch_conditional_volatility.png", skipped):
            figures.append("garch_conditional_volatility.png")
    else:
        skipped.append({"analysis": "GARCH_model", "reason": garch_summary.get("reason", "estimation unavailable")})
    cross_asset, cross_figures, cross_skipped = _cross_asset_analysis(config, run_dir)
    figures.extend(cross_figures)
    skipped.extend(cross_skipped)
    skipped.extend(bar_skipped)
    supplemental = audit_supplemental_inputs(config.macro_input_path, config.cot_input_path, run_dir)
    fred_vintage_audit = audit_fred_vintage_snapshots(config.fred_vintages_input_path)
    repository_root = Path(__file__).resolve().parents[3]
    historical_stationarity_path = repository_root / "EDA/Time_Series/Stationarity_Tests.csv"
    historical_stationarity_audit = audit_historical_stationarity_search(historical_stationarity_path)
    for dataset in supplemental["datasets"].values():
        if dataset.get("path"):
            dataset["path"] = _portable_path(Path(dataset["path"]))
    figures.extend(supplemental["figures"])
    skipped.extend(supplemental["skipped_analyses"])
    skipped.extend([
        {"analysis": "cointegration_tests", "reason": "no prespecified pair and integration-order analysis was requested"},
        {"analysis": "formal_regime_model", "reason": "no latent-state model was prespecified; the variance-break scan is descriptive only; see regime_diagnostics.json and break_diagnostics.json"},
    ])
    if break_diagnostics.get("status") != "completed":
        skipped.append({"analysis": "variance_break_diagnostic", "reason": break_diagnostics.get("reason", "unavailable")})
    feature_names = [name for name in development_features if name not in {
        "timestamp", "close", "decision_time", "decision_time_status",
        *SOURCE_AUDIT_COLUMNS.values(), f"future_log_return_{config.horizon}", "label_start", "label_end"}
                     and not name.endswith("_source_timestamp")]
    evaluation = _evaluate(development_features, config.horizon, feature_names)
    if config.holdout_input_path is not None:
        evaluation["external_holdout"] = {
            "status": "STATUS_ONLY", "coverage": external_quality,
            "purpose": "coverage/schema status only; no target, feature, or performance values are read or computed",
            "performance_visibility": "PROHIBITED_UNTIL_PRECOMMITTED_ONE_TIME_UNSEAL",
        }
    elif external_features is not None:
        evaluation["external_holdout"] = _evaluate_external_holdout(
            development_features, external_features, feature_names, config.horizon,
            embargo_native_observations=forward_embargo_native_observations)
        evaluation["external_holdout"]["status"] = (
            "ONE_TIME_DIAGNOSTIC_SCORED" if evaluation["external_holdout"].get("status") == "completed" else "ONE_TIME_DIAGNOSTIC_SKIPPED")
        evaluation["external_holdout"]["protocol_sha256"] = forward_protocol_sha256
        evaluation["external_holdout"]["interpretation"] = (
            "One-time diagnostic under an explicitly claimed precommitted protocol. Metrics do not select/reorder features, authenticate source claims, establish PIT readiness, or demonstrate profitability.")
    if evaluation.get("status") == "completed":
        evaluation["tested_search_space"]["excluded_source_hypotheses"] = [
            {"feature": item.get("feature"), "eligibility": item.get("eligibility"),
             "source_family": ("macro" if item.get("feature", "").startswith(("DFII10", "DFF", "CPI")) else "cot"),
             "reason": "excluded before predictive screening because publication/availability/vintage timing is not established"}
            for item in supplemental["blocked_feature_hypotheses"]]
        evaluation["persisted_search_history_adjustment"] = _persisted_search_history_adjustment(
            output_root, evaluation, config, _sha256(config.input_path))
        evaluation["persisted_garch_search_adjustment"] = _persisted_garch_search_adjustment(
            output_root, evaluation, config, _sha256(config.input_path))
    fit_target_column = f"future_log_return_{config.horizon}"
    fit_dataset_columns = ["timestamp", *[column for column in SOURCE_AUDIT_COLUMNS.values() if column in development_features],
                           "decision_time", "decision_time_status", "label_start", "label_end", *feature_names,
                           fit_target_column]
    fit_metadata_columns = [column for column in fit_dataset_columns
                            if column not in feature_names and column != fit_target_column]
    fit_dataset = pd.DataFrame(columns=fit_dataset_columns)
    fit_dataset_status = "skipped"
    fit_dataset_reason = evaluation.get("reason", "walk-forward evaluation unavailable")
    if evaluation.get("status") == "completed":
        split = evaluation["split"]
        diagnostic_start = pd.to_datetime(split["diagnostic_start"], utc=True)
        first_diagnostic_label_start = pd.to_datetime(split["first_diagnostic_label_start"], utc=True)
        target = fit_target_column
        fit_rows = development_features.dropna(subset=feature_names + [target]).copy()
        fit_rows = fit_rows.loc[(fit_rows["timestamp"] < diagnostic_start) &
                                (fit_rows["label_end"] < first_diagnostic_label_start)]
        fit_dataset = fit_rows.loc[:, fit_dataset_columns].reset_index(drop=True)
        fit_dataset_status = "completed"
        fit_dataset_reason = None
        if len(fit_dataset) != split["train_rows_final_fit"]:
            raise RuntimeError("Development fit dataset does not match the final chronological training split")
    fit_dataset_path = run_dir / "development_fit_dataset.csv"
    if run_context is not None:
        run_context["failed_phase"] = "writing run datasets and reports"
    fit_dataset.to_csv(fit_dataset_path, index=False)
    if evaluation.get("status") != "completed":
        skipped.append({"analysis": "walk_forward_screen", "reason": evaluation.get("reason", "unavailable")})
    features["evaluation_partition"] = _evaluation_partitions(features, evaluation)
    if external_frame is not None:
        crosses_external_boundary = ((features["timestamp"] <= development_end) &
                                     (features["label_end"] > development_end))
        features.loc[crosses_external_boundary, "evaluation_partition"] = "development_label_crosses_external_holdout_unscored"
        features.loc[features["timestamp"] > development_end, "evaluation_partition"] = "external_holdout_scored_once"
    feature_path = run_dir / "candidate_features.csv"
    features.to_csv(feature_path, index=False)
    outlier_path = run_dir / "return_outlier_flags.csv"
    pd.DataFrame({"timestamp": frame["timestamp"], "log_return": returns,
                  "iqr_outlier_flag": (returns.lt(outlier_lower) | returns.gt(outlier_upper)).fillna(False)}).to_csv(outlier_path, index=False)
    catalog = _feature_catalog(evaluation, config.horizon, extra_feature_specs, features)
    catalog_path = run_dir / "feature_catalog.json"
    catalog_path.write_text(json.dumps(catalog, indent=2, allow_nan=False) + "\n")
    shortlist_path = run_dir / "prioritized_shortlist.json"
    shortlist_path.write_text(json.dumps(_prioritized_shortlist(evaluation, catalog), indent=2, allow_nan=False) + "\n")
    supplemental_path = run_dir / "supplemental_eda.json"
    supplemental_path.write_text(json.dumps({"datasets": supplemental["datasets"], "descriptives": supplemental["descriptives"]}, indent=2, allow_nan=False) + "\n")
    blocked_path = run_dir / "blocked_feature_hypotheses.json"
    blocked_path.write_text(json.dumps(supplemental["blocked_feature_hypotheses"], indent=2, allow_nan=False) + "\n")
    fred_vintage_path = run_dir / "fred_vintage_audit.json"
    fred_vintage_path.write_text(json.dumps(fred_vintage_audit, indent=2, allow_nan=False) + "\n")
    historical_stationarity_path_out = run_dir / "legacy_stationarity_search_audit.json"
    historical_stationarity_path_out.write_text(json.dumps(historical_stationarity_audit, indent=2, allow_nan=False) + "\n")
    evaluation_path = run_dir / "evaluation.json"
    evaluation_path.write_text(json.dumps(evaluation, indent=2, allow_nan=False) + "\n")
    garch_path = run_dir / "volatility_model.json"
    garch_path.write_text(json.dumps(garch_summary, indent=2, allow_nan=False) + "\n")
    regime_path = run_dir / "regime_diagnostics.json"
    regime_path.write_text(json.dumps(regime_diagnostics, indent=2, allow_nan=False) + "\n")
    break_path = run_dir / "break_diagnostics.json"
    break_path.write_text(json.dumps(break_diagnostics, indent=2, allow_nan=False) + "\n")
    seasonality_path = run_dir / "seasonality_diagnostics.json"
    seasonality_path.write_text(json.dumps(seasonality, indent=2, allow_nan=False) + "\n")
    source_bytes = config.input_path.read_bytes()
    fingerprint = hashlib.sha256(source_bytes).hexdigest()
    holdout_plan = _holdout_collection_plan(config, development_end, fingerprint, external_quality)
    if unsealed_holdout is not None:
        holdout_plan["sealed_forward_collection"] = {
            "status": "ONE_TIME_UNSEALED_FOR_DIAGNOSTIC",
            "protocol_sha256": forward_protocol_sha256,
            "rows_scored": int(len(unsealed_holdout)),
            "performance_visibility": "ONE_TIME_EVALUATION",
            "readiness_effect": "does not change G1/G2/G5 or model/trading readiness",
        }
    holdout_plan_path = run_dir / "holdout_collection_plan.json"
    holdout_plan_path.write_text(json.dumps(holdout_plan, indent=2, allow_nan=False) + "\n")
    input_manifest_path = _portable_path(config.input_path)
    implementation_files = {}
    for filename in ("__init__.py", "cli.py", "pipeline.py", "supplemental.py",
                     "forward.py", "provenance_contract.py", "pit_features.py"):
        path = Path(__file__).resolve().with_name(filename)
        implementation_files[f"src/quant/eda/{filename}"] = hashlib.sha256(path.read_bytes()).hexdigest()
    repository_root = Path(__file__).resolve().parents[3]
    source_implementation_files = {}
    for relative in ("src/quant/data/sources/base.py", "src/quant/data/sources/tradingview_fetch.py",
                     "src/quant/data/sources/yfinance_fetch.py", "src/quant/data/sources/fred_fetch.py",
                     "src/quant/data/sources/cftc_fetch.py", "src/quant/data/pipeline/clean_pipeline.py",
                     "src/quant/data/pipeline/raw_ingestion.py"):
        path = repository_root / relative
        if path.is_file():
            source_implementation_files[relative] = _sha256(path)
    manifest = {
        "run_id": run_id, "started_at": started_at.isoformat(), "timezone": "UTC",
        "implementation": {"package": "quant.eda", "sha256": implementation_files},
        "upstream_data_implementation": {"sha256": source_implementation_files,
                                         "scope": "source connector and cleaned-input pipeline code fingerprints; does not authenticate provider data semantics"},
        "runtime_environment": _runtime_environment(),
        "input": {"path": input_manifest_path, "sha256": fingerprint, "asset_column": config.asset_column, "asset": config.asset,
                  "date_column": config.date_column, "value_column": config.value_column, "source_identifier": config.asset or config.input_path.name},
        "config": {"input_path": input_manifest_path, "date_column": config.date_column,
                   "value_column": config.value_column, "asset_column": config.asset_column,
                   "asset": config.asset, "horizon": config.horizon, "rolling_window": config.rolling_window,
                   "macro_input_path": _portable_path(config.macro_input_path),
                   "cot_input_path": _portable_path(config.cot_input_path),
                   "holdout_input_path": _portable_path(config.holdout_input_path),
                   "fred_vintages_input_path": _portable_path(config.fred_vintages_input_path)},
        "quality": quality, "return_statistics": stats_summary, "stationarity_tests": stationarity,
        "volatility_model": garch_summary,
        "cross_asset_analysis": cross_asset,
        "external_holdout_input": ({"path": _portable_path(config.holdout_input_path),
                                     "sha256": hashlib.sha256(config.holdout_input_path.read_bytes()).hexdigest(),
                                     "quality": external_quality,
                                     "role": "status-only input; performance evaluation requires sealed one-time protocol"}
                                    if config.holdout_input_path is not None else None),
        "sealed_forward_evaluation": ({"status": "ONE_TIME_DIAGNOSTIC",
                                         "protocol_sha256": forward_protocol_sha256,
                                         "rows": int(len(external_frame)),
                                         "embargo_native_observations": int(forward_embargo_native_observations),
                                         "bar_start_min": external_frame["timestamp"].min().isoformat(),
                                         "bar_start_max": external_frame["timestamp"].max().isoformat(),
                                         "role": "sealed forward diagnostic; never used to rank, select, or tune features"}
                                        if unsealed_holdout is not None else None),
        "fred_vintages_input": ({"path": _portable_path(config.fred_vintages_input_path),
                                  "sha256": _sha256(config.fred_vintages_input_path),
                                  "audit_status": fred_vintage_audit.get("status"),
                                  "rows": fred_vintage_audit.get("rows"),
                                  "role": "date-level revision snapshot audit only; not admitted to predictive features"}
                                 if config.fred_vintages_input_path is not None else None),
        "supplemental_datasets": {name: {"path": item["path"], "sha256": item["sha256"], "schema_valid": item["schema_valid"],
                                           "rows": item.get("rows"), "date_min": item.get("date_min"), "date_max": item.get("date_max"),
                                           "source_identifiers": item.get("source_identifiers", [])}
                                  for name, item in supplemental["datasets"].items()},
        "blocked_feature_hypotheses": len(supplemental["blocked_feature_hypotheses"]),
        "generated_figures": [f"{run_id}/{name}" for name in figures],
        "skipped_analyses": skipped, "warnings": warnings + [
            "External feature availability and actual completed-bar times are unauthenticated; outputs are research-only.",
            "Candidate feature ranking is exploratory and does not establish trading profitability.",
        ],
        "artifacts": {"candidate_features": "candidate_features.csv", "return_outlier_flags": "return_outlier_flags.csv",
                      "feature_catalog": "feature_catalog.json",
                      "prioritized_shortlist": "prioritized_shortlist.json",
                      "evaluation": "evaluation.json", "volatility_model": "volatility_model.json",
                      "regime_diagnostics": "regime_diagnostics.json",
                      "break_diagnostics": "break_diagnostics.json",
                      "development_fit_dataset": "development_fit_dataset.csv",
                      "seasonality_diagnostics": "seasonality_diagnostics.json",
                      "supplemental_eda": "supplemental_eda.json",
                      "fred_vintage_audit": "fred_vintage_audit.json",
                      "legacy_stationarity_search_audit": "legacy_stationarity_search_audit.json",
                      "holdout_collection_plan": "holdout_collection_plan.json",
                      "blocked_feature_hypotheses": "blocked_feature_hypotheses.json",
                      "asset_return_correlations": "asset_return_correlations.csv" if cross_asset else None},
        "development_fit_dataset": {
            "path": "development_fit_dataset.csv", "status": fit_dataset_status,
            "rows": int(len(fit_dataset)), "features": feature_names,
            "metadata_columns": fit_metadata_columns,
            "target": fit_target_column, "target_column": fit_target_column,
            "target_definition": f"log(close[t+{config.horizon}] / close[t]); label interval (t, t+{config.horizon}] native observations",
            "construction": "complete candidate-feature and target rows strictly before the diagnostic segment, with labels ending before the diagnostic label interval; external-boundary-crossing labels excluded",
            "point_in_time_status": "unverified; source completion/availability and instrument provenance are not authenticated",
            "reason": fit_dataset_reason,
        },
    }
    manifest["config_sha256"] = hashlib.sha256(
        json.dumps(manifest["config"], sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()
    try:
        manifest["code_revision"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repository_root, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        manifest["code_revision"] = None
    provenance = _source_provenance(config, quality, supplemental, external_quality, fred_vintage_audit)
    raw_market = pd.read_csv(config.input_path)
    if config.asset_column and config.asset and config.asset_column in raw_market:
        raw_market = raw_market.loc[raw_market[config.asset_column].astype(str).eq(str(config.asset))].copy()
    market_time_contract = audit_market_time_contract(raw_market)
    row_statuses = market_time_contract.pop("row_statuses", [])
    row_status_counts: dict[str, int] = {}
    row_reason_counts: dict[str, int] = {}
    for row_status in row_statuses:
        status = row_status.get("status", "UNKNOWN")
        row_status_counts[status] = row_status_counts.get(status, 0) + 1
        for reason in set(row_status.get("blocking_reasons", [])):
            row_reason_counts[reason] = row_reason_counts.get(reason, 0) + 1
    market_time_contract["row_status_summary"] = {
        "rows_audited": len(row_statuses), "status_counts": row_status_counts,
        "blocking_reason_row_counts": row_reason_counts,
        "detail_policy": "aggregate counts only; per-row blockers are omitted to keep the run audit compact",
    }
    point_in_time_audit = {
        "schema_version": 1,
        "market_time_contract": market_time_contract,
        "feature_availability": {
            "status": "BLOCKED",
            "predictive_eligibility": "BLOCKED",
            "reason": "No authenticated row-level available_at, bar_completed_at, and explicit decision_time are present in the current input; per-feature windows cannot be admitted.",
            "structural_feature_lagging": "Candidate formulas are structurally lagged, but this does not establish source-time availability.",
        },
        "overall_predictive_eligibility": "BLOCKED",
    }
    if run_context is not None:
        run_context["failed_phase"] = "writing provenance and final manifest"
    provenance_path = run_dir / "source_provenance_pit.json"
    provenance_path.write_text(json.dumps(provenance, indent=2, allow_nan=False) + "\n")
    pit_audit_path = run_dir / "point_in_time_audit.json"
    pit_audit_path.write_text(json.dumps(point_in_time_audit, indent=2, allow_nan=False, default=str) + "\n")
    manifest["artifacts"]["point_in_time_audit"] = "point_in_time_audit.json"
    manifest["point_in_time_audit"] = {"status": "BLOCKED", "overall_predictive_eligibility": "BLOCKED"}
    manifest["artifacts"]["source_provenance_pit"] = "source_provenance_pit.json"
    manifest["source_provenance_pit"] = {"overall_g1_source_provenance": provenance["overall_g1_source_provenance"],
                                          "overall_g2_point_in_time": provenance["overall_g2_point_in_time"]}
    manifest["output_inventory"] = _output_inventory(run_dir)
    manifest_path = run_dir / "manifest.json"
    temporary_manifest = run_dir / ".manifest.json.tmp"
    temporary_manifest.write_text(json.dumps(manifest, indent=2, allow_nan=False, default=str) + "\n")
    temporary_manifest.replace(manifest_path)
    if run_context is not None:
        run_context["failed_phase"] = "completed"
    return {"run_id": run_id, "run_dir": run_dir, "manifest": manifest, "evaluation": evaluation}


def run_eda(config: EDAConfig, output_root: Path, run_start: datetime | None = None, *,
            _unsealed_holdout: pd.DataFrame | None = None,
            _forward_protocol_sha256: str | None = None,
            _forward_collection_root: Path | None = None,
            _forward_embargo_native_observations: int = 0) -> dict[str, Any]:
    """Run EDA and leave a checksummed failure record if artifact generation aborts."""
    started_at = _utc_run_start(run_start)
    if _unsealed_holdout is not None:
        if _forward_collection_root is None or _forward_protocol_sha256 is None:
            raise ValueError("unsealed holdout scoring requires a persisted one-time claim")
        claim_path = Path(_forward_collection_root) / "unseal-claim.json"
        if not claim_path.is_file():
            raise ValueError("unsealed holdout scoring requires a persisted one-time claim")
        claim = json.loads(claim_path.read_text(encoding="utf-8"))
        claim_body = {key: value for key, value in claim.items() if key != "marker_sha256"}
        if (claim.get("protocol_sha256") != _forward_protocol_sha256 or
                hashlib.sha256(json.dumps(claim_body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
                != claim.get("marker_sha256")):
            raise ValueError("persisted one-time claim does not match this forward scoring protocol")
    context: dict[str, Any] = {"failed_phase": "input validation and loading"}
    try:
        return _run_eda_impl(config, output_root, started_at, context,
                             unsealed_holdout=_unsealed_holdout,
                             forward_protocol_sha256=_forward_protocol_sha256,
                             forward_embargo_native_observations=_forward_embargo_native_observations)
    except Exception as exc:
        run_dir = context.get("run_dir")
        if isinstance(run_dir, Path) and run_dir.is_dir():
            try:
                failure = {"status": "FAILED", "run_id": context.get("run_id"),
                           "started_at": context.get("started_at"),
                           "failed_phase": context.get("failed_phase", "unknown"),
                           "error_type": type(exc).__name__, "error": str(exc)[:1000],
                           "config": {"input_path": _portable_path(config.input_path),
                                      "asset": config.asset, "horizon": config.horizon,
                                      "rolling_window": config.rolling_window},
                           "partial_output_inventory": _output_inventory(run_dir),
                           "interpretation": "This run is incomplete and must not be used as a successful EDA result."}
                _write_failure_manifest(run_dir, failure)
            except Exception:
                # Preserve the original exception if the filesystem also rejects
                # writing the failure record.
                pass
        raise


def _forward_reference_fingerprints(reference_run_dirs: list[Path]) -> dict[str, Any]:
    if not reference_run_dirs:
        raise ValueError("completed frozen reference runs are required for forward scoring")
    entries = []
    for run_dir in reference_run_dirs:
        manifest_path, catalog_path = run_dir / "manifest.json", run_dir / "feature_catalog.json"
        if not manifest_path.is_file() or not catalog_path.is_file():
            raise ValueError(f"reference run is missing required artifacts: {run_dir}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        catalog_hash = _sha256(catalog_path)
        inventory = {item.get("path"): item for item in manifest.get("output_inventory", [])}
        if inventory.get("feature_catalog.json", {}).get("sha256") != catalog_hash:
            raise ValueError(f"reference feature catalog checksum mismatch: {run_dir}")
        entries.append((int(manifest["config"]["horizon"]), manifest, catalog_hash))
    entries.sort(key=lambda item: item[0])
    horizons = [item[0] for item in entries]
    if len(set(horizons)) != len(horizons):
        raise ValueError("reference run horizons must be unique")
    input_hashes = {item[1].get("input", {}).get("sha256") for item in entries}
    code_maps = [item[1].get("implementation", {}).get("sha256", {}) for item in entries]
    if len(input_hashes) != 1 or None in input_hashes or not code_maps[0] or any(m != code_maps[0] for m in code_maps[1:]):
        raise ValueError("reference runs must share development input and EDA implementation fingerprints")
    for relative, expected in code_maps[0].items():
        code_path = Path(relative)
        if not code_path.is_file() or _sha256(code_path) != expected:
            raise ValueError(f"current EDA implementation differs from frozen reference: {relative}")
    configs = [item[1]["config"] for item in entries]
    canonical_hash = lambda value: hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), default=str, allow_nan=False).encode("utf-8")).hexdigest()
    return {"horizons": horizons, "development_input_sha256": next(iter(input_hashes)),
            "code_sha256": canonical_hash(code_maps[0]),
            "feature_catalog_sha256": canonical_hash([
                {"horizon": h, "sha256": catalog_hash} for h, _, catalog_hash in entries]),
            "scoring_config_sha256": canonical_hash(configs), "configs": configs}


def run_precommitted_holdout_eda(config: EDAConfig, output_root: Path, horizons: list[int], *,
                                collection_root: Path, protocol: dict[str, Any],
                                confirmation_protocol_sha256: str,
                                reference_run_dirs: list[Path]) -> list[dict[str, Any]]:
    """Claim once, then and only then read and score the sealed forward batches.

    Reference-run/code/catalog/config compatibility is independently checked
    here as well as in the CLI. The collection layer verifies its persisted
    protocol, source/governance declarations, sample floor, batch manifests and
    raw batch checksums before the claim.
    """
    verify_precommit_protocol(protocol)
    bundle = _forward_reference_fingerprints(reference_run_dirs)
    normalized_horizons = sorted(set(horizons))
    if (normalized_horizons != protocol["horizons_native_observations"] or len(normalized_horizons) != len(horizons) or
            normalized_horizons != bundle["horizons"]):
        raise ValueError("requested horizons do not match the precommitted protocol")
    expected_hashes = {key: bundle[key] for key in ("development_input_sha256", "code_sha256",
                                                     "feature_catalog_sha256", "scoring_config_sha256")}
    if protocol.get("hashes") != expected_hashes or _sha256(config.input_path) != bundle["development_input_sha256"]:
        raise ValueError("development input/code/catalog/scoring config differs from the precommitted references")
    configs_by_horizon = {row["horizon"]: row for row in bundle["configs"]}
    for horizon in normalized_horizons:
        expected = configs_by_horizon[horizon]
        actual = {"input_path": _portable_path(config.input_path), "date_column": config.date_column,
                  "value_column": config.value_column, "asset_column": config.asset_column,
                  "asset": config.asset, "horizon": horizon, "rolling_window": config.rolling_window,
                  "macro_input_path": _portable_path(config.macro_input_path),
                  "cot_input_path": _portable_path(config.cot_input_path), "holdout_input_path": None,
                  "fred_vintages_input_path": _portable_path(config.fred_vintages_input_path)}
        if expected != actual:
            raise ValueError(f"scoring configuration differs from the frozen reference for horizon {horizon}")
    if config.holdout_input_path is not None:
        raise ValueError("do not combine status-only --holdout-input with a sealed forward collection")

    before = forward_collection_status(collection_root, protocol)
    if before["status"] != "READY_FOR_ONE_TIME_GOVERNANCE_REVIEW":
        raise ValueError("forward collection is not eligible for one-time review: " + "; ".join(before["blockers"]))
    claim_one_time_unseal(collection_root, protocol,
                          confirmation_protocol_sha256=confirmation_protocol_sha256,
                          claimed_at=datetime.now(timezone.utc))
    try:
        # Verify every byte hash after the exclusive claim and before parsing any
        # CSV value. A mutated batch consumes the sole attempt and cannot retry.
        batch_bytes: list[bytes] = []
        for batch in before["batches"]:
            path = Path(collection_root) / f"batch-{batch['batch_id']}" / "bars.csv"
            payload = path.read_bytes()
            if hashlib.sha256(payload).hexdigest() != batch["bars_sha256"]:
                raise ValueError("sealed forward batch checksum changed after the claim")
            batch_bytes.append(payload)
        if not batch_bytes:
            raise ValueError("sealed forward collection contains no batches")
        records = pd.concat([pd.read_csv(BytesIO(payload)) for payload in batch_bytes], ignore_index=True)
        if config.value_column not in records:
            if "close" in records and config.value_column != "close":
                records = records.rename(columns={"close": config.value_column})
            else:
                raise ValueError(f"sealed bars are missing the scoring value column {config.value_column!r}")
        if records[config.value_column].isna().any():
            raise ValueError("sealed scoring values contain missing rows")
        # The forward protocol uses explicit bar_start; preserve it as an observed
        # source time label and do not call it a decision or bar-close time.
        external = pd.DataFrame({"timestamp": records["bar_start"],
                                 "close": pd.to_numeric(records[config.value_column], errors="raise")})
        external["source_identity_observed"] = records["source_id"].astype("string").to_numpy()
        external["provider_symbol_observed"] = records["instrument_id"].astype("string").to_numpy()
        external["provider_timestamp_observed_raw"] = records["bar_start"].astype("string").to_numpy()
        external["ingested_at_observed_raw"] = records["ingested_at"].astype("string").to_numpy()
        if len(horizons) > 1:
            results = run_eda_horizons(config, output_root, horizons,
                                       _unsealed_holdout=external,
                                       _forward_protocol_sha256=protocol["protocol_sha256"],
                                       _forward_collection_root=collection_root,
                                       _forward_embargo_native_observations=protocol["embargo_native_observations"])
        else:
            results = [run_eda(replace(config, horizon=horizons[0]), output_root,
                               _unsealed_holdout=external,
                               _forward_protocol_sha256=protocol["protocol_sha256"],
                               _forward_collection_root=collection_root,
                               _forward_embargo_native_observations=protocol["embargo_native_observations"])]
        result_hashes = [hashlib.sha256((result["run_dir"] / "manifest.json").read_bytes()).hexdigest()
                         for result in results]
        aggregate_result_hash = hashlib.sha256("\n".join(result_hashes).encode("ascii")).hexdigest()
        record_one_time_evaluation_outcome(collection_root, protocol, outcome="SCORED_ONCE",
                                           result_manifest_sha256=aggregate_result_hash)
        return results
    except Exception as exc:
        try:
            record_one_time_evaluation_outcome(
                collection_root, protocol, outcome="FAILED_CONSUMED",
                failure_code=type(exc).__name__)
        except Exception:
            pass
        raise
