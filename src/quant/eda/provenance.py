"""Source clock provenance and holdout collection planning for EDA runs."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from quant.eda.pipeline import EDAConfig


PIT_SOURCE_CONTRACTS: dict[str, dict[str, Any]] = {
    "market": {
        "grain": "one instrument bar/observation; date labels alone do not identify a tradable close",
        "fields": {
            "instrument_key": {"column": "symbol", "required": True},
            "source_identity": {"column": "source", "required": True},
            "reference_label": {
                "column": "trade_date",
                "required": True,
                "meaning": "date label only",
            },
            "bar_open_time": {"column": "bar_open_time", "required": True},
            "bar_close_time": {"column": "bar_close_time", "required": True},
            "available_at": {"column": "available_at", "required": True},
            "is_complete": {"column": "is_complete", "required": True},
            "revision_id": {"column": "revision_id", "required": True},
            "unverified_source_timestamp": {
                "column": "source_timestamp_th",
                "required": False,
                "meaning": "observed field; not assumed to be open, close, publication, or availability time",
            },
            "ingested_at": {"column": "ingested_at", "required": False},
        },
        "admission_rule": "require explicit timezone-aware bar_close_time and available_at no later than decision_time, is_complete=true, plus stable instrument/source identity and revision policy",
    },
    "macro": {
        "grain": "one native economic series observation/reference period",
        "fields": {
            "series_key": {"column": "series_id", "required": True},
            "source_identity": {"column": "source", "required": True},
            "reference_period": {
                "column": "obs_date",
                "required": True,
                "meaning": "reference period, not publication time",
            },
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
            "report_period": {
                "column": "report_date",
                "required": True,
                "meaning": "report reference date, not publication time",
            },
            "published_at": {"column": "published_at", "required": True},
            "available_at": {"column": "available_at", "required": True},
            "vintage_id": {"column": "vintage_id", "required": True},
            "ingested_at": {"column": "ingested_at", "required": False},
        },
        "admission_rule": "require report-vintage-specific value with explicit timezone-aware publication/availability times not later than decision_time; report date is not availability",
    },
}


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
        return {
            "status": "NOT_SUPPLIED",
            "grain": contract["grain"],
            "fields": {},
            "missing_required_fields": [
                name for name, spec in contract["fields"].items() if spec["required"]
            ],
            "admission_rule": contract["admission_rule"],
        }
    columns = set(pd.read_csv(path, nrows=0).columns)
    fields = {}
    missing = []
    for logical_name, spec in contract["fields"].items():
        present = spec["column"] in columns
        fields[logical_name] = {**spec, "present_in_input": present}
        if spec["required"] and not present:
            missing.append(logical_name)
    return {
        "status": "SCHEMA_FIELDS_PRESENT_CLOCKS_UNVERIFIED"
        if not missing
        else "BLOCKED_MISSING_REQUIRED_FIELDS",
        "path": _portable_path(path),
        "grain": contract["grain"],
        "fields": fields,
        "missing_required_fields": missing,
        "admission_rule": contract["admission_rule"],
    }


def _observed_clock_metadata(
    path: Path | None,
    date_label_column: str,
    source_timestamp_column: str | None = None,
) -> dict[str, Any]:
    """Summarize timestamps present in a file without assigning source-time semantics."""
    if path is None:
        return {
            "date_label": {
                "status": "unknown",
                "column": date_label_column,
                "value": None,
            },
            "source_timestamp": {
                "status": "unknown",
                "column": source_timestamp_column,
                "value": None,
            },
            "ingested_at": {
                "status": "unknown",
                "column": "ingested_at",
                "value": None,
            },
        }
    columns = set(pd.read_csv(path, nrows=0).columns)

    def summarize(column: str, kind: str) -> dict[str, Any]:
        if column not in columns:
            return {
                "status": "unknown",
                "column": column,
                "value": None,
                "reason": "column absent from supplied file",
            }
        values = pd.read_csv(path, usecols=[column])[column].dropna().astype(str)
        values = values[values.str.strip().ne("")]
        if kind == "ingestion":
            parsed = pd.to_datetime(values, errors="coerce", utc=True)
            valid = parsed.dropna()
            return {
                "status": "observed_ingestion_metadata" if len(valid) else "unknown",
                "column": column,
                "value": valid.iloc[0].isoformat()
                if len(valid) and valid.nunique() == 1
                else None,
                "minimum": valid.min().isoformat() if len(valid) else None,
                "maximum": valid.max().isoformat() if len(valid) else None,
                "unique_values": int(valid.nunique()),
                "valid_rows": int(len(valid)),
                "invalid_rows": int(len(values) - len(valid)),
                "interpretation": "pipeline ingestion metadata; not source publication, bar completion, or feature availability",
            }
        return {
            "status": "observed_date_label"
            if kind == "date_label"
            else "observed_timestamp_semantics_unverified",
            "column": column,
            "value": None,
            "minimum": values.min() if len(values) else None,
            "maximum": values.max() if len(values) else None,
            "non_null_rows": int(len(values)),
            "interpretation": (
                "date/reference label only; not asserted to be an event or availability time"
                if kind == "date_label"
                else "source timestamp field preserved as observed; provider meaning is not authenticated"
            ),
        }

    return {
        "date_label": summarize(date_label_column, "date_label"),
        "source_timestamp": summarize(source_timestamp_column, "source_timestamp")
        if source_timestamp_column
        else {"status": "unknown", "column": None, "value": None},
        "ingested_at": summarize("ingested_at", "ingestion"),
    }


def _source_provenance(
    config: EDAConfig,
    quality: dict[str, Any],
    supplemental: dict[str, Any],
    external_quality: dict[str, Any] | None,
    fred_vintage_audit: dict[str, Any],
) -> dict[str, Any]:
    """Describe observed file provenance without upgrading unknown clocks to facts."""
    unknown_clocks = {
        key: {"status": "unknown", "value": None}
        for key in (
            "event_or_reference_time",
            "bar_open_time",
            "bar_close_time",
            "published_at",
            "available_at",
            "ingested_at",
            "decision_time",
        )
    }
    market_path = config.input_path
    timing_contracts = {
        "market": _timing_schema_audit("market", config.input_path),
        "macro": _timing_schema_audit("macro", config.macro_input_path),
        "cot": _timing_schema_audit("cot", config.cot_input_path),
        "external_holdout": _timing_schema_audit("market", config.holdout_input_path),
    }
    market_clocks = dict(unknown_clocks)
    market_clock_metadata = _observed_clock_metadata(
        market_path,
        config.date_column,
        "source_timestamp_th"
        if "source_timestamp_th" in quality.get("source_fields", [])
        else "timestamp_utc"
        if "timestamp_utc" in quality.get("source_fields", [])
        else None,
    )
    market_clocks["event_or_reference_time"] = market_clock_metadata["date_label"]
    market_clocks["source_timestamp"] = market_clock_metadata["source_timestamp"]
    market_clocks["ingested_at"] = market_clock_metadata["ingested_at"]
    market = {
        "dataset": "market",
        "path": _portable_path(market_path),
        "sha256": _sha256(market_path),
        "rows": quality.get("rows"),
        "date_min": quality.get("date_min"),
        "date_max": quality.get("date_max"),
        "source_identifier": config.asset or market_path.name,
        "grain": "selected asset native observations",
        "clocks": market_clocks,
        "observed_clock_metadata": market_clock_metadata,
        "source_status": "UNVERIFIED",
        "observed_provider_metadata": quality.get(
            "observed_provider_metadata", {"status": "not_supplied", "fields": {}}
        ),
        "timestamp_label_profile": quality.get(
            "timestamp_label_profile", {"status": "NOT_SUPPLIED"}
        ),
        "timing_schema": timing_contracts["market"],
        "revision_policy": "unknown; no source vintage or correction history supplied",
        "session_timezone_and_bar_completion": "unknown; timestamp normalization does not authenticate session or finalization",
        "provider_evidence": {
            "status": "context_only_not_feed_authentication",
            "evidence_reviewed_on": "2026-11-06",
            "references": [
                {
                    "url": "https://www.tradingview.com/support/solutions/43000729030-trading-sessions/",
                    "finding": "TradingView documents that session start/end times use a selected timezone, defaulting to the symbol exchange's IANA timezone when blank, and recommends IANA zones for DST-aware behavior.",
                },
                {
                    "url": "https://www.tradingview.com/support/solutions/43000476526-is-there-a-way-to-change-chart-timezone-or-clock-time-at-the-bottom-of-the-chart/",
                    "finding": "TradingView chart display timezone can be changed in chart settings.",
                },
                {
                    "url": "https://www.tradingview.com/charting-library-docs/latest/api/interfaces/Datafeed.Bar/",
                    "finding": "TradingView Charting Library documents daily bar time as a UTC trading-day label at 00:00 UTC; this describes that library interface, not the tvDatafeed response used here.",
                },
            ],
            "inference": "These materials establish that TradingView distinguishes session timezone, chart display timezone, and daily date labels; they do not establish the semantics, completion time, availability time, or revision history of the legacy tvDatafeed/OANDA rows. Keep all such fields unknown and predictive use blocked.",
        },
        "descriptive_eligibility": "eligible for file-level and descriptive analysis",
        "predictive_eligibility": "BLOCKED",
        "blockers": [
            "feed identity/venue not authenticated",
            "bar close/finalization and per-record available_at are unknown",
            "historical revisions are unknown",
        ],
    }
    datasets: dict[str, Any] = {
        "market": market,
        "fred_vintages": {
            "dataset": "fred_vintages",
            "path": fred_vintage_audit.get("path"),
            "sha256": fred_vintage_audit.get("sha256"),
            "rows": fred_vintage_audit.get("rows"),
            "source_status": (
                "NOT_SUPPLIED"
                if config.fred_vintages_input_path is None
                else "PARTIAL"
                if fred_vintage_audit.get("status") == "AUDITED"
                else "UNVERIFIED"
            ),
            "vintage_audit_status": fred_vintage_audit.get("status"),
            "vintage_dates": fred_vintage_audit.get("vintage_dates", []),
            "clocks": {
                "vintage_date": {
                    "status": "date_level_snapshot_only"
                    if config.fred_vintages_input_path
                    else "unknown",
                    "value": None,
                },
                "published_at": {"status": "unknown", "value": None},
                "available_at": {"status": "unknown", "value": None},
                "ingested_at": {
                    "status": "observed_if_present"
                    if config.fred_vintages_input_path
                    else "unknown",
                    "value": fred_vintage_audit.get("ingested_at_min"),
                },
            },
            "predictive_eligibility": "BLOCKED",
            "blockers": [
                "vintage date is not intraday available_at",
                "provider publication/availability time is not represented",
            ],
        },
    }
    for name in ("macro", "cot"):
        supplied_path = getattr(config, f"{name}_input_path")
        summary = supplemental["datasets"].get(name)
        if supplied_path is None or summary is None:
            datasets[name] = {
                "dataset": name,
                "source_status": "NOT_SUPPLIED",
                "clocks": unknown_clocks,
                "timing_schema": timing_contracts[name],
                "descriptive_eligibility": "not available",
                "predictive_eligibility": "BLOCKED",
                "blockers": ["input not supplied"],
            }
            continue
        is_macro = name == "macro"
        date_column = "obs_date" if is_macro else "report_date"
        source_fields = _observed_clock_metadata(supplied_path, date_column)
        dataset_clocks = dict(unknown_clocks)
        dataset_clocks["event_or_reference_time"] = source_fields["date_label"]
        dataset_clocks["ingested_at"] = source_fields["ingested_at"]
        date_min, date_max = summary.get("date_min"), summary.get("date_max")
        datasets[name] = {
            "dataset": name,
            "path": _portable_path(supplied_path),
            "sha256": summary.get("sha256"),
            "rows": summary.get("rows", summary.get("n_rows")),
            "date_min": date_min,
            "date_max": date_max,
            "source_identifiers": summary.get("source_identifiers", []),
            "grain": "native observation/reference-date rows"
            if is_macro
            else "native weekly report-date rows",
            "clocks": dataset_clocks,
            "observed_clock_metadata": source_fields,
            "source_status": "PARTIAL" if summary.get("schema_valid") else "UNVERIFIED",
            "timing_schema": timing_contracts[name],
            "revision_policy": "unknown; current snapshot does not establish historical vintages",
            "provider_evidence": (
                {
                    "provider": "U.S. Commodity Futures Trading Commission",
                    "evidence_reviewed_on": "2026-11-06",
                    "references": [
                        {
                            "url": "https://www.cftc.gov/MarketReports/CommitmentsofTraders/index.htm",
                            "finding": "CFTC states COT is generally published Friday at 3:30 p.m. Eastern using the prior Tuesday's data; holidays can change release timing; its FAQ says only release dates for the rolling 13 months are listed.",
                        },
                        {
                            "url": "https://www.cftc.gov/MarketReports/CommitmentsofTraders/HistoricalViewable/index.htm",
                            "finding": "Historical viewable page explicitly says its dates are report dates, not release dates.",
                        },
                        {
                            "url": "https://www.cftc.gov/MarketReports/CommitmentsofTraders/HistoricalSpecialAnnouncements/index.htm",
                            "finding": "Special announcements document schedule disruptions and adjustments for selected historical reports; they are not a complete row-level release log.",
                        },
                    ],
                    "inference": "The public materials reviewed do not establish actual historical publication timestamps for the full input history. The usual weekly schedule must not be assigned to report rows as available_at.",
                }
                if not is_macro
                else None
            ),
            "descriptive_eligibility": "eligible at native grain with date labels only",
            "predictive_eligibility": "BLOCKED",
            "blockers": (
                [
                    "release/publication timestamps absent",
                    "historical vintages/revisions unavailable",
                    "reference/report date is not available_at",
                ]
                if is_macro
                else [
                    "per-report publication timestamps absent",
                    "historical vintages/revisions unavailable",
                    "report date is not available_at",
                ]
            ),
        }
    if config.holdout_input_path is None:
        datasets["external_holdout"] = {
            "dataset": "external_holdout",
            "source_status": "NOT_SUPPLIED",
            "clocks": unknown_clocks,
            "predictive_eligibility": "BLOCKED",
            "timing_schema": timing_contracts["external_holdout"],
            "blockers": ["no separate later-dated input supplied"],
        }
    else:
        datasets["external_holdout"] = {
            "dataset": "external_holdout",
            "path": _portable_path(config.holdout_input_path),
            "sha256": _sha256(config.holdout_input_path),
            "rows": (external_quality or {}).get("rows"),
            "date_min": (external_quality or {}).get("date_min"),
            "date_max": (external_quality or {}).get("date_max"),
            "source_status": "UNVERIFIED",
            "clocks": unknown_clocks,
            "timing_schema": timing_contracts["external_holdout"],
            "predictive_eligibility": "BLOCKED",
            "blockers": [
                "source identity and bar completion remain unauthenticated",
                "separate later dates do not establish untouched governance",
            ],
        }
    return {
        "schema_version": 1,
        "overall_g1_source_provenance": "UNVERIFIED",
        "overall_g2_point_in_time": "NO-GO",
        "clock_field_meaning": "Unknown means the input does not establish the timestamp; no time is inferred.",
        "assembly_contract": {
            "function": "quant.eda.pipeline.pit_asof_join",
            "required_observation_clocks": ["event_time", "available_at"],
            "completion_gate": "optional input flag; when supplied, only explicit true rows pass",
            "revision_key": "source key + event_time; latest available_at not later than decision_time wins",
            "timezone_rule": "all populated clock values must carry explicit timezone offsets",
            "source_evidence_warning": "The function enforces declared clock fields; it does not authenticate their source semantics.",
        },
        "source_contracts": timing_contracts,
        "datasets": datasets,
    }


def _holdout_collection_plan(
    config: EDAConfig,
    development_end: Any,
    input_sha256: str,
    external_quality: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Describe the prospective same-feed collection needed by the current scorer."""
    horizon = int(config.horizon)
    supplied = config.holdout_input_path is not None
    external_input = (
        {
            "path": _portable_path(config.holdout_input_path),
            "sha256": _sha256(config.holdout_input_path),
            "rows": (external_quality or {}).get("rows"),
            "date_min": (external_quality or {}).get("observed_date_min"),
            "date_max": (external_quality or {}).get("observed_date_max"),
            "status_only": True,
        }
        if supplied
        else None
    )
    return {
        "schema_version": 1,
        "status": (
            "BLOCKED_HOLDOUT_SOURCE_AND_GOVERNANCE_UNVERIFIED"
            if supplied
            else "BLOCKED_NO_SEPARATE_HOLDOUT_SUPPLIED"
        ),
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
                "preserve_request_fields": [
                    "instrument",
                    "granularity",
                    "price",
                    "smooth",
                    "dailyAlignment",
                    "alignmentTimezone",
                    "weeklyAlignment",
                    "from",
                    "to",
                    "includeFirst",
                ],
                "preserve_response_fields": [
                    "instrument",
                    "granularity",
                    "candles[].time",
                    "candles[].complete",
                    "candles[].volume",
                    "candles[].mid",
                    "candles[].bid",
                    "candles[].ask",
                ],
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
        "blocking_evidence": (
            "A separate holdout input was supplied, but this pipeline cannot establish provider identity, bar completion/availability, historical revisions, or whether outcomes were previously inspected; assess observed rows and eligible labels against the stated floor."
            if supplied
            else "No separate holdout input was supplied to this run; source identity, bar completion/availability, and untouched governance must also be established before the gate can pass."
        ),
    }
