"""Fixed EWMA forecast lifecycle over five PostgreSQL date-labeled feeds.

This workflow is separate from Phase21 and only commits after a post-activation,
same-day date label passes the declared freshness guards. Every real record is
classified ``PROSPECTIVE_UNVERIFIED_CLOCK``; no source has verified PIT clocks.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from quant.eda.multi_asset_ledger import MultiAssetForecastLedger
from quant.eda.multi_asset_warehouse import (
    MultiAssetSnapshot,
    read_multi_asset_snapshot,
)


DEFAULT_RUN = Path("reports/figures/2026-11-08_20-42-44_phase24_multiasset_forward")
DEFAULT_PROTOCOL = DEFAULT_RUN / "protocol_v1.json"
DEFAULT_LEDGER = DEFAULT_RUN / "forecast_ledger_v2.sqlite"
HORIZONS = (1, 5, 20)
DECAY = 0.94
FLOOR = 1e-12
LOCAL_TZ = ZoneInfo("Asia/Bangkok")
PHASE21_LEDGER = Path(
    "reports/figures/2026-11-08_18-42-00_xauusd_phase21_forward/forecast_ledger.sqlite"
)


class MultiAssetForwardError(ValueError):
    """A protocol, source, chronology, or ledger precondition failed."""


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=str,
    ).encode("utf-8")


def _sha(value: Any) -> str:
    data = value if isinstance(value, bytes) else _canonical(value)
    return hashlib.sha256(data).hexdigest()


def load_protocol(path: str | Path = DEFAULT_PROTOCOL) -> dict[str, Any]:
    item = json.loads(Path(path).read_text(encoding="utf-8"))
    recorded = item.get("protocol_sha256")
    body = {key: value for key, value in item.items() if key != "protocol_sha256"}
    if not isinstance(recorded, str) or _sha(body) != recorded:
        raise MultiAssetForwardError("Phase24 protocol checksum mismatch")
    if item.get("status") != "FROZEN_BEFORE_PHASE24_FORECASTS":
        raise MultiAssetForwardError("Phase24 protocol is not frozen")
    if tuple(item.get("model", {}).get("horizons_native_observations", ())) != HORIZONS:
        raise MultiAssetForwardError("frozen horizon set must be h=1/5/20")
    if item.get("model", {}).get("decay") != DECAY:
        raise MultiAssetForwardError("EWMA decay differs from frozen value")
    return item


def _ewma_state(closes: Any) -> tuple[float, np.ndarray]:
    values = np.asarray(closes, dtype=float)
    if (
        values.ndim != 1
        or len(values) < 2
        or not np.isfinite(values).all()
        or (values <= 0).any()
    ):
        raise MultiAssetForwardError(
            "fixed EWMA requires at least two finite positive native closes"
        )
    squared = np.square(np.diff(np.log(values)))
    state = float(squared[0])
    for value in squared[1:]:
        state = DECAY * state + (1 - DECAY) * float(value)
    if not math.isfinite(state) or state < 0:
        raise MultiAssetForwardError("invalid EWMA state")
    return state, squared


def _input_hash(rows: pd.DataFrame) -> str:
    dates = pd.to_datetime(rows.trade_date, utc=True, errors="raise").dt.strftime(
        "%Y-%m-%d"
    )
    closes = pd.to_numeric(rows.close, errors="raise").to_numpy(dtype=float)
    payload = {
        "trade_date": dates.tolist(),
        "close": [float(x) for x in closes],
        "canonical_symbol": str(rows.symbol.iloc[0]),
    }
    return _sha(payload)


def _source_hash(rows: pd.DataFrame) -> str:
    frame = rows.sort_values("trade_date", kind="mergesort").copy()
    frame["trade_date"] = pd.to_datetime(frame.trade_date, utc=True).dt.strftime(
        "%Y-%m-%d"
    )
    for key in ("open", "high", "low", "close"):
        frame[key] = pd.to_numeric(frame[key], errors="raise").astype("float64")
    return _sha(
        frame.to_csv(
            index=False, lineterminator="\n", float_format="%.17g", na_rep="<NULL>"
        ).encode()
    )


def _model_hashes(protocol: dict[str, Any]) -> tuple[str, str, str]:
    paths = [
        Path(__file__),
        Path(__file__).with_name("multi_asset_warehouse.py"),
        Path(__file__).with_name("multi_asset_identity.py"),
        Path(__file__).with_name("multi_asset_ledger.py"),
    ]
    code = _sha({str(p): _sha(p.read_bytes()) for p in paths})
    config = {
        "model_id": protocol["model"]["model_id"],
        "model_version": protocol["model"]["model_version"],
        "decay": DECAY,
        "floor": FLOOR,
        "horizons": HORIZONS,
        "initialization": protocol["model"]["initialization"],
        "target_units": protocol["model"]["target_units"],
    }
    config_hash = _sha(config)
    return code, config_hash, _sha({"code_sha256": code, "config_sha256": config_hash})


def _freshness(
    symbol: str, quality: dict[str, Any], protocol: dict[str, Any], now_utc: datetime
) -> tuple[str, list[str]]:
    reasons = []
    if quality.get("status") == "QUARANTINED_ANOMALY":
        return "QUARANTINED_ANOMALY", list(quality.get("reasons", []))
    if quality.get("status") == "PENDING_DATA":
        return "PENDING_DATA", ["no source observations"]
    origin = str(quality["date_end"])
    baseline = protocol["baseline_source_watermark"]["max_trade_date_by_symbol"].get(
        symbol
    )
    if baseline is None or origin <= baseline:
        reasons.append("NO_POST_ACTIVATION_OBSERVATION")
    ingested = quality.get("latest_row_ingested_at_utc")
    if not ingested:
        reasons.append("PIPELINE_INGESTION_CLOCK_MISSING")
    else:
        stamp = pd.Timestamp(ingested).to_pydatetime().astimezone(timezone.utc)
        activation = datetime.fromisoformat(
            protocol["frozen_at_utc"].replace("Z", "+00:00")
        )
        if stamp <= activation:
            reasons.append("LATEST_ROW_NOT_INGESTED_AFTER_PHASE24_ACTIVATION")
    origin_date = datetime.fromisoformat(origin).date()
    current_date = now_utc.astimezone(LOCAL_TZ).date()
    delayed = origin_date < current_date
    if delayed:
        reasons.append("DELAYED_ORIGIN_DATE_PRECEDES_COMMIT_DATE")
    if origin_date > current_date:
        reasons.append("ORIGIN_DATE_AFTER_LOCAL_COMMIT_DATE")
    if delayed:
        return "DELAYED_ORIGIN", reasons
    return (
        ("PROSPECTIVE_UNVERIFIED_CLOCK", [])
        if not reasons
        else ("PENDING_DATA", reasons)
    )


def _evaluate_snapshot(
    snapshot: MultiAssetSnapshot, protocol: dict[str, Any], now_utc: datetime
) -> dict[str, Any]:
    assets = {}
    for symbol in protocol["assets"]:
        quality = snapshot.quality_by_symbol.get(
            symbol, {"status": "PENDING_DATA", "row_count": 0}
        )
        classification, reasons = _freshness(symbol, quality, protocol, now_utc)
        assets[symbol] = {
            "eligibility": quality.get("status", "PENDING_DATA"),
            "forecast_readiness": classification,
            "row_count": quality.get("row_count", 0),
            "last_observed_date": quality.get("date_end"),
            "latest_pipeline_ingested_at_utc": quality.get(
                "latest_row_ingested_at_utc"
            ),
            "latest_verified_complete_time_utc": None,
            "clock_confidence": "UNKNOWN",
            "forecast_commit_eligible": False,
            "forecast_commit_ineligible_reason": "SOURCE_BAR_COMPLETION_CLOCK_UNVERIFIED",
            "identity_sha256": snapshot.contracts[symbol].identity.identity_hash
            if symbol in snapshot.contracts
            else None,
            "identity": snapshot.contracts[symbol].identity.to_dict()
            if symbol in snapshot.contracts
            else None,
            "identity_status": "OBSERVED_UNVERIFIED"
            if symbol in snapshot.contracts
            else "MISSING",
            "session_clock_status": "UNVERIFIED",
            "horizons": {
                str(h): {"status": classification, "reason_codes": reasons}
                for h in HORIZONS
            },
        }
    return assets


def build_freshness_status(
    snapshot: MultiAssetSnapshot,
    phase24_assets: dict[str, Any],
    checked_at_utc: datetime,
) -> dict[str, Any]:
    """Build aggregate-only source freshness status without labels or writes.

    This reports observed warehouse timestamps separately from verified bar
    completion and database commit times. Missing clocks/calendars stay null.
    """
    if checked_at_utc.tzinfo is None or checked_at_utc.utcoffset() is None:
        raise MultiAssetForwardError("freshness check clock must be timezone-aware")
    checked_at = checked_at_utc.astimezone(timezone.utc).isoformat()
    assets = {}
    symbols = sorted(set(snapshot.quality_by_symbol) | set(phase24_assets))
    for symbol in symbols:
        quality = snapshot.quality_by_symbol.get(symbol, {})
        contract = snapshot.contracts.get(symbol)
        identity = contract.identity.to_dict() if contract else {}
        readiness = phase24_assets.get(symbol, {})
        quarantined = quality.get("status") == "QUARANTINED_ANOMALY"
        reasons = [
            "SOURCE_BAR_COMPLETION_CLOCK_UNVERIFIED",
            "SESSION_CALENDAR_UNVERIFIED",
            "DATABASE_COMMIT_TIME_NOT_RECORDED",
            "INGESTION_ATTEMPT_HISTORY_NOT_AVAILABLE_TO_READER",
        ]
        if identity.get("provider_symbol", "").startswith("UNVERIFIED"):
            reasons.append("PROVIDER_SYMBOL_UNVERIFIED")
        if identity.get("bar_interval", "").startswith("UNVERIFIED"):
            reasons.append("PROVIDER_INTERVAL_UNVERIFIED")
        if quarantined:
            reasons.append("XAGUSD_UNRESOLVED_ANOMALY_QUARANTINE")
        last_ingested = quality.get("latest_row_ingested_at_utc")
        if last_ingested is None:
            reasons.append("FETCH_TIME_NOT_PRESENT_IN_WAREHOUSE")
        assets[symbol] = {
            "asset_id": symbol,
            "provider": identity.get("provider_label"),
            "provider_symbol": identity.get("provider_symbol"),
            "interval": identity.get("bar_interval"),
            "latest_bar_label": quality.get("date_end"),
            "latest_verified_complete_time": None,
            "last_checked_at_utc": checked_at,
            "last_attempt_at_utc": None,
            "last_success_at_utc": None,
            "last_ingested_at_utc": last_ingested,
            "last_ingested_at_semantics": (
                "fetcher wall-clock value copied into source rows; not provider availability "
                "or PostgreSQL transaction commit time"
            ),
            "clock_confidence": "UNKNOWN",
            "calendar_basis": "UNKNOWN",
            "expected_missing_bars": None,
            "expected_missing_bars_reason": "SESSION_CALENDAR_UNVERIFIED",
            "ingestion_status": (
                "BLOCKED_UNVERIFIED_CLOCK" if not quarantined else "QUARANTINED_ANOMALY"
            ),
            "source_identity_status": identity.get("source_identity_status", "MISSING"),
            "source_clock_status": "UNVERIFIED",
            "xagusd_quarantined": quarantined,
            "phase24_guard_readiness": readiness.get("forecast_readiness"),
            "phase24_guard_would_allow_explicit_commit": False,
            "forecast_commit_eligible": False,
            "forecast_commit_ineligible_reason": "SOURCE_BAR_COMPLETION_CLOCK_UNVERIFIED",
            "reason_codes": sorted(set(reasons)),
        }
    return {
        "checked_at_utc": checked_at,
        "source": "PostgreSQL market_prices, read-only",
        "database_snapshot_id": snapshot.metadata.get("database_snapshot_id"),
        "target_labels_read": False,
        "raw_rows_persisted": False,
        "assets": assets,
    }


def _ledger(
    path: str | Path, *, writable: bool = False, protocol: dict[str, Any] | None = None
) -> MultiAssetForecastLedger:
    _assert_v2_path(path)
    if not writable:
        return MultiAssetForecastLedger.open_read_only(path)
    linkage = (protocol or {}).get("phase21_preservation", {})
    return MultiAssetForecastLedger(
        path,
        legacy_linkage={
            "phase21_file_sha256": linkage.get("file_sha256"),
            "phase21_chain_head_sha256": linkage.get("chain_head_sha256"),
            "note": "Metadata copied from the Phase21 read-only pre-change audit; Phase24 never opens the legacy database.",
        },
    )


def _assert_v2_path(path: str | Path) -> None:
    if Path(path).resolve() == PHASE21_LEDGER.resolve():
        raise MultiAssetForwardError(
            "Phase24 must never use the immutable Phase21 ledger path"
        )


def preflight(*, protocol_path: str | Path = DEFAULT_PROTOCOL) -> dict[str, Any]:
    protocol = load_protocol(protocol_path)
    return {
        "status": "PROTOCOL_READY",
        "protocol_id": protocol["protocol_id"],
        "protocol_version": protocol["schema_version"],
        "protocol_sha256": protocol["protocol_sha256"],
        "assets": protocol["assets"],
        "horizons": list(HORIZONS),
        "database_read": False,
        "forecast_committed": False,
        "classification": "FIXED_UNEVALUATED_REFERENCE",
    }


def forecast_once(
    *,
    commit: bool = False,
    protocol_path: str | Path = DEFAULT_PROTOCOL,
    ledger_path: str | Path = DEFAULT_LEDGER,
    reader: Callable[[], MultiAssetSnapshot] = read_multi_asset_snapshot,
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> dict[str, Any]:
    """Inspect the current snapshot; compute/commit only fresh eligible assets."""
    protocol = load_protocol(protocol_path)
    _assert_v2_path(ledger_path)
    snapshot = reader()
    clock = now()
    if clock.tzinfo is None or clock.utcoffset() is None:
        raise MultiAssetForwardError("clock must be timezone-aware")
    clock = clock.astimezone(timezone.utc)
    assets = _evaluate_snapshot(snapshot, protocol, clock)
    prospective = [
        symbol
        for symbol, item in assets.items()
        if item["forecast_readiness"] == "PROSPECTIVE_UNVERIFIED_CLOCK"
    ]
    ready = [
        symbol
        for symbol in prospective
        if assets[symbol].get("forecast_commit_eligible") is True
        and assets[symbol].get("clock_confidence") == "VERIFIED"
        and assets[symbol].get("latest_verified_complete_time_utc")
    ]
    if commit and not ready:
        return {
            "status": "BLOCKED_NEW_OBSERVATIONS_OR_CLOCKS",
            "operation": "forecast",
            "classification": "NO_FORECAST_COMMIT_ELIGIBLE_ASSETS",
            "assets": assets,
            "prospective_candidate_count": len(prospective),
            "forecast_count": 0,
            "commit_blocked_reason": "SOURCE_BAR_COMPLETION_CLOCK_UNVERIFIED",
            "target_query_performed": False,
            "forecast_committed": False,
            "database_snapshot_id": snapshot.metadata["database_snapshot_id"],
            "raw_rows_persisted": False,
        }
    if not commit:
        ready = prospective
    if not ready:
        return {
            "status": "BLOCKED_NEW_OBSERVATIONS_OR_CLOCKS",
            "operation": "forecast",
            "classification": "NO_NEW_FORECASTS",
            "assets": assets,
            "forecast_count": 0,
            "target_query_performed": False,
            "forecast_committed": False,
            "database_snapshot_id": snapshot.metadata["database_snapshot_id"],
            "raw_rows_persisted": False,
        }
    if not commit:
        return {
            "status": "DRY_RUN_READY",
            "operation": "forecast",
            "assets": assets,
            "prospective_candidate_count": len(ready),
            "forecast_commit_eligible_count": 0,
            "forecast_count": 0,
            "forecast_values_emitted": False,
            "commit_blocked_reason": "SOURCE_BAR_COMPLETION_CLOCK_UNVERIFIED",
            "classification": "PROSPECTIVE_UNVERIFIED_CLOCK",
            "target_query_performed": False,
            "forecast_committed": False,
            "database_snapshot_id": snapshot.metadata["database_snapshot_id"],
            "raw_rows_persisted": False,
        }
    if snapshot.metadata.get("target_labels_read") is not False:
        raise MultiAssetForwardError(
            "forecast source snapshot may not include or read target labels"
        )
    code_hash, config_hash, state_code_hash = _model_hashes(protocol)
    ledger = _ledger(ledger_path, writable=True, protocol=protocol)
    committed = []
    for symbol in ready:
        rows = snapshot.rows_by_symbol[symbol]
        state, squared = _ewma_state(rows.close.to_numpy(dtype=float))
        origin = str(assets[symbol]["last_observed_date"])
        source_hash = snapshot.metadata["source_series_sha256"][symbol]
        input_hash = _input_hash(rows)
        state_hash = _sha(
            {
                "ewma_state": state,
                "last_squared_return": float(squared[-1]),
                "origin_key": origin,
                "input_sha256": input_hash,
                "series_identity": snapshot.contracts[symbol].identity.identity_hash,
            }
        )
        batch = []
        for horizon in HORIZONS:
            batch.append(
                {
                    "identity": snapshot.contracts[symbol].identity.to_dict(),
                    "protocol_version": protocol["schema_version"],
                    "protocol_sha256": protocol["protocol_sha256"],
                    "model_id": protocol["model"]["model_id"],
                    "model_version": protocol["model"]["model_version"],
                    "model_code_sha256": code_hash,
                    "model_config_sha256": config_hash,
                    "model_state_sha256": state_hash,
                    "source_snapshot_sha256": source_hash,
                    "input_sha256": input_hash,
                    "origin_key": origin,
                    "horizon": horizon,
                    "target_definition": protocol["model"]["target"],
                    "target_units": protocol["model"]["target_units"],
                    "forecast_variance": max(horizon * state, FLOOR),
                    "source_read_at_utc": snapshot.metadata["read_finished_at_utc"],
                    "forecast_clock_utc": clock.isoformat(),
                    "classification": "PROSPECTIVE_UNVERIFIED_CLOCK",
                    "clock_evidence": {
                        "status": "UNVERIFIED",
                        "reason": "PostgreSQL pipeline ingestion time and date-label source do not authenticate provider availability or bar completion.",
                    },
                    "forecast_origin_semantics": "ASSUMED_AFTER_COMPLETE_BAR; bar completion is unverified",
                    "native_observation_order_assumption": True,
                    "source_row_count": len(rows),
                    "source_database_snapshot_id": snapshot.metadata[
                        "database_snapshot_id"
                    ],
                }
            )
        committed.extend(
            [
                {"asset": symbol, **result}
                for result in ledger.append_forecast_batch(batch)
            ]
        )
    return {
        "status": "FORECASTS_COMMITTED",
        "operation": "forecast",
        "classification": "PROSPECTIVE_UNVERIFIED_CLOCK",
        "assets": assets,
        "committed_asset_count": len(ready),
        "forecast_count": len(committed),
        "forecast_ids": [
            {
                "asset": x["asset"],
                "forecast_id": x["forecast_id"],
                "status": x["status"],
            }
            for x in committed
        ],
        "target_query_performed": False,
        "forecast_committed": True,
        "database_snapshot_id": snapshot.metadata["database_snapshot_id"],
        "raw_rows_persisted": False,
        "ledger": ledger.status(),
    }


def _qlike(target: float, forecast: float) -> float:
    return math.log(max(float(forecast), FLOOR)) + float(target) / max(
        float(forecast), FLOOR
    )


def _event_time(now: Callable[[], datetime]) -> str:
    value = now()
    if value.tzinfo is None or value.utcoffset() is None:
        raise MultiAssetForwardError("clock must be timezone-aware")
    return value.astimezone(timezone.utc).isoformat()


def mature_once(
    *,
    commit: bool = False,
    protocol_path: str | Path = DEFAULT_PROTOCOL,
    ledger_path: str | Path = DEFAULT_LEDGER,
    reader: Callable[..., MultiAssetSnapshot] = read_multi_asset_snapshot,
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> dict[str, Any]:
    """Mature exactly h later native rows; all real scores remain unverified exploratory."""
    protocol = load_protocol(protocol_path)
    _assert_v2_path(ledger_path)
    ledger = _ledger(ledger_path)
    entries = ledger.list_forecasts()
    pending = [e for e in entries if e["latest_status"] == "PENDING"]
    matured = [e for e in entries if e["latest_status"] == "MATURED"]
    if not pending and not matured:
        return {
            "status": "NO_ELIGIBLE_FORECASTS",
            "operation": "mature",
            "forecast_count": 0,
            "scored_count": 0,
            "future_target_rows_read": False,
            "ledger": ledger.verify(),
        }
    pending_symbols = sorted(
        {e["forecast"]["identity"]["canonical_symbol"] for e in pending}
    )
    snapshot = reader(symbols=pending_symbols) if pending_symbols else None
    outcomes = []
    counts = {
        "PENDING_NEW_OBSERVATIONS": 0,
        "BLOCKED_CLOCKS": 0,
        "INVALIDATED": 0,
        "SCORED": 0,
    }
    writer = None

    def write_ledger():
        nonlocal writer
        if writer is None:
            writer = _ledger(ledger_path, writable=True, protocol=protocol)
        return writer

    # Resume a previously committed immutable MATURED event without reading or
    # recomputing its target. The target is already bound by the v2 chain.
    for entry in matured:
        event = entry["latest_event"]
        forecast = entry["forecast"]
        target = float(event["target_variance"])
        f = float(forecast["forecast_variance"])
        details = event["details"]
        qlike = _qlike(target, f)
        if commit:
            write_ledger().append_event(
                entry["forecast_id"],
                "SCORED",
                occurred_at_utc=_event_time(now),
                reason_code="FROZEN_QLIKE_SCORED_ONCE",
                target_sha256=event["target_sha256"],
                target_variance=target,
                qlike=qlike,
                details=details,
            )
        outcomes.append(
            {
                "asset": forecast["identity"]["canonical_symbol"],
                "horizon": forecast["horizon"],
                "status": "SCORED" if commit else "WOULD_SCORE",
            }
        )
        if commit:
            counts["SCORED"] += 1
    for entry in pending:
        forecast = entry["forecast"]
        symbol = forecast["identity"]["canonical_symbol"]
        assert snapshot is not None
        rows = snapshot.rows_by_symbol.get(symbol)
        current_identity = snapshot.contracts.get(symbol)
        if (
            rows is None
            or current_identity is None
            or current_identity.identity.identity_hash != forecast["identity_sha256"]
        ):
            if commit:
                write_ledger().append_event(
                    entry["forecast_id"],
                    "INVALIDATED",
                    occurred_at_utc=_event_time(now),
                    reason_code="SOURCE_IDENTITY_MISSING_OR_CHANGED",
                )
            outcomes.append(
                {
                    "asset": symbol,
                    "horizon": forecast["horizon"],
                    "status": "INVALIDATED" if commit else "BLOCKED_IDENTITY",
                }
            )
            if commit:
                counts["INVALIDATED"] += 1
            continue
        dates = pd.to_datetime(rows.trade_date, utc=True).dt.strftime("%Y-%m-%d")
        origin = forecast["origin_key"]
        prefix = rows.loc[dates.le(origin)].copy().reset_index(drop=True)
        post = rows.loc[dates.gt(origin)].copy().reset_index(drop=True)
        if (
            prefix.empty
            or _source_hash(prefix) != forecast["source_snapshot_sha256"]
            or _input_hash(prefix) != forecast["input_sha256"]
        ):
            if commit:
                write_ledger().append_event(
                    entry["forecast_id"],
                    "INVALIDATED",
                    occurred_at_utc=_event_time(now),
                    reason_code="COMMITTED_INPUT_PREFIX_REVISED",
                )
            outcomes.append(
                {
                    "asset": symbol,
                    "horizon": forecast["horizon"],
                    "status": "INVALIDATED" if commit else "BLOCKED_SOURCE_REVISION",
                }
            )
            if commit:
                counts["INVALIDATED"] += 1
            continue
        h = int(forecast["horizon"])
        if len(post) < h:
            outcomes.append(
                {
                    "asset": symbol,
                    "horizon": h,
                    "status": "PENDING_NEW_OBSERVATIONS",
                    "later_observed_rows": len(post),
                    "required": h,
                }
            )
            counts["PENDING_NEW_OBSERVATIONS"] += 1
            continue
        target_rows = post.iloc[:h].copy().reset_index(drop=True)
        ingestion = pd.to_datetime(target_rows.ingested_at, utc=True, errors="coerce")
        if ingestion.isna().any():
            outcomes.append(
                {
                    "asset": symbol,
                    "horizon": h,
                    "status": "BLOCKED_CLOCKS",
                    "reason": "target pipeline ingestion clock missing/unparseable",
                }
            )
            counts["BLOCKED_CLOCKS"] += 1
            continue
        forecast_at = pd.Timestamp(forecast["forecast_clock_utc"])
        if not (ingestion > forecast_at).all():
            outcomes.append(
                {
                    "asset": symbol,
                    "horizon": h,
                    "status": "PENDING_NEW_OBSERVATIONS",
                    "later_observed_rows": int((ingestion > forecast_at).sum()),
                    "required": h,
                }
            )
            counts["PENDING_NEW_OBSERVATIONS"] += 1
            continue
        origin_close = float(prefix.close.iloc[-1])
        closes = np.r_[
            origin_close,
            pd.to_numeric(target_rows.close, errors="coerce").to_numpy(dtype=float),
        ]
        if not np.isfinite(closes).all() or (closes <= 0).any():
            outcomes.append(
                {"asset": symbol, "horizon": h, "status": "BLOCKED_DATA_QUALITY"}
            )
            counts["BLOCKED_CLOCKS"] += 1
            continue
        rv = float(np.square(np.diff(np.log(closes))).sum())
        if not math.isfinite(rv) or rv < 0:
            raise MultiAssetForwardError("computed target is invalid")
        target_snapshot = _source_hash(target_rows)
        target_sha = _sha(
            {
                "target_variance": rv,
                "target_snapshot_sha256": target_snapshot,
                "origin_key": origin,
                "horizon": h,
                "identity_sha256": forecast["identity_sha256"],
            }
        )
        available = ingestion.max().to_pydatetime().astimezone(timezone.utc).isoformat()
        details = {
            "target_origin_key": origin,
            "target_horizon": h,
            "target_row_count": h,
            "target_first_observation_key": pd.Timestamp(target_rows.trade_date.iloc[0])
            .date()
            .isoformat(),
            "target_last_observation_key": pd.Timestamp(target_rows.trade_date.iloc[-1])
            .date()
            .isoformat(),
            "target_available_at_utc": available,
            "target_snapshot_sha256": target_snapshot,
            "observation_sequence_assumption": "ASSUMED_NATIVE_OBSERVATION_SEQUENCE; exchange sessions are unverified",
            "evaluation_classification": "FORWARD_EXPLORATORY_UNVERIFIED",
            "availability_evidence": "PostgreSQL pipeline ingested_at > forecast_clock_utc; not authenticated provider availability",
        }
        if commit:
            writer = write_ledger()
            writer.append_event(
                entry["forecast_id"],
                "MATURED",
                occurred_at_utc=_event_time(now),
                reason_code="H_NATIVE_OBSERVATIONS_INGESTED_AFTER_COMMIT",
                target_sha256=target_sha,
                target_variance=rv,
                details=details,
            )
            writer.append_event(
                entry["forecast_id"],
                "SCORED",
                occurred_at_utc=_event_time(now),
                reason_code="FROZEN_QLIKE_SCORED_ONCE",
                target_sha256=target_sha,
                target_variance=rv,
                qlike=_qlike(rv, float(forecast["forecast_variance"])),
                details=details,
            )
        outcomes.append(
            {
                "asset": symbol,
                "horizon": h,
                "status": "SCORED" if commit else "WOULD_SCORE",
                "evaluation_classification": "FORWARD_EXPLORATORY_UNVERIFIED",
            }
        )
        if commit:
            counts["SCORED"] += 1
    return {
        "status": "MATURITY_PROCESSED" if commit else "MATURITY_DRY_RUN",
        "operation": "mature",
        "classification": "FORWARD_EXPLORATORY_UNVERIFIED",
        "outcomes": outcomes,
        "aggregate_counts": counts,
        "target_values_or_QLIKE_emitted": False,
        "future_target_rows_read": True,
        "ledger": (writer or ledger).status() if commit else ledger.verify(),
    }


def status(
    *,
    protocol_path: str | Path = DEFAULT_PROTOCOL,
    ledger_path: str | Path = DEFAULT_LEDGER,
    reader: Callable[[], MultiAssetSnapshot] = read_multi_asset_snapshot,
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> dict[str, Any]:
    protocol = load_protocol(protocol_path)
    _assert_v2_path(ledger_path)
    snapshot = reader()
    clock = now().astimezone(timezone.utc)
    assets = _evaluate_snapshot(snapshot, protocol, clock)
    if Path(ledger_path).is_file():
        ledger = _ledger(ledger_path)
        entries = ledger.list_forecasts()
        ledger_status = ledger.verify()
    else:
        entries = []
        ledger_status = {
            "exists": False,
            "valid": None,
            "status": "NOT_CREATED",
            "record_count": 0,
            "reason": "no Phase24 forecasts have been committed",
        }
    by_asset = {}
    last_commit = {}
    qlikes = {}
    for entry in entries:
        forecast = entry["forecast"]
        symbol = forecast["identity"]["canonical_symbol"]
        bucket = by_asset.setdefault(symbol, {})
        h = str(forecast["horizon"])
        state = entry["latest_status"]
        hb = bucket.setdefault(h, {})
        hb[state] = hb.get(state, 0) + 1
        last_commit[symbol] = max(
            last_commit.get(symbol, ""), str(forecast["forecast_clock_utc"])
        )
        event = entry.get("latest_event") or {}
        if state == "SCORED" and event.get("qlike") is not None:
            qlikes.setdefault(symbol, {}).setdefault(h, []).append(
                float(event["qlike"])
            )
    summaries = {
        symbol: {
            h: {
                "n": len(values),
                "mean_qlike": float(np.mean(values)),
                "median_qlike": float(np.median(values)),
                "classification": "FORWARD_EXPLORATORY_UNVERIFIED",
            }
            for h, values in horizons.items()
        }
        for symbol, horizons in qlikes.items()
    }
    return {
        "status": "OK",
        "operation": "status",
        "assets": assets,
        "ledger_counts_by_asset_horizon_status": by_asset,
        "ledger_last_commit_time_claim_utc_by_asset": last_commit,
        "scored_summary_by_asset_horizon": summaries,
        "ledger": ledger_status,
        "database_snapshot_id": snapshot.metadata["database_snapshot_id"],
        "source": "PostgreSQL, read-only",
        "forecast_committed": False,
        "raw_rows_persisted": False,
    }


def check(
    *,
    protocol_path: str | Path = DEFAULT_PROTOCOL,
    ledger_path: str | Path = DEFAULT_LEDGER,
    reader: Callable[[], MultiAssetSnapshot] = read_multi_asset_snapshot,
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> dict[str, Any]:
    protocol = load_protocol(protocol_path)
    _assert_v2_path(ledger_path)
    snapshot = reader()
    checked_at = now()
    if checked_at.tzinfo is None or checked_at.utcoffset() is None:
        raise MultiAssetForwardError("check clock must be timezone-aware")
    checked_at = checked_at.astimezone(timezone.utc)
    phase24_assets = _evaluate_snapshot(snapshot, protocol, checked_at)
    freshness = build_freshness_status(snapshot, phase24_assets, checked_at)
    phase21 = protocol["phase21_preservation"]
    legacy_path = PHASE21_LEDGER
    legacy_sha = (
        hashlib.sha256(legacy_path.read_bytes()).hexdigest()
        if legacy_path.is_file()
        else None
    )
    if Path(ledger_path).is_file():
        integrity = _ledger(ledger_path).verify()
        phase24_valid = bool(integrity.get("valid"))
    else:
        integrity = {
            "exists": False,
            "valid": None,
            "status": "NOT_CREATED",
            "record_count": 0,
            "reason": "no Phase24 forecasts have been committed",
        }
        phase24_valid = True
    return {
        "status": "OK"
        if phase24_valid and legacy_sha == phase21["file_sha256"]
        else "INTEGRITY_BLOCKED",
        "operation": "check",
        "protocol_sha256": protocol["protocol_sha256"],
        "database_snapshot_id": snapshot.metadata["database_snapshot_id"],
        "read_only": True,
        "asset_identity_matrix": {
            symbol: contract.to_dict()
            for symbol, contract in snapshot.contracts.items()
        },
        "source_quality_by_asset": snapshot.quality_by_symbol,
        "phase24_ledger": integrity,
        "phase24_assets": phase24_assets,
        "freshness_status": freshness,
        "phase21": {
            "file_sha256": legacy_sha,
            "expected_file_sha256": phase21["file_sha256"],
            "bytes_unchanged": legacy_sha == phase21["file_sha256"],
            "chain_head_sha256": phase21["chain_head_sha256"],
            "access": "file hash only; no SQLite open",
        },
        "target_labels_read": False,
        "raw_rows_persisted": False,
    }
