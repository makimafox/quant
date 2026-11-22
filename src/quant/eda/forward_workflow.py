"""Frozen EWMA forward-forecast lifecycle.

Forecasting and maturity are separate calls. ``forecast_once`` only reads the
current source snapshot and commits forecasts; it never requests post-origin
bars. ``mature_once`` is a later invocation and appends outcomes to the
independent SQLite evidence ledger.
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

from quant.eda.forecast_ledger import SQLiteForecastLedger
from quant.eda.forward_warehouse import XAU_COLUMNS, read_xau_snapshot


DEFAULT_PROTOCOL = Path(
    "reports/figures/2026-11-08_18-42-00_xauusd_phase21_forward/protocol_v1.json"
)
DEFAULT_LEDGER = Path(
    "reports/figures/2026-11-08_18-42-00_xauusd_phase21_forward/forecast_ledger.sqlite"
)
HORIZONS = (1, 5, 20)
LAMBDA = 0.94
FLOOR = 1e-12


class ForwardWorkflowError(ValueError):
    """Raised when the frozen protocol or temporal workflow cannot be honored."""


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str
    ).encode("utf-8")


def _sha(value: Any) -> str:
    payload = value if isinstance(value, bytes) else _canonical_bytes(value)
    return hashlib.sha256(payload).hexdigest()


def model_code_fingerprint(protocol: dict[str, Any]) -> tuple[str, dict[str, str]]:
    """Bind the frozen P15.3 reference and this runtime EWMA implementation."""
    reference = protocol["source_code_sha256"]["src/quant/eda/phase15_3_fair_cutoff.py"]
    runtime = _sha(Path(__file__).read_bytes())
    components = {
        "phase15_3_reference_sha256": reference,
        "phase21_forward_workflow_sha256": runtime,
    }
    return _sha(components), components


def _verify_protocol_code_hashes(protocol: dict[str, Any]) -> dict[str, str]:
    """Fail closed if any frozen historical/reference source has drifted."""
    verified = {}
    for relative, expected in protocol.get("source_code_sha256", {}).items():
        path = Path(relative)
        if not path.is_file():
            raise ForwardWorkflowError(
                f"frozen protocol source file missing: {relative}"
            )
        actual = _sha(path.read_bytes())
        if actual != expected:
            raise ForwardWorkflowError(
                f"frozen protocol source code hash mismatch: {relative}"
            )
        verified[relative] = actual
    return verified


def load_protocol(path: str | Path = DEFAULT_PROTOCOL) -> dict[str, Any]:
    protocol = json.loads(Path(path).read_text(encoding="utf-8"))
    recorded = protocol.get("protocol_sha256")
    body = {key: value for key, value in protocol.items() if key != "protocol_sha256"}
    if not isinstance(recorded, str) or _sha(body) != recorded:
        raise ForwardWorkflowError("frozen protocol checksum mismatch")
    if protocol.get("status") != "FROZEN_PRE_FORECAST":
        raise ForwardWorkflowError("protocol is not frozen before forecast")
    if protocol.get("protocol_id") != "quant_phase21_prospective_ewma_forward_v1":
        raise ForwardWorkflowError("unexpected protocol identity")
    if (
        tuple(protocol.get("target", {}).get("horizons_native_observed_bars", ()))
        != HORIZONS
    ):
        raise ForwardWorkflowError("protocol horizons differ from frozen h=1/5/20")
    _verify_protocol_code_hashes(protocol)
    return protocol


def ewma_state(closes: Any, *, decay: float = LAMBDA) -> tuple[float, np.ndarray]:
    """Return Phase 15.3 EWMA state and squared returns through the last close."""
    values = np.asarray(closes, dtype=float)
    if (
        values.ndim != 1
        or len(values) < 2
        or not np.isfinite(values).all()
        or (values <= 0).any()
    ):
        raise ForwardWorkflowError("EWMA needs at least two finite, positive closes")
    returns = np.diff(np.log(values))
    squared = np.square(returns)
    # Matches pandas ewm(alpha=.06, adjust=False, min_periods=1): first r^2 initializes state.
    state = float(squared[0])
    for value in squared[1:]:
        state = decay * state + (1.0 - decay) * float(value)
    if not math.isfinite(state) or state < 0:
        raise ForwardWorkflowError("EWMA produced an invalid variance state")
    return state, squared


def _utc(value: Any, label: str) -> datetime:
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise ForwardWorkflowError(
            f"{label} must be an explicit timezone-aware timestamp"
        )
    return stamp.to_pydatetime().astimezone(timezone.utc)


def _source_prefix_hash(rows: pd.DataFrame, end_date: str) -> str:
    prefix = rows.loc[
        pd.to_datetime(rows.trade_date, utc=True).dt.strftime("%Y-%m-%d") <= end_date
    ]
    if prefix.empty:
        return _sha(b"")
    # ingested_at is a mutable warehouse refresh field, not bar content.
    stable_columns = [
        "trade_date",
        "symbol",
        "open",
        "high",
        "low",
        "close",
        "ohlc_valid",
        "source",
        "provider_symbol",
        "source_interval",
        "source_timestamp_th",
    ]
    stable = prefix.loc[:, stable_columns].copy()
    stable["trade_date"] = pd.to_datetime(stable.trade_date, utc=True).dt.strftime(
        "%Y-%m-%d"
    )
    for column in ("open", "high", "low", "close"):
        stable[column] = pd.to_numeric(stable[column], errors="raise").astype("float64")
    return _sha(
        stable.to_csv(index=False, lineterminator="\n", float_format="%.17g").encode(
            "utf-8"
        )
    )


def _row_digest(row: pd.Series) -> str:
    frame = pd.DataFrame([row.loc[list(XAU_COLUMNS)]])
    return _source_prefix_hash(
        frame, pd.Timestamp(row["trade_date"]).strftime("%Y-%m-%d")
    )


def preflight(protocol_path: str | Path = DEFAULT_PROTOCOL) -> dict[str, Any]:
    protocol = load_protocol(protocol_path)
    return {
        "status": "READY_FOR_SOURCE_PREFLIGHT",
        "protocol_id": protocol["protocol_id"],
        "protocol_version": protocol["protocol_version"],
        "protocol_sha256": protocol["protocol_sha256"],
        "source": protocol["empirical_source"],
        "model": protocol["model"],
        "unresolved_preflight_requirements": protocol[
            "unresolved_preflight_requirements"
        ],
        "source_read_performed": False,
        "forecast_performed": False,
    }


def forecast_once(
    *,
    protocol_path: str | Path = DEFAULT_PROTOCOL,
    ledger_path: str | Path = DEFAULT_LEDGER,
    reader: Callable[..., Any] = read_xau_snapshot,
    dry_run: bool = False,
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> dict[str, Any]:
    """Read only through the current latest origin, compute and commit h=1/5/20.

    There is deliberately no post-origin data query in this function.
    """
    protocol = load_protocol(protocol_path)
    snapshot = reader()
    rows, metadata = snapshot.rows.copy(), dict(snapshot.metadata)
    if rows.empty:
        raise ForwardWorkflowError("no current PostgreSQL XAUUSD observations")
    origin = str(metadata.get("origin_trade_date") or "")
    if not origin:
        raise ForwardWorkflowError("source snapshot lacks an origin date")
    date_text = pd.to_datetime(rows.trade_date, utc=True).dt.strftime("%Y-%m-%d")
    if (
        date_text.max() != origin
        or date_text.duplicated().any()
        or not date_text.is_monotonic_increasing
    ):
        raise ForwardWorkflowError(
            "forecast origin is not the unique latest chronological source row"
        )
    if date_text.gt(origin).any():
        raise ForwardWorkflowError(
            "future target rows were visible in the forecast source snapshot"
        )
    source_read = _utc(metadata.get("read_finished_at_utc"), "read_finished_at_utc")
    commit_time = _utc(now(), "application clock")
    if commit_time < source_read:
        raise ForwardWorkflowError(
            "application UTC clock precedes source snapshot read"
        )
    state, squared_returns = ewma_state(rows.close.to_numpy(float), decay=LAMBDA)
    snapshot_hash = str(metadata.get("input_rows_sha256"))
    input_hash = _source_prefix_hash(rows, origin)
    if len(snapshot_hash) != 64 or len(input_hash) != 64:
        raise ForwardWorkflowError("source snapshot lacks a valid input digest")
    config = {
        "model_id": protocol["model"]["model_id"],
        "lambda": LAMBDA,
        "variance_floor": FLOOR,
        "horizons": list(HORIZONS),
        "state_initialization": protocol["model"]["state_initialization"],
    }
    model_code_hash, model_code_components = model_code_fingerprint(protocol)
    state_hash = _sha(
        {
            "state": state,
            "last_squared_return": float(squared_returns[-1]),
            "origin": origin,
            "source_input_sha256": input_hash,
        }
    )
    completion_status = "ASSUMED_UNVERIFIED"
    records = []
    for horizon in HORIZONS:
        records.append(
            {
                "protocol_version": protocol["protocol_version"],
                "protocol_sha256": protocol["protocol_sha256"],
                "created_at_utc": commit_time.isoformat(),
                "clock_claim": "APPLICATION_UTC_PRECOMMIT_UNATTESTED",
                "source": "postgresql",
                "instrument": "XAUUSD",
                "frequency": "1d",
                "snapshot_id": input_hash,
                "warehouse_snapshot_sha256": snapshot_hash,
                "source_watermark": metadata["warehouse_watermark"],
                "origin": origin,
                "origin_completion_status": completion_status,
                "observed_read_at_utc": source_read.isoformat(),
                "eligible_row_count": int(len(rows)),
                "input_sha256": input_hash,
                "origin_row_sha256": _row_digest(rows.iloc[-1]),
                "model_id": protocol["model"]["model_id"],
                "model_code_sha256": model_code_hash,
                "model_code_components": model_code_components,
                "model_config_sha256": _sha(config),
                "model_state_sha256": state_hash,
                "horizon": horizon,
                "target_definition": protocol["target"]["formula"],
                "forecast_variance": max(horizon * state, FLOOR),
                "expected_next_observed_bar_count": horizon,
                "classification": "PROSPECTIVE",
                "prospective_guard": {
                    "snapshot_max_origin": origin,
                    "future_target_rows_visible": False,
                    "guard_read_at_utc": source_read.isoformat(),
                },
                "data_assumptions": {
                    "completion_status": completion_status,
                    "source_identity_status": metadata.get(
                        "source_identity_status", "UNVERIFIED"
                    ),
                    "pit_status": "UNVERIFIED",
                    "ingested_at_is_pipeline_ingestion_not_authenticated_availability": True,
                },
            }
        )
    if dry_run:
        return {
            "status": "DRY_RUN_READY",
            "classification": "DRY_RUN_UNCOMMITTED",
            "forecast_count": len(records),
            "origin": origin,
            "forecast_variances": {
                str(row["horizon"]): row["forecast_variance"] for row in records
            },
            "ledger_written": False,
            "target_query_performed": False,
            "source_identity_status": metadata.get(
                "source_identity_status", "UNVERIFIED"
            ),
            "completion_status": completion_status,
        }
    ledger = SQLiteForecastLedger(ledger_path, utcnow=now)
    prior = ledger.list_forecasts(classification="PROSPECTIVE")
    prior_by_key = {
        (
            entry["forecast"]["snapshot_id"],
            entry["forecast"]["origin"],
            entry["forecast"]["horizon"],
            entry["forecast"]["protocol_sha256"],
        ): entry
        for entry in prior
    }
    for entry in prior:
        saved = entry["forecast"]
        if saved["protocol_sha256"] != protocol["protocol_sha256"]:
            continue
        if saved["origin"] == origin and saved["horizon"] in HORIZONS:
            if saved["snapshot_id"] != input_hash:
                raise ForwardWorkflowError(
                    "origin already has a committed forecast under a different source snapshot"
                )
    matching = [
        prior_by_key.get(
            (row["snapshot_id"], row["origin"], row["horizon"], row["protocol_sha256"])
        )
        for row in records
    ]
    if any(matching):
        if not all(matching):
            raise ForwardWorkflowError(
                "ledger contains only part of an idempotent forecast horizon batch"
            )
        for entry, proposed in zip(matching, records):
            saved = entry["forecast"]
            if (
                saved["forecast_variance"] != proposed["forecast_variance"]
                or saved["model_state_sha256"] != proposed["model_state_sha256"]
                or saved["input_sha256"] != proposed["input_sha256"]
            ):
                raise ForwardWorkflowError(
                    "same source snapshot produced conflicting frozen forecast values"
                )
        return {
            "status": "IDEMPOTENT_REPLAY",
            "classification": "PROSPECTIVE",
            "origin": origin,
            "forecast_count": len(matching),
            "records": [
                {
                    "status": "IDEMPOTENT_REPLAY",
                    "forecast_id": entry["forecast"]["forecast_id"],
                }
                for entry in matching
            ],
            "protocol_sha256": protocol["protocol_sha256"],
            "target_query_performed": False,
            "ledger": ledger.status(),
        }
    results = ledger.append_forecast_batch(records)
    for result in results:
        if result["status"] == "COMMITTED":
            pending_at = max(
                _utc(now(), "application clock"),
                commit_time + pd.Timedelta(microseconds=1),
            )
            ledger.append_event(
                result["forecast_id"],
                "PENDING",
                occurred_at_utc=pending_at.isoformat(),
                reason_code="AWAITING_POST_COMMIT_OBSERVED_BARS",
            )
    return {
        "status": "FORECASTS_COMMITTED",
        "classification": "PROSPECTIVE",
        "origin": origin,
        "forecast_count": len(results),
        "records": results,
        "protocol_sha256": protocol["protocol_sha256"],
        "source_watermark": metadata["warehouse_watermark"],
        "completion_status": completion_status,
        "pit_status": "UNVERIFIED",
        "target_query_performed": False,
        "ledger": ledger.status(),
    }


def _qlike(actual: float, forecast: float) -> float:
    safe = max(float(forecast), FLOOR)
    return math.log(safe) + float(actual) / safe


def mature_once(
    *,
    protocol_path: str | Path = DEFAULT_PROTOCOL,
    ledger_path: str | Path = DEFAULT_LEDGER,
    reader: Callable[..., Any] = read_xau_snapshot,
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> dict[str, Any]:
    """Score only committed forecasts whose next h source rows arrived later.

    This function is intended for a later CLI invocation. The full read is used
    to verify the immutable historical model-input prefix and locate subsequent
    rows. No forecast is recomputed.
    """
    protocol = load_protocol(protocol_path)
    ledger = SQLiteForecastLedger(ledger_path)
    snapshots = ledger.list_forecasts(classification="PROSPECTIVE")
    eligible = [
        item
        for item in snapshots
        if item.get("latest_status") in ("PENDING", "MATURED")
    ]
    if not eligible:
        return {
            "status": "NO_PENDING_FORECASTS",
            "scored": 0,
            "ledger": ledger.status(),
        }
    snapshot = reader()
    rows, metadata = snapshot.rows.copy(), dict(snapshot.metadata)
    rows = rows.sort_values("trade_date").reset_index(drop=True)
    outcomes = []
    for item in eligible:
        record = item.get("forecast", item)
        forecast_id = item.get("forecast_id") or record.get("forecast_id")
        status = item.get("latest_status", "PENDING")
        if status == "MATURED":
            event = item.get("latest_event") or {}
            details = event.get("details", {})
            y = float(event.get("target_variance", details.get("target_variance")))
            target_hash = event.get("target_sha256") or details.get("target_sha256")
            f = float(record["forecast_variance"])
            score = _qlike(y, f)
            scored_at = now().astimezone(timezone.utc).isoformat()
            ledger.append_event(
                forecast_id,
                "SCORED",
                occurred_at_utc=scored_at,
                reason_code="MATURITY_SCORING_RESUMED_FROM_IMMUTABLE_MATURED_EVENT",
                target_sha256=target_hash,
                target_variance=y,
                qlike=score,
                details={
                    "protocol_sha256": protocol["protocol_sha256"],
                    "source_pit": "UNVERIFIED",
                },
            )
            outcomes.append({"forecast_id": forecast_id, "status": "SCORED"})
            continue

        origin = str(record["origin"])
        origin_idx = rows.index[
            pd.to_datetime(rows.trade_date, utc=True).dt.strftime("%Y-%m-%d").eq(origin)
        ]
        if len(origin_idx) != 1:
            ledger.append_event(
                forecast_id,
                "INVALIDATED",
                occurred_at_utc=now().astimezone(timezone.utc).isoformat(),
                reason_code="ORIGIN_MISSING_OR_DUPLICATED",
            )
            outcomes.append(
                {
                    "forecast_id": forecast_id,
                    "status": "INVALIDATED",
                    "reason": "ORIGIN_MISSING_OR_DUPLICATED",
                }
            )
            continue
        prefix = rows.iloc[: int(origin_idx[0]) + 1]
        if _source_prefix_hash(prefix, origin) != record["input_sha256"]:
            ledger.append_event(
                forecast_id,
                "INVALIDATED",
                occurred_at_utc=now().astimezone(timezone.utc).isoformat(),
                reason_code="COMMITTED_INPUT_PREFIX_REVISED",
            )
            outcomes.append(
                {
                    "forecast_id": forecast_id,
                    "status": "INVALIDATED",
                    "reason": "COMMITTED_INPUT_PREFIX_REVISED",
                }
            )
            continue
        post = rows.iloc[int(origin_idx[0]) + 1 :]
        h = int(record["horizon"])
        committed = _utc(record["created_at_utc"], "created_at_utc")
        target_rows = post.iloc[:h]
        try:
            observed_ingestion = [
                _utc(value, "ingested_at") for value in target_rows.ingested_at
            ]
        except (ValueError, TypeError, KeyError):
            ledger.append_event(
                forecast_id,
                "INVALIDATED",
                occurred_at_utc=now().astimezone(timezone.utc).isoformat(),
                reason_code="INVALID_POST_ORIGIN_INGESTION_CLOCK",
            )
            outcomes.append(
                {
                    "forecast_id": forecast_id,
                    "status": "INVALIDATED",
                    "reason": "INVALID_POST_ORIGIN_INGESTION_CLOCK",
                }
            )
            continue
        if any(stamp <= committed for stamp in observed_ingestion):
            ledger.append_event(
                forecast_id,
                "INVALIDATED",
                occurred_at_utc=now().astimezone(timezone.utc).isoformat(),
                reason_code="TARGET_PREEXISTED_AT_COMMIT",
            )
            outcomes.append(
                {
                    "forecast_id": forecast_id,
                    "status": "INVALIDATED",
                    "reason": "TARGET_PREEXISTED_AT_COMMIT",
                }
            )
            continue
        if len(post) < h:
            outcomes.append(
                {
                    "forecast_id": forecast_id,
                    "status": "PENDING",
                    "observed_later_rows": len(post),
                    "required": h,
                }
            )
            continue
        try:
            _ingested = [
                _utc(value, "ingested_at") for value in target_rows.ingested_at
            ]
            closes = np.r_[
                float(prefix.close.iloc[-1]), target_rows.close.to_numpy(float)
            ]
            if not np.isfinite(closes).all() or (closes <= 0).any():
                raise ValueError("invalid close")
            returns = np.diff(np.log(closes))
            target = float(np.square(returns).sum())
            target_hash = _sha(
                {
                    "origin": origin,
                    "horizon": h,
                    "row_hashes": [_row_digest(target_rows.iloc[i]) for i in range(h)],
                    "pipeline_ingested_at": [
                        str(value) for value in target_rows.ingested_at
                    ],
                    "target_definition": record["target_definition"],
                }
            )
        except (ValueError, TypeError, KeyError, OverflowError):
            ledger.append_event(
                forecast_id,
                "INVALIDATED",
                occurred_at_utc=now().astimezone(timezone.utc).isoformat(),
                reason_code="INVALID_TARGET_OBSERVATIONS",
            )
            outcomes.append(
                {
                    "forecast_id": forecast_id,
                    "status": "INVALIDATED",
                    "reason": "INVALID_TARGET_OBSERVATIONS",
                }
            )
            continue
        forecast_value = float(record["forecast_variance"])
        score = _qlike(target, forecast_value)
        matured_at = now().astimezone(timezone.utc).isoformat()
        ledger.append_event(
            forecast_id,
            "MATURED",
            occurred_at_utc=matured_at,
            reason_code="H_OBSERVED_BARS_ARRIVED_AFTER_COMMIT",
            target_sha256=target_hash,
            target_variance=target,
            details={
                "qlike": score,
                "row_count": h,
                "first_post_origin_date": pd.Timestamp(target_rows.trade_date.iloc[0])
                .date()
                .isoformat(),
                "last_post_origin_date": pd.Timestamp(target_rows.trade_date.iloc[-1])
                .date()
                .isoformat(),
                "ingestion_evidence": "PostgreSQL pipeline ingested_at > forecast commit; not authenticated provider availability",
                "source_pit": "UNVERIFIED",
            },
        )
        ledger.append_event(
            forecast_id,
            "SCORED",
            occurred_at_utc=now().astimezone(timezone.utc).isoformat(),
            reason_code="FROZEN_QLIKE_SCORED_ONCE",
            target_sha256=target_hash,
            target_variance=target,
            qlike=score,
            details={
                "protocol_sha256": protocol["protocol_sha256"],
                "source_pit": "UNVERIFIED",
            },
        )
        outcomes.append(
            {
                "forecast_id": forecast_id,
                "status": "SCORED",
                "horizon": h,
                "target_variance": target,
                "qlike": score,
            }
        )
    return {
        "status": "MATURITY_PROCESSED",
        "outcomes": outcomes,
        "source_read_at_utc": metadata.get("read_finished_at_utc"),
        "source_pit": "UNVERIFIED",
        "ledger": ledger.status(),
    }


def status(ledger_path: str | Path = DEFAULT_LEDGER) -> dict[str, Any]:
    ledger = SQLiteForecastLedger(ledger_path)
    entries = ledger.list_forecasts()
    grouped: dict[str, dict[str, dict[str, dict[str, int]]]] = {}
    scored: dict[str, dict[str, list[float]]] = {}
    for entry in entries:
        forecast = entry["forecast"]
        classification = forecast["classification"]
        horizon = str(forecast["horizon"])
        latest = entry["latest_status"]
        grouped.setdefault(classification, {}).setdefault(horizon, {}).setdefault(
            latest, {"count": 0}
        )
        grouped[classification][horizon][latest]["count"] += 1
        event = entry.get("latest_event") or {}
        if latest == "SCORED" and event.get("qlike") is not None:
            scored.setdefault(classification, {}).setdefault(horizon, []).append(
                float(event["qlike"])
            )
    summaries = {}
    for classification, by_horizon in scored.items():
        summaries[classification] = {}
        for horizon, losses in by_horizon.items():
            values = np.asarray(losses, dtype=float)
            summaries[classification][horizon] = {
                "n": int(values.size),
                "mean_qlike": float(values.mean()),
                "median_qlike": float(np.median(values)),
                "min_qlike": float(values.min()),
                "max_qlike": float(values.max()),
                "interpretation": "descriptive_only_no_inference",
            }
    return {
        "forecast_count": len(entries),
        "by_classification_horizon_status": grouped,
        "descriptive_qlike_by_classification_horizon": summaries,
        "synthetic_and_empirical_are_separate_groups": True,
        "pit_status": "UNVERIFIED",
    }


def audit(
    protocol_path: str | Path = DEFAULT_PROTOCOL,
    ledger_path: str | Path = DEFAULT_LEDGER,
    run_dir: str | Path | None = None,
) -> dict[str, Any]:
    protocol = load_protocol(protocol_path)
    source_code_hashes = _verify_protocol_code_hashes(protocol)
    ledger_result = SQLiteForecastLedger(ledger_path).verify()
    result = {
        "status": "OK",
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol["protocol_sha256"],
        "ledger": ledger_result,
        "protocol_source_code_hashes": source_code_hashes,
        "stored_input_hash_integrity": "VERIFIED_VIA_LEDGER_CHAIN",
        "source_rows_rechecked_by_audit": False,
        "source_rows_rechecked_during": "mature_once compares current pre-origin source content hash before scoring",
        "trusted_external_timestamp": False,
        "source_identity": "UNVERIFIED",
        "historical_pit": "UNVERIFIED",
    }
    if run_dir is not None:
        result["verified_run"] = verify_run_manifest(run_dir)
    return result


def synthetic_lifecycle_demo(
    *,
    protocol_path: str | Path = DEFAULT_PROTOCOL,
    ledger_path: str | Path,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Demonstrate commit→maturity→score using isolated deterministic fixtures."""
    protocol = load_protocol(protocol_path)
    ledger_path = Path(ledger_path)
    if (
        ledger_path.exists()
        or Path(str(ledger_path) + "-wal").exists()
        or Path(str(ledger_path) + "-shm").exists()
    ):
        raise ForwardWorkflowError(
            "synthetic demo refuses an existing ledger path to prevent empirical/synthetic mixing"
        )
    committed = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    precommit_read = committed - pd.Timedelta(seconds=1)
    returns = np.array(
        [
            0.002,
            -0.001,
            0.003,
            -0.004,
            0.0015,
            0.0008,
            -0.0022,
            0.0011,
            0.0041,
            -0.0017,
            0.0025,
            -0.0032,
            0.0018,
            0.0007,
            -0.0014,
            0.0031,
            -0.0028,
            0.0013,
            0.0022,
            -0.0011,
            0.0016,
            -0.0009,
            0.0027,
            -0.0034,
            0.0019,
            0.0006,
            -0.0018,
            0.0023,
            -0.0004,
            0.0014,
            -0.0021,
            0.0033,
            -0.0012,
            0.0026,
            -0.0019,
            0.0011,
            -0.0024,
            0.0017,
            -0.0008,
            0.0029,
            -0.0016,
            0.001,
            -0.0027,
            0.0035,
            -0.0013,
            0.0021,
            -0.002,
            0.0012,
            -0.0006,
            0.0024,
            -0.0011,
            0.0019,
            -0.0022,
            0.003,
            -0.0015,
            0.0016,
            -0.0007,
            0.0028,
            -0.0019,
            0.0013,
            -0.0026,
            0.0022,
            -0.0008,
            0.0017,
            -0.0014,
            0.0025,
            -0.002,
            0.001,
            -0.0005,
            0.0021,
            -0.0018,
        ]
    )
    closes = 2300.0 * np.exp(np.r_[0.0, np.cumsum(returns)])
    state, _ = ewma_state(closes[:36])
    origin = "2026-03-01"
    synthetic_input_hash = _sha(
        {
            "fixture": "fixed-close-path-v1",
            "observations": 36,
            "close_path_sha256": _sha(closes[:36].tolist()),
        }
    )
    config = {
        "model_id": "ewma_lambda_0_94",
        "lambda": LAMBDA,
        "variance_floor": FLOOR,
        "horizons": list(HORIZONS),
    }
    state_hash = _sha(
        {"state": state, "origin": origin, "input_sha256": synthetic_input_hash}
    )
    model_code_hash, model_code_components = model_code_fingerprint(protocol)
    records = [
        {
            "protocol_version": protocol["protocol_version"],
            "protocol_sha256": protocol["protocol_sha256"],
            "created_at_utc": committed.isoformat(),
            "clock_claim": "SYNTHETIC_FIXTURE_CLOCK",
            "source": "synthetic_fixture",
            "instrument": "SYNTHETIC:XAUUSD",
            "frequency": "1d",
            "snapshot_id": synthetic_input_hash,
            "source_watermark": {"max_synthetic_origin": origin},
            "origin": origin,
            "origin_completion_status": "SYNTHETIC_FIXTURE",
            "observed_read_at_utc": precommit_read.isoformat(),
            "eligible_row_count": 36,
            "input_sha256": synthetic_input_hash,
            "origin_row_sha256": _sha(
                {"fixture": "origin", "close": float(closes[35])}
            ),
            "model_id": protocol["model"]["model_id"],
            "model_code_sha256": model_code_hash,
            "model_code_components": model_code_components,
            "model_config_sha256": _sha(config),
            "model_state_sha256": state_hash,
            "horizon": horizon,
            "target_definition": protocol["target"]["formula"],
            "forecast_variance": max(horizon * state, FLOOR),
            "expected_next_observed_bar_count": horizon,
            "classification": "SYNTHETIC_TEST",
        }
        for horizon in HORIZONS
    ]
    ledger = SQLiteForecastLedger(ledger_path)
    committed_rows = ledger.append_forecast_batch(records)
    by_h = {int(row["horizon"]): row for row in records}
    for horizon, result in zip(HORIZONS, committed_rows):
        if result["status"] == "COMMITTED":
            ledger.append_event(
                result["forecast_id"],
                "PENDING",
                occurred_at_utc=committed.isoformat(),
                reason_code="SYNTHETIC_FIXTURE_AWAITING_SIMULATED_BARS",
            )
        target = float(np.square(returns[35 : 35 + horizon]).sum())
        target_hash = _sha(
            {
                "fixture": "synthetic_target_v1",
                "horizon": horizon,
                "return_path_sha256": _sha(returns[35 : 35 + horizon].tolist()),
            }
        )
        forecast_value = float(by_h[horizon]["forecast_variance"])
        loss = _qlike(target, forecast_value)
        # Appending on an idempotent replay is safe only for a fresh, isolated ledger.
        if result["status"] == "COMMITTED":
            ledger.append_event(
                result["forecast_id"],
                "MATURED",
                occurred_at_utc=(committed + pd.Timedelta(seconds=1)).isoformat(),
                reason_code="SYNTHETIC_FIXTURE_MATURED",
                target_sha256=target_hash,
                target_variance=target,
                details={"fixture_only": True, "qlike": loss},
            )
            ledger.append_event(
                result["forecast_id"],
                "SCORED",
                occurred_at_utc=(committed + pd.Timedelta(seconds=2)).isoformat(),
                reason_code="SYNTHETIC_FIXTURE_SCORED",
                target_sha256=target_hash,
                target_variance=target,
                qlike=loss,
                details={"fixture_only": True},
            )
    return {
        "status": "SYNTHETIC_LIFECYCLE_COMPLETE",
        "classification": "SYNTHETIC_TEST",
        "forecasts": [
            {
                "horizon": h,
                "forecast_variance": by_h[h]["forecast_variance"],
                "target_variance": float(np.square(returns[35 : 35 + h]).sum()),
                "qlike": _qlike(
                    float(np.square(returns[35 : 35 + h]).sum()),
                    float(by_h[h]["forecast_variance"]),
                ),
            }
            for h in HORIZONS
        ],
        "ledger": ledger.status(),
        "ledger_audit": ledger.verify(),
        "empirical_source_used": False,
        "postgresql_accessed": False,
        "synthetic_rows_or_returns_persisted": False,
    }


def write_run_artifacts(
    operation: str,
    result: dict[str, Any],
    *,
    output_root: str | Path = "reports/figures",
    protocol_path: str | Path = DEFAULT_PROTOCOL,
    ledger_path: str | Path = DEFAULT_LEDGER,
    run_dir: str | Path | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Write safe, timestamped result/protocol/code hashes plus a manifest."""
    run_dir = (
        Path(run_dir)
        if run_dir is not None
        else create_run_directory(output_root, now=now)
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(run_dir)
    protocol_file = Path(protocol_path)
    protocol_raw = protocol_file.read_bytes()
    try:
        protocol_payload = json.loads(protocol_raw)
        protocol_sha = protocol_payload.get("protocol_sha256")
    except (UnicodeDecodeError, json.JSONDecodeError):
        protocol_payload = {"invalid_json": True}
        protocol_sha = None
    protocol_copy = run_dir / "protocol.json"
    protocol_copy.write_bytes(protocol_raw)
    result_path = run_dir / "result.json"
    result_path.write_text(
        json.dumps(result, sort_keys=True, indent=2, default=str, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    code_files = [
        Path("src/quant/eda/forward_workflow.py"),
        Path("src/quant/eda/forward_cli.py"),
        Path("src/quant/eda/forward_warehouse.py"),
        Path("src/quant/eda/forecast_ledger.py"),
        Path("src/quant/eda/phase15_3_fair_cutoff.py"),
    ]
    code_hashes = {
        str(path): _sha(path.read_bytes()) for path in code_files if path.is_file()
    }
    artifacts = {}
    paths = [protocol_copy, result_path]
    ledger_file = Path(ledger_path)
    if ledger_file.is_file() and ledger_file.parent.resolve() == run_dir.resolve():
        paths.append(ledger_file)
    for path in paths:
        payload = path.read_bytes()
        artifacts[path.name] = {"sha256": _sha(payload), "bytes": len(payload)}
    protocol_body_hash = (
        _sha(
            {
                key: value
                for key, value in protocol_payload.items()
                if key != "protocol_sha256"
            }
        )
        if not protocol_payload.get("invalid_json")
        else None
    )
    protocol_verified = (
        protocol_body_hash is not None and protocol_body_hash == protocol_sha
    )
    manifest = {
        "schema_version": 1,
        "operation": operation,
        "created_at_utc": (now or datetime.now(timezone.utc))
        .astimezone(timezone.utc)
        .isoformat(),
        "protocol_sha256": protocol_sha,
        "protocol_verified": protocol_verified,
        "code_sha256": code_hashes,
        "artifacts": artifacts,
        "ledger_path": str(ledger_path),
        "classification": result.get("classification"),
        "status": result.get("status"),
        "raw_rows_or_credentials_persisted": False,
    }
    if ledger_file.is_file():
        ledger_audit = SQLiteForecastLedger(ledger_file).verify()
        manifest["ledger_head"] = {
            "record_count": ledger_audit["record_count"],
            "head_sha256": ledger_audit["head_sha256"],
            "forecast_count": ledger_audit["forecast_count"],
            "event_count": ledger_audit["event_count"],
        }
    manifest["manifest_sha256"] = _sha(manifest)
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    verification = verify_run_manifest(run_dir)
    if verification["status"] != "OK":
        raise ForwardWorkflowError("new run manifest failed self-verification")
    return {
        "run_dir": str(run_dir),
        "manifest_sha256": manifest["manifest_sha256"],
        "manifest_verification": verification,
    }


def create_run_directory(
    output_root: str | Path = "reports/figures", *, now: datetime | None = None
) -> Path:
    stamp = (now or datetime.now(timezone.utc)).astimezone(ZoneInfo("Asia/Bangkok"))
    stem = stamp.strftime("%Y-%m-%d_%H-%M-%S_xauusd_phase21_forward")
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    run_dir = root / stem
    suffix = 1
    while True:
        try:
            run_dir.mkdir()
            return run_dir
        except FileExistsError:
            run_dir = root / f"{stem}_{suffix:02d}"
            suffix += 1


def verify_run_manifest(run_dir: str | Path) -> dict[str, Any]:
    root = Path(run_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    recorded = manifest.get("manifest_sha256")
    body = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    if _sha(body) != recorded:
        raise ForwardWorkflowError("run manifest checksum mismatch")
    for name, descriptor in manifest.get("artifacts", {}).items():
        payload = (root / name).read_bytes()
        if _sha(payload) != descriptor.get("sha256") or len(payload) != descriptor.get(
            "bytes"
        ):
            raise ForwardWorkflowError(f"run artifact checksum mismatch: {name}")
    try:
        protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
        protocol_body = {
            key: value for key, value in protocol.items() if key != "protocol_sha256"
        }
        protocol_verified = _sha(protocol_body) == protocol.get("protocol_sha256")
    except (UnicodeDecodeError, json.JSONDecodeError):
        protocol_verified = False
    if protocol_verified != manifest.get("protocol_verified"):
        raise ForwardWorkflowError(
            "run protocol verification status does not match manifest"
        )
    for relative, expected in manifest.get("code_sha256", {}).items():
        path = Path(relative)
        if not path.is_file() or _sha(path.read_bytes()) != expected:
            raise ForwardWorkflowError(f"run code checksum mismatch: {relative}")
    return {
        "status": "OK",
        "run_dir": str(root),
        "manifest_sha256": recorded,
        "artifact_count": len(manifest.get("artifacts", {})),
        "protocol_verified": protocol_verified,
    }
