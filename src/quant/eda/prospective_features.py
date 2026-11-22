"""Prospective XAUUSD feature forecasts and delayed labels from PostgreSQL snapshots."""

from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from quant.data.warehouse import commit_snapshot_transaction, get_engine
from quant.eda.features.registry import build_candidate_features


PROTOCOL_ID = "quant_xau_reported_volume_incremental_v1"
PROTOCOL_VERSION = "1.7.0"
BASELINE_DECAY = 0.94
VARIANCE_FLOOR = 1e-12
VOLUME_LOOKBACK = 20
MINIMUM_TRAINING_ORIGINS = 250
RIDGE_ALPHA = 1.0
PROSPECTIVE_TEST_SIZE = 252
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_BLOCK_LENGTH = 20
BOOTSTRAP_SEED = 49048

PROTOCOL_PATH = Path("research/prospective/volume_shock_protocol_v8.json")
LEDGER_PATH = Path("research/prospective/volume_shock_events_v8.jsonl")
AUTHORIZATION_PATH = Path("docs/source_use/xauusd_ml_authorization.json")

MARKET_QUERY = """
SELECT trade_date, symbol, close, price_status, ohlc_valid, volume, volume_status,
       source, source_timestamp_th, ingested_at, provider_timestamp_raw,
       provider_symbol, source_exchange, source_interval
FROM public.market_prices
WHERE symbol = 'XAUUSD'
ORDER BY trade_date ASC
"""

REQUIRED_COLUMNS = (
    "trade_date",
    "symbol",
    "close",
    "price_status",
    "ohlc_valid",
    "volume",
    "volume_status",
    "source",
    "source_timestamp_th",
    "ingested_at",
    "provider_timestamp_raw",
    "provider_symbol",
    "source_exchange",
    "source_interval",
)


class ProspectiveFeatureError(ValueError):
    """The prospective protocol, data snapshot, or append-only ledger is invalid."""


def _source_use_provenance(
    path: str | Path | None = None, protocol: dict[str, Any] | None = None
) -> dict[str, str] | None:
    """Return scoped authorization hashes only when source, use, and protocol match."""
    authorization_path = Path(
        path
        or os.environ.get("QUANT_SOURCE_USE_AUTHORIZATION", str(AUTHORIZATION_PATH))
    )
    try:
        manifest_bytes = authorization_path.read_bytes()
        authorization = json.loads(manifest_bytes)
        if (
            authorization.get("status") != "AUTHORIZED"
            or authorization.get("review_status") != "APPROVED"
            or not str(authorization.get("reviewed_by", "")).strip()
            or authorization.get("source") != "tradingview"
            or authorization.get("instrument") != "XAUUSD"
            or not {"machine_learning_training", "machine_learning_testing"}.issubset(
                set(authorization.get("permitted_uses", []))
            )
        ):
            return None
        try:
            reviewed_at = datetime.fromisoformat(
                str(authorization["reviewed_at"]).replace("Z", "+00:00")
            )
            if reviewed_at.tzinfo is None:
                return None
        except (ValueError, KeyError):
            return None
        if protocol is not None and (
            authorization.get("protocol_id") != protocol.get("protocol_id")
            or authorization.get("protocol_sha256") != protocol.get("protocol_sha256")
        ):
            return None
        evidence_path = (
            authorization_path.parent / authorization["evidence_path"]
        ).resolve()
        evidence = evidence_path.read_bytes()
        evidence_sha256 = hashlib.sha256(evidence).hexdigest()
        if (
            not evidence
            or evidence_sha256 != authorization.get("evidence_sha256")
            or evidence_sha256 != authorization.get("reviewed_evidence_sha256")
        ):
            return None
        return {
            "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "evidence_sha256": evidence_sha256,
            "protocol_sha256": str(protocol["protocol_sha256"]) if protocol else "",
        }
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None


def _source_use_authorized(
    path: str | Path | None = None, protocol: dict[str, Any] | None = None
) -> bool:
    return _source_use_provenance(path, protocol) is not None


def _source_use_block(
    path: str | Path | None = None, protocol: dict[str, Any] | None = None
) -> dict[str, Any] | None:
    if _source_use_authorized(path, protocol):
        return None
    resolved_path = path or os.environ.get(
        "QUANT_SOURCE_USE_AUTHORIZATION", str(AUTHORIZATION_PATH)
    )
    return {
        "status": "BLOCKED_SOURCE_RIGHTS",
        "source": "tradingview",
        "instrument": "XAUUSD",
        "authorization_path": str(resolved_path),
        "database_read": False,
        "ledger_write": False,
        "required_evidence": "Hash-verified written authorization scoped to ML training and testing",
    }


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str
    ).encode("utf-8")


def _sha(value: Any) -> str:
    payload = value if isinstance(value, bytes) else _canonical_bytes(value)
    return hashlib.sha256(payload).hexdigest()


def _source_fingerprint(rows: pd.DataFrame) -> str:
    if rows.empty:
        raise ProspectiveFeatureError("cannot fingerprint an empty market history")
    records = []
    for row in rows.loc[:, REQUIRED_COLUMNS].to_dict(orient="records"):
        close = float(row["close"])
        records.append(
            {
                "trade_date": pd.Timestamp(row["trade_date"]).date().isoformat(),
                "symbol": str(row["symbol"]),
                "close_float_hex": close.hex(),
                "price_status": str(row["price_status"]),
                "ohlc_valid": bool(row["ohlc_valid"]),
                "volume": int(row["volume"]) if pd.notna(row["volume"]) else None,
                "volume_status": str(row["volume_status"]),
                "source": str(row["source"]),
                "source_timestamp_th": str(row["source_timestamp_th"]),
                "ingested_at": str(row["ingested_at"]),
                "provider_timestamp_raw": str(row["provider_timestamp_raw"]),
                "provider_symbol": str(row["provider_symbol"]),
                "source_exchange": str(row["source_exchange"]),
                "source_interval": str(row["source_interval"]),
            }
        )
    return _sha(records)


def _validate_market_rows(rows: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(REQUIRED_COLUMNS).difference(rows.columns))
    if missing:
        raise ProspectiveFeatureError(
            f"XAUUSD snapshot lacks required columns: {missing}"
        )
    result = (
        rows.loc[:, REQUIRED_COLUMNS]
        .copy()
        .sort_values("trade_date", kind="stable")
        .reset_index(drop=True)
    )
    dates = pd.to_datetime(result["trade_date"], errors="coerce")
    if (
        result.empty
        or dates.isna().any()
        or dates.duplicated().any()
        or not dates.is_monotonic_increasing
    ):
        raise ProspectiveFeatureError(
            "XAUUSD trade_date must be nonempty, unique, and chronological"
        )
    if not result["symbol"].eq("XAUUSD").all():
        raise ProspectiveFeatureError("source snapshot contains a non-XAUUSD row")
    if (
        not result["price_status"].eq("observed").all()
        or not result["ohlc_valid"].astype(bool).all()
    ):
        raise ProspectiveFeatureError("XAUUSD price-quality checks failed")
    close = pd.to_numeric(result["close"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(close).all() or (close <= 0).any():
        raise ProspectiveFeatureError("XAUUSD closes must be finite and positive")
    for column in ("source", "provider_symbol", "source_exchange", "source_interval"):
        if result[column].isna().any() or result[column].nunique(dropna=False) != 1:
            raise ProspectiveFeatureError(
                f"XAUUSD {column} identity must be complete and stable"
            )
    ingestion = pd.to_datetime(result["ingested_at"], errors="coerce", utc=True)
    if ingestion.isna().any():
        raise ProspectiveFeatureError(
            "XAUUSD ingested_at values must be timezone-aware and parseable"
        )
    result["trade_date"] = dates
    result["close"] = close
    result["volume"] = pd.to_numeric(result["volume"], errors="coerce")
    return result


def _read_snapshot(
    engine: Engine, before_clock=None
) -> tuple[pd.DataFrame, dict[str, Any], Any]:
    """Read market observations and a DB clock/watermark in one read-only snapshot."""
    with engine.connect() as connection:
        connection.exec_driver_sql("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
        metadata = (
            connection.execute(
                text(
                    "SELECT current_database() AS database_name, current_user AS database_role, "
                    "current_setting('transaction_read_only') AS transaction_read_only, "
                    "txid_current_snapshot()::text AS snapshot_id, transaction_timestamp() AS snapshot_started_at, "
                    "current_date AS database_date, inet_server_addr()::text AS server_address, "
                    "inet_server_port() AS server_port"
                )
            )
            .mappings()
            .one()
        )
        if metadata["transaction_read_only"] != "on":
            raise ProspectiveFeatureError("database connection is not read-only")
        rows = pd.read_sql(text(MARKET_QUERY), connection)
        rows = _validate_market_rows(rows)
        provisional = {
            "database": str(metadata["database_name"]),
            "database_role": str(metadata["database_role"]),
            "database_snapshot_id": str(metadata["snapshot_id"]),
            "snapshot_started_at": pd.Timestamp(
                metadata["snapshot_started_at"]
            ).isoformat(),
            "database_date": pd.Timestamp(metadata["database_date"]).date().isoformat(),
            "server_address": str(metadata["server_address"]),
            "server_port": int(metadata["server_port"]),
            "transaction_read_only": True,
            "row_count": int(len(rows)),
            "latest_trade_date": rows["trade_date"].iloc[-1].date().isoformat(),
            "latest_ingested_at": str(rows["ingested_at"].iloc[-1]),
            "source_fingerprint": _source_fingerprint(rows),
        }
        transformed = before_clock(rows, provisional) if before_clock else None
        read_finished_at = connection.execute(
            text("SELECT clock_timestamp()")
        ).scalar_one()
        commit_snapshot_transaction(connection)
    provisional["read_finished_at"] = pd.Timestamp(read_finished_at).isoformat()
    return rows, provisional, transformed


def _rolling_values(rows: pd.DataFrame) -> dict[str, np.ndarray]:
    close = rows["close"].to_numpy(dtype=float)
    volume = rows["volume"].to_numpy(dtype=float)
    log_return = np.r_[np.nan, np.diff(np.log(close))]
    squared_return = np.square(log_return)
    ewma = np.full(len(rows), np.nan, dtype=float)
    finite_returns = np.flatnonzero(np.isfinite(squared_return))
    if len(finite_returns):
        state = float(squared_return[finite_returns[0]])
        ewma[finite_returns[0]] = state
        for index in range(finite_returns[0] + 1, len(rows)):
            if not np.isfinite(squared_return[index]):
                continue
            state = BASELINE_DECAY * state + (1.0 - BASELINE_DECAY) * float(
                squared_return[index]
            )
            ewma[index] = state
    volume_surprise = np.full(len(rows), np.nan, dtype=float)
    volume_status = rows["volume_status"].astype(str).to_numpy()
    for index in range(VOLUME_LOOKBACK, len(rows)):
        prior = volume[index - VOLUME_LOOKBACK : index]
        current = volume[index]
        statuses = volume_status[index - VOLUME_LOOKBACK : index + 1]
        if (
            not np.isfinite(prior).all()
            or not np.isfinite(current)
            or (prior <= 0).any()
            or current <= 0
            or not np.all(statuses == "observed")
        ):
            continue
        volume_surprise[index] = math.log(float(current / np.median(prior)))
    features = build_candidate_features(
        pd.DataFrame({"close": close}, index=pd.RangeIndex(len(close)))
    )
    rv20 = features["realized_volatility_20"].to_numpy(dtype=float)
    return {
        "log_return": log_return,
        "squared_return": squared_return,
        "ewma_variance": ewma,
        "rv20": rv20,
        "volume_surprise": volume_surprise,
    }


def _fit_development_model(
    rows: pd.DataFrame, training_end_date: str
) -> dict[str, Any]:
    values = _rolling_values(rows)
    dates = rows["trade_date"].dt.strftime("%Y-%m-%d").to_numpy()
    x_values, y_values, origins = [], [], []
    for origin_index in range(VOLUME_LOOKBACK, len(rows) - 1):
        target_index = origin_index + 1
        if dates[target_index] > training_end_date:
            break
        signal = values["volume_surprise"][origin_index]
        baseline = values["ewma_variance"][origin_index]
        target = values["squared_return"][target_index]
        if not (np.isfinite(signal) and np.isfinite(baseline) and np.isfinite(target)):
            continue
        x_values.append([math.log(max(float(baseline), VARIANCE_FLOOR)), float(signal)])
        y_values.append(math.log(max(float(target), VARIANCE_FLOOR)))
        origins.append(dates[origin_index])
    if len(x_values) < MINIMUM_TRAINING_ORIGINS:
        raise ProspectiveFeatureError(
            f"development training has {len(x_values)} rows; minimum is {MINIMUM_TRAINING_ORIGINS}"
        )
    x = np.asarray(x_values, dtype=float)
    y = np.asarray(y_values, dtype=float)
    x_mean = x.mean(axis=0)
    x_scale = x.std(axis=0, ddof=0)
    x_scale[x_scale == 0] = 1.0
    z = (x - x_mean) / x_scale
    y_mean = float(y.mean())
    beta = np.linalg.solve(
        z.T @ z + RIDGE_ALPHA * np.eye(z.shape[1]), z.T @ (y - y_mean)
    )
    training_pairs = {
        "origin_dates": origins,
        "x_float_hex": [[float(v).hex() for v in pair] for pair in x],
        "y_float_hex": [float(v).hex() for v in y],
    }
    return {
        "model_id": "ridge_log_next_squared_return_ewma_plus_reported_volume_surprise_v1",
        "alpha": RIDGE_ALPHA,
        "x_columns": ["log_ewma_variance_094", "log_reported_volume_ratio_20"],
        "x_mean": [float(v) for v in x_mean],
        "x_scale": [float(v) for v in x_scale],
        "beta": [float(v) for v in beta],
        "intercept": y_mean,
        "training_origin_count": len(x_values),
        "training_first_origin": origins[0],
        "training_last_origin": origins[-1],
        "training_target_end_date": training_end_date,
        "training_data_sha256": _sha(training_pairs),
    }


def _predict_candidate(
    model: dict[str, Any], ewma_variance: float, volume_surprise: float
) -> float:
    x = np.array(
        [math.log(max(ewma_variance, VARIANCE_FLOOR)), volume_surprise], dtype=float
    )
    z = (x - np.asarray(model["x_mean"], dtype=float)) / np.asarray(
        model["x_scale"], dtype=float
    )
    log_variance = float(
        model["intercept"] + z @ np.asarray(model["beta"], dtype=float)
    )
    if not math.isfinite(log_variance) or abs(log_variance) > 600:
        raise ProspectiveFeatureError(
            "candidate model produced a nonfinite or unsafe log variance"
        )
    return max(float(math.exp(log_variance)), VARIANCE_FLOOR)


def _protocol_body(protocol: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in protocol.items() if key != "protocol_sha256"}


def load_protocol(path: str | Path = PROTOCOL_PATH) -> dict[str, Any]:
    protocol = json.loads(Path(path).read_text(encoding="utf-8"))
    if (
        protocol.get("protocol_id") != PROTOCOL_ID
        or protocol.get("protocol_version") != PROTOCOL_VERSION
    ):
        raise ProspectiveFeatureError("unexpected prospective protocol identity")
    if _sha(_protocol_body(protocol)) != protocol.get("protocol_sha256"):
        raise ProspectiveFeatureError("prospective protocol hash mismatch")
    expected = protocol.get("implementation_sha256")
    current = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if expected != current:
        raise ProspectiveFeatureError(
            "prospective implementation changed after protocol freeze"
        )
    transform_path = Path(__file__).with_name("features") / "registry.py"
    transform_hash = hashlib.sha256(transform_path.read_bytes()).hexdigest()
    if protocol.get("transform_sha256") != transform_hash:
        raise ProspectiveFeatureError(
            "shared feature transform changed after protocol freeze"
        )
    return protocol


def initialize_protocol(
    path: str | Path = PROTOCOL_PATH, engine: Engine | None = None
) -> dict[str, Any]:
    protocol_path = Path(path)
    if protocol_path.exists():
        return load_protocol(protocol_path)
    rows, metadata, _ = _read_snapshot(engine or get_engine())
    created_at = metadata["read_finished_at"]
    start_date = max(metadata["database_date"], metadata["latest_trade_date"])
    protocol = {
        "protocol_id": PROTOCOL_ID,
        "protocol_version": PROTOCOL_VERSION,
        "status": "BLOCKED_SOURCE_RIGHTS",
        "created_at": created_at,
        "protocol_start_date_utc": metadata["database_date"],
        "eligible_origin_trade_date_strictly_after": start_date,
        "database": metadata["database"],
        "source_table": "public.market_prices",
        "source_filter": "symbol = 'XAUUSD'",
        "baseline_snapshot": {
            "database_snapshot_id": metadata["database_snapshot_id"],
            "latest_trade_date": metadata["latest_trade_date"],
            "latest_ingested_at": metadata["latest_ingested_at"],
            "row_count": metadata["row_count"],
            "source_fingerprint": metadata["source_fingerprint"],
            "source_identity": {
                "source": str(rows["source"].iloc[-1]),
                "provider_symbol": str(rows["provider_symbol"].iloc[-1]),
                "source_exchange": str(rows["source_exchange"].iloc[-1]),
                "source_interval": str(rows["source_interval"].iloc[-1]),
            },
        },
        "hypothesis": {
            "hypothesis_id": "H49-XAU-REPORTED-VOLUME-SHOCK",
            "statement": "A positive shock in the provider-reported XAUUSD volume field adds information about the next native XAUUSD squared return beyond the fixed EWMA(0.94) variance state.",
            "candidate_feature_id": "xauusd_reported_volume_log_ratio_20",
            "formula": "ln(volume_t / median(volume_{t-20},...,volume_{t-1}))",
            "target": "(ln(close_{t+1}/close_t))^2 for the next native XAUUSD row",
            "horizon_native_rows": 1,
            "prior_work": "Distinct from the prior price-only volatility feature families; Phase46 retained a reported-volume lead but did not compute it. This is a prospective falsification protocol, not a claim of novelty beyond the reviewed catalog.",
            "source_semantics": "Uses the stored provider-reported numeric field only; economic unit is unverified and no trade-count interpretation is assumed.",
        },
        "features": {
            "candidate": "xauusd_reported_volume_log_ratio_20",
            "baseline_state_feature": "EWMA variance with decay 0.94, update through the origin close",
            "comparison_feature": "realized_volatility_20 retained as a duplicate-history comparator, not a new hypothesis",
        },
        "baseline_provenance": {
            "ewma_algorithm": "recursive EWMA of squared close log returns, initialized to the first finite squared return and updated through the origin",
            "reproduction_scope": "Forecast event stores the resulting baseline state and full-history source fingerprint; reproducing the state requires the same unchanged database history. The event does not archive all historical close rows.",
        },
        "candidate_model": {
            "model_id": "ridge_log_next_squared_return_ewma_plus_reported_volume_surprise_v1",
            "fit_rule": "Fit once at the first eligible prospective origin using only labeled pairs whose target trade_date is no later than the frozen baseline latest_trade_date. Standardize each predictor using that training set; Ridge alpha=1.0; intercept unpenalized; response log(max(next_squared_return,1e-12)). Freeze coefficients for the entire prospective sample.",
            "minimum_training_origins": MINIMUM_TRAINING_ORIGINS,
            "predictors": ["log_ewma_variance_094", "log_reported_volume_ratio_20"],
        },
        "evaluation": {
            "sample": f"first {PROSPECTIVE_TEST_SIZE} eligible forecast origins strictly after protocol_start_date; only origins committed before their next native row is present",
            "sample_size": PROSPECTIVE_TEST_SIZE,
            "primary_metric": "paired QLIKE difference: candidate model minus EWMA(0.94) baseline",
            "qlike": "ln(max(forecast_variance,1e-12)) + actual_squared_return/max(forecast_variance,1e-12)",
            "uncertainty": "circular moving-block bootstrap of paired differences; 10000 replicates; block length 20; RNG seed 49048; two-sided 95% percentile interval",
            "success_rule": "upper endpoint of the 95% interval is below zero",
            "interim_scoring": "No aggregate scores or intervals are computed/reported before exactly 252 mature prospective targets; no tuning or protocol edits after the first forecast commit.",
            "failure_rule": "Any invalidated/revised origin, target visible at commit, changed protocol/code hash, or invalid source quality invalidates the protocol; no replacements or re-labeling.",
        },
        "timing_contract": {
            "feature_available_at": "Database clock_timestamp sampled after feature computation inside the read-only repeatable-read transaction.",
            "origin_guard": "Forecast only the latest unique XAUUSD trade_date visible in the origin snapshot; reject if any later trade_date is visible.",
            "target_guard": "At a separate later read, target must be the next native row, have trade_date strictly after the UTC decision date, and have been absent from the origin snapshot. Record later snapshot ID and read time; ingested_at is retained as fetch-time provenance, not treated as database first-seen time.",
            "revision_guard": "Recompute the historical source prefix hash at maturity; if any committed input changed, invalidate the origin.",
        },
        "budgets": {
            "hypotheses": 1,
            "candidate_models": 1,
            "prospective_test_origins": PROSPECTIVE_TEST_SIZE,
        },
        "source_policy": "Read-only PostgreSQL; output ledgers are local append-only files. No target query at feature-observation time.",
        "source_use_gate": {
            "authorization_path": str(AUTHORIZATION_PATH),
            "source": "tradingview",
            "instrument": "XAUUSD",
            "required_permitted_uses": [
                "machine_learning_training",
                "machine_learning_testing",
            ],
            "authorization_binding": "Manifest must name this protocol_id and protocol_sha256.",
            "human_review_attestation": "Require APPROVED status, reviewer, timezone-aware review time, and reviewed evidence hash matching the evidence file.",
            "event_provenance": "Record authorization manifest and evidence SHA-256 in every model-fit, forecast, and matured-target event; evaluation requires unchanged provenance.",
            "required_evidence": "Written authorization artifact whose SHA-256 is recorded in the authorization manifest.",
        },
        "implementation_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "transform_sha256": hashlib.sha256(
            (Path(__file__).with_name("features") / "registry.py").read_bytes()
        ).hexdigest(),
    }
    protocol["protocol_sha256"] = _sha(protocol)
    protocol_path.parent.mkdir(parents=True, exist_ok=True)
    with protocol_path.open("x", encoding="utf-8") as handle:
        json.dump(protocol, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")
    return protocol


def _read_events(path: str | Path) -> list[dict[str, Any]]:
    ledger = Path(path)
    if not ledger.exists():
        return []
    events = [
        json.loads(line)
        for line in ledger.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    previous = "0" * 64
    for sequence, record in enumerate(events, start=1):
        body = {key: value for key, value in record.items() if key != "event_sha256"}
        if (
            record.get("sequence") != sequence
            or record.get("previous_event_sha256") != previous
        ):
            raise ProspectiveFeatureError("prospective ledger chain order is invalid")
        event_hash = _sha(body)
        if record.get("event_sha256") != event_hash:
            raise ProspectiveFeatureError("prospective ledger hash mismatch")
        previous = event_hash
    return events


def _validate_protocol_ledger(
    events: list[dict[str, Any]],
    protocol: dict[str, Any],
    *,
    allow_completed_evaluation: bool = False,
) -> None:
    bound_types = {
        "feature_forecast",
        "target_matured",
        "model_fit",
        "origin_invalidated",
        "evaluation_complete",
    }
    bound = [item for item in events if item.get("event_type") in bound_types]
    if any(
        item.get("protocol_sha256") != protocol["protocol_sha256"] for item in bound
    ):
        raise ProspectiveFeatureError(
            "ledger event protocol hash does not match the loaded protocol"
        )
    for event_type in (
        "feature_forecast",
        "target_matured",
        "model_fit",
        "evaluation_complete",
    ):
        selected = [item for item in events if item.get("event_type") == event_type]
        if len(selected) > 1 and event_type in ("model_fit", "evaluation_complete"):
            raise ProspectiveFeatureError(
                f"multiple {event_type} events in prospective ledger"
            )
        if event_type in ("feature_forecast", "target_matured"):
            origins = [item.get("origin_trade_date") for item in selected]
            if len(origins) != len(set(origins)):
                raise ProspectiveFeatureError(
                    f"duplicate {event_type} origins in prospective ledger"
                )
    forecasts = {
        item.get("origin_trade_date")
        for item in events
        if item.get("event_type") == "feature_forecast"
    }
    targets = {
        item.get("origin_trade_date")
        for item in events
        if item.get("event_type") == "target_matured"
    }
    if not targets.issubset(forecasts):
        raise ProspectiveFeatureError("matured target has no matching forecast")
    if not allow_completed_evaluation and any(
        item.get("event_type") == "evaluation_complete" for item in events
    ):
        raise ProspectiveFeatureError(
            "prospective ledger is already frozen by evaluation"
        )


def _append_event(
    path: str | Path, event: dict[str, Any], *, unique_key: str | None = None
) -> dict[str, Any]:
    ledger = Path(path)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(ledger, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        existing = _read_events(ledger)
        if unique_key:
            matches = [
                item for item in existing if item.get("unique_key") == unique_key
            ]
            if matches:
                if matches[-1].get("event_payload_sha256") != _sha(event):
                    raise ProspectiveFeatureError(
                        "duplicate prospective event key has conflicting payload"
                    )
                return matches[-1]
        previous = existing[-1]["event_sha256"] if existing else "0" * 64
        record = {
            "sequence": len(existing) + 1,
            "previous_event_sha256": previous,
            "event_payload_sha256": _sha(event),
            **event,
        }
        if unique_key:
            record["unique_key"] = unique_key
        record["event_sha256"] = _sha(record)
        encoded = (_canonical_bytes(record).decode("utf-8") + "\n").encode("utf-8")
        written = os.write(descriptor, encoded)
        if written != len(encoded):
            raise OSError("incomplete prospective ledger append")
        os.fsync(descriptor)
        return record
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def observe_once(
    *,
    protocol_path: str | Path = PROTOCOL_PATH,
    ledger_path: str | Path = LEDGER_PATH,
    engine: Engine | None = None,
) -> dict[str, Any]:
    """Commit one latest-origin forecast; this function never reads post-origin labels."""
    protocol = load_protocol(protocol_path)
    initial_events = _read_events(ledger_path)
    _validate_protocol_ledger(initial_events, protocol, allow_completed_evaluation=True)
    source_use = _source_use_provenance(protocol=protocol)
    source_block = None if source_use else _source_use_block(protocol=protocol)
    if source_block is not None:
        return source_block
    completed = next(
        (
            item
            for item in initial_events
            if item.get("event_type") == "evaluation_complete"
        ),
        None,
    )
    if completed is not None:
        return {
            "status": "EVALUATION_ALREADY_FROZEN",
            "result": completed["result"],
            "database_read": False,
            "ledger_write": False,
        }
    active_engine = engine or get_engine()
    pending: dict[str, Any] = {}

    def transform(rows: pd.DataFrame, metadata: dict[str, Any]) -> dict[str, Any]:
        latest = rows.iloc[-1]
        origin = latest["trade_date"].date().isoformat()
        eligible_after = protocol["eligible_origin_trade_date_strictly_after"]
        if origin <= eligible_after:
            pending["waiting"] = {
                "origin": origin,
                "eligible_after": eligible_after,
                "latest_ingested_at": str(latest["ingested_at"]),
            }
            return {}
        events = _read_events(ledger_path)
        prior_forecasts = [
            e for e in events if e.get("event_type") == "feature_forecast"
        ]
        if prior_forecasts and origin <= prior_forecasts[-1]["origin_trade_date"]:
            if origin == prior_forecasts[-1]["origin_trade_date"]:
                pending["idempotent"] = prior_forecasts[-1]
                return {}
            raise ProspectiveFeatureError(
                "latest source watermark moved behind the prospective ledger"
            )

        latest_ingested = pd.Timestamp(latest["ingested_at"])
        if latest_ingested.tzinfo is None or latest_ingested.tz_convert(
            "UTC"
        ) <= pd.Timestamp(protocol["created_at"]).tz_convert("UTC"):
            raise ProspectiveFeatureError(
                "eligible origin must have a post-protocol fetch timestamp"
            )
        values = _rolling_values(rows)
        if len(rows) <= VOLUME_LOOKBACK or not np.isfinite(
            values["volume_surprise"][-1]
        ):
            raise ProspectiveFeatureError(
                "latest origin lacks 20 positive observed prior volume rows"
            )
        model_events = [e for e in events if e.get("event_type") == "model_fit"]
        if any(
            e.get("protocol_sha256") != protocol["protocol_sha256"]
            for e in model_events
        ):
            raise ProspectiveFeatureError(
                "model-fit event protocol hash does not match the loaded protocol"
            )
        if model_events:
            model = model_events[0]["model"]
        else:
            baseline_end = protocol["baseline_snapshot"]["latest_trade_date"]
            prefix = rows.loc[
                rows["trade_date"].dt.strftime("%Y-%m-%d").le(baseline_end)
            ].copy()
            if (
                _source_fingerprint(prefix)
                != protocol["baseline_snapshot"]["source_fingerprint"]
            ):
                raise ProspectiveFeatureError(
                    "pre-protocol development data changed after protocol freeze"
                )
            model = _fit_development_model(prefix, baseline_end)
            _append_event(
                ledger_path,
                {
                    "event_type": "model_fit",
                    "protocol_sha256": protocol["protocol_sha256"],
                    "fitted_before_origin": origin,
                    "database_snapshot_id": metadata["database_snapshot_id"],
                    "training_data_sha256": model["training_data_sha256"],
                    "source_use_authorization": source_use,
                    "model": model,
                },
                unique_key="model_fit",
            )

        index = len(rows) - 1
        ewma_variance = float(values["ewma_variance"][index])
        volume_surprise = float(values["volume_surprise"][index])
        candidate_variance = _predict_candidate(model, ewma_variance, volume_surprise)
        dependencies = []
        for row in rows.iloc[max(0, index - VOLUME_LOOKBACK) : index + 1].to_dict(
            orient="records"
        ):
            close_value = float(row["close"])
            dependencies.append(
                {
                    "trade_date": pd.Timestamp(row["trade_date"]).date().isoformat(),
                    "close": close_value,
                    "close_float_hex": close_value.hex(),
                    "volume": int(row["volume"]),
                    "volume_status": str(row["volume_status"]),
                    "source": str(row["source"]),
                    "provider_symbol": str(row["provider_symbol"]),
                    "source_exchange": str(row["source_exchange"]),
                    "source_interval": str(row["source_interval"]),
                    "source_timestamp_th": str(row["source_timestamp_th"]),
                    "provider_timestamp_raw": str(row["provider_timestamp_raw"]),
                    "ingested_at": str(row["ingested_at"]),
                }
            )
        pending["event"] = {
            "event_type": "feature_forecast",
            "origin_trade_date": origin,
            "protocol_sha256": protocol["protocol_sha256"],
            "source_use_authorization": source_use,
            "database": metadata["database"],
            "database_snapshot_id": metadata["database_snapshot_id"],
            "snapshot_started_at": metadata["snapshot_started_at"],
            "max_trade_date_visible_at_origin": metadata["latest_trade_date"],
            "future_target_rows_visible": False,
            "full_history_sha256": metadata["source_fingerprint"],
            "dependency_rows": dependencies,
            "dependency_sha256": _sha(dependencies),
            "feature_values": {
                "xauusd_realized_volatility_20": float(values["rv20"][index]),
                "xauusd_reported_volume_log_ratio_20": volume_surprise,
                "ewma_variance_094": ewma_variance,
            },
            "forecasts": {
                "candidate_model_id": model["model_id"],
                "candidate_variance": candidate_variance,
                "baseline_model_id": "fixed_ewma_variance_094",
                "baseline_variance": max(ewma_variance, VARIANCE_FLOOR),
            },
            "model_fit_sha256": _sha(model),
            "training_origin_count": model["training_origin_count"],
            "source_clock_claim": "The feature is computed from rows visible in this read-only snapshot. ingested_at is fetch-time provenance, not database first-seen time.",
        }
        return pending["event"]

    rows, metadata, _ = _read_snapshot(active_engine, before_clock=transform)
    if "waiting" in pending:
        return {
            "status": "WAITING_FOR_FRESH_INTERNAL_OBSERVATION",
            **pending["waiting"],
            "database_snapshot_id": metadata["database_snapshot_id"],
        }
    if "idempotent" in pending:
        return {
            "status": "IDEMPOTENT_REPLAY",
            "origin": pending["idempotent"]["origin_trade_date"],
            "event_sha256": pending["idempotent"]["event_sha256"],
        }
    event = pending["event"]
    available_at = pd.Timestamp(metadata["read_finished_at"])
    event["feature_available_at"] = available_at.isoformat()
    event["decision_time"] = available_at.isoformat()
    latest_ingested = pd.Timestamp(rows.iloc[-1]["ingested_at"])
    if latest_ingested.tzinfo is None or latest_ingested.tz_convert(
        "UTC"
    ) > available_at.tz_convert("UTC"):
        raise ProspectiveFeatureError(
            "origin ingestion timestamp is later than feature availability"
        )

    # A second fresh read after computation confirms no next row appeared before the decision cut.
    check_rows, check_meta, _ = _read_snapshot(active_engine)
    if (
        check_meta["latest_trade_date"] != event["origin_trade_date"]
        or check_meta["source_fingerprint"] != metadata["source_fingerprint"]
    ):
        raise ProspectiveFeatureError(
            "warehouse advanced or source prefix changed before prospective commit"
        )
    event["decision_cut_confirmation"] = {
        "database_snapshot_id": check_meta["database_snapshot_id"],
        "read_finished_at": check_meta["read_finished_at"],
        "latest_trade_date": check_meta["latest_trade_date"],
        "source_fingerprint": check_meta["source_fingerprint"],
        "no_later_row_visible_after_feature_computation": True,
    }
    record = _append_event(
        ledger_path, event, unique_key=f"forecast:{event['origin_trade_date']}"
    )
    return {
        "status": "FORECAST_COMMITTED",
        "origin": event["origin_trade_date"],
        "candidate_variance": event["forecasts"]["candidate_variance"],
        "baseline_variance": event["forecasts"]["baseline_variance"],
        "feature_available_at": event["feature_available_at"],
        "event_sha256": record["event_sha256"],
    }


def mature_once(
    *,
    protocol_path: str | Path = PROTOCOL_PATH,
    ledger_path: str | Path = LEDGER_PATH,
    engine: Engine | None = None,
) -> dict[str, Any]:
    """Append one-step targets only from a later read-only database snapshot."""
    protocol = load_protocol(protocol_path)
    events = _read_events(ledger_path)
    _validate_protocol_ledger(events, protocol, allow_completed_evaluation=True)
    source_use = _source_use_provenance(protocol=protocol)
    source_block = None if source_use else _source_use_block(protocol=protocol)
    if source_block is not None:
        return source_block
    completed = next(
        (item for item in events if item.get("event_type") == "evaluation_complete"),
        None,
    )
    if completed is not None:
        return {
            "status": "EVALUATION_ALREADY_FROZEN",
            "result": completed["result"],
            "database_read": False,
            "ledger_write": False,
        }
    forecasts = [
        item for item in events if item.get("event_type") == "feature_forecast"
    ]
    invalidated_origins = sorted(
        {
            item.get("origin_trade_date")
            for item in events
            if item.get("event_type") == "origin_invalidated"
        }
    )
    if invalidated_origins:
        return {
            "status": "PROTOCOL_INVALIDATED",
            "origins": invalidated_origins,
            "scores_computed": False,
        }
    labels = {
        item.get("origin_trade_date"): item
        for item in events
        if item.get("event_type") == "target_matured"
    }
    if not forecasts:
        return {"status": "NO_PROSPECTIVE_FORECASTS", "matured": 0}
    rows, metadata, _ = _read_snapshot(engine or get_engine())
    date_strings = rows["trade_date"].dt.strftime("%Y-%m-%d").to_numpy()
    results = []
    for forecast in forecasts:
        origin = forecast["origin_trade_date"]
        if origin in labels:
            results.append({"origin": origin, "status": "ALREADY_MATURED"})
            continue
        matches = np.flatnonzero(date_strings == origin)
        if len(matches) != 1:
            raise ProspectiveFeatureError(
                "committed forecast origin missing or duplicated at maturity"
            )
        origin_index = int(matches[0])
        prefix = rows.iloc[: origin_index + 1]
        if _source_fingerprint(prefix) != forecast["full_history_sha256"]:
            event = {
                "event_type": "origin_invalidated",
                "origin_trade_date": origin,
                "protocol_sha256": protocol["protocol_sha256"],
                "reason": "COMMITTED_SOURCE_PREFIX_CHANGED",
                "observed_at": metadata["read_finished_at"],
                "database_snapshot_id": metadata["database_snapshot_id"],
            }
            _append_event(ledger_path, event, unique_key=f"invalidated:{origin}")
            results.append({"origin": origin, "status": "INVALIDATED_SOURCE_REVISION"})
            continue
        if origin_index + 1 >= len(rows):
            results.append({"origin": origin, "status": "PENDING_NEXT_NATIVE_ROW"})
            continue
        target = rows.iloc[origin_index + 1]
        decision_date = (
            pd.Timestamp(forecast["decision_time"]).tz_convert("UTC").date().isoformat()
        )
        target_date = target["trade_date"].date().isoformat()
        if target_date <= decision_date:
            event = {
                "event_type": "origin_invalidated",
                "origin_trade_date": origin,
                "protocol_sha256": protocol["protocol_sha256"],
                "reason": "NEXT_NATIVE_BAR_DATE_NOT_STRICTLY_AFTER_DECISION_DATE",
                "target_trade_date": target_date,
                "observed_at": metadata["read_finished_at"],
                "database_snapshot_id": metadata["database_snapshot_id"],
            }
            _append_event(ledger_path, event, unique_key=f"invalidated:{origin}")
            results.append(
                {"origin": origin, "status": "INVALIDATED_NONFUTURE_TARGET_DATE"}
            )
            continue
        origin_close = float(rows.iloc[origin_index]["close"])
        target_close = float(target["close"])
        target_return = math.log(target_close / origin_close)
        target_variance = target_return**2
        target_event = {
            "event_type": "target_matured",
            "origin_trade_date": origin,
            "protocol_sha256": protocol["protocol_sha256"],
            "target_trade_date": target_date,
            "target_squared_return": target_variance,
            "target_row_sha256": _sha(
                {
                    "trade_date": target_date,
                    "symbol": str(target["symbol"]),
                    "close_float_hex": target_close.hex(),
                    "price_status": str(target["price_status"]),
                    "ohlc_valid": bool(target["ohlc_valid"]),
                    "ingested_at": str(target["ingested_at"]),
                    "source": str(target["source"]),
                    "provider_symbol": str(target["provider_symbol"]),
                    "source_interval": str(target["source_interval"]),
                    "source_timestamp_th": str(target["source_timestamp_th"]),
                }
            ),
            "target_observed_at": metadata["read_finished_at"],
            "source_use_authorization": source_use,
            "target_database_snapshot_id": metadata["database_snapshot_id"],
            "target_ingested_at": str(target["ingested_at"]),
            "origin_was_latest_at_feature_commit": forecast[
                "future_target_rows_visible"
            ]
            is False,
            "target_absent_from_origin_snapshot": target_date
            not in {row["trade_date"] for row in forecast["dependency_rows"]}
            and forecast["max_trade_date_visible_at_origin"] == origin,
            "availability_evidence": "Target row is absent from the recorded origin snapshot and present in this later read-only snapshot; ingested_at is stored as fetch-time provenance only.",
        }
        if not target_event["target_absent_from_origin_snapshot"]:
            raise ProspectiveFeatureError("target availability guard failed")
        record = _append_event(ledger_path, target_event, unique_key=f"target:{origin}")
        results.append(
            {
                "origin": origin,
                "target_date": target_date,
                "status": "TARGET_MATURED",
                "event_sha256": record["event_sha256"],
            }
        )
    return {
        "status": "MATURITY_CHECK_COMPLETE",
        "results": results,
        "database_snapshot_id": metadata["database_snapshot_id"],
    }


def _qlike(actual: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    safe = np.maximum(forecast, VARIANCE_FLOOR)
    return np.log(safe) + actual / safe


def evaluate_once(
    protocol_path: str | Path = PROTOCOL_PATH, ledger_path: str | Path = LEDGER_PATH
) -> dict[str, Any]:
    """Score the single predeclared sample only after all 252 targets mature."""
    protocol = load_protocol(protocol_path)
    events = _read_events(ledger_path)
    _validate_protocol_ledger(events, protocol, allow_completed_evaluation=True)
    invalidated_origins = sorted(
        {
            item.get("origin_trade_date")
            for item in events
            if item.get("event_type") == "origin_invalidated"
        }
    )
    if invalidated_origins:
        return {
            "status": "PROTOCOL_INVALIDATED",
            "origins": invalidated_origins,
            "scores_computed": False,
        }
    source_use = _source_use_provenance(protocol=protocol)
    source_block = None if source_use else _source_use_block(protocol=protocol)
    if source_block is not None:
        return {**source_block, "scores_computed": False}
    if any(item.get("event_type") == "evaluation_complete" for item in events):
        prior = next(
            item for item in events if item.get("event_type") == "evaluation_complete"
        )
        return {"status": "EVALUATION_ALREADY_FROZEN", "result": prior["result"]}
    forecasts = {
        item["origin_trade_date"]: item
        for item in events
        if item.get("event_type") == "feature_forecast"
    }
    matured = [item for item in events if item.get("event_type") == "target_matured"]
    if len(forecasts) != sum(
        item.get("event_type") == "feature_forecast" for item in events
    ):
        raise ProspectiveFeatureError(
            "duplicate forecast origins in prospective ledger"
        )
    target_origins = [item.get("origin_trade_date") for item in matured]
    if len(target_origins) != len(set(target_origins)):
        raise ProspectiveFeatureError("duplicate target origins in prospective ledger")
    if not set(target_origins).issubset(forecasts):
        raise ProspectiveFeatureError("matured target has no matching forecast")
    matured.sort(key=lambda item: item["origin_trade_date"])
    used_authorizations = [
        item.get("source_use_authorization")
        for item in events
        if item.get("event_type") in {"model_fit", "feature_forecast", "target_matured"}
    ]
    if any(item != source_use for item in used_authorizations):
        return {
            "status": "BLOCKED_SOURCE_RIGHTS",
            "scores_computed": False,
            "reason": "authorization manifest/evidence differs from the frozen event provenance",
        }
    sample_size = int(protocol["evaluation"]["sample_size"])
    if len(matured) < sample_size:
        return {
            "status": "WAITING_FOR_PROSPECTIVE_TARGETS",
            "matured": len(matured),
            "required": sample_size,
            "scores_computed": False,
        }
    chosen = matured[:sample_size]
    actual = np.asarray([item["target_squared_return"] for item in chosen], dtype=float)
    baseline = np.asarray(
        [
            forecasts[item["origin_trade_date"]]["forecasts"]["baseline_variance"]
            for item in chosen
        ],
        dtype=float,
    )
    candidate = np.asarray(
        [
            forecasts[item["origin_trade_date"]]["forecasts"]["candidate_variance"]
            for item in chosen
        ],
        dtype=float,
    )
    if not (
        np.isfinite(actual).all()
        and np.isfinite(baseline).all()
        and np.isfinite(candidate).all()
    ):
        raise ProspectiveFeatureError(
            "nonfinite forecast/target in frozen evaluation sample"
        )
    paired = _qlike(actual, candidate) - _qlike(actual, baseline)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    blocks = int(math.ceil(sample_size / BOOTSTRAP_BLOCK_LENGTH))
    offsets = np.arange(BOOTSTRAP_BLOCK_LENGTH)
    starts = rng.integers(0, sample_size, size=(BOOTSTRAP_REPLICATES, blocks))
    indices = (starts[:, :, None] + offsets[None, None, :]) % sample_size
    indices = indices.reshape(BOOTSTRAP_REPLICATES, -1)[:, :sample_size]
    bootstrap_means = paired[indices].mean(axis=1)
    low, high = np.quantile(bootstrap_means, [0.025, 0.975])
    result = {
        "sample_size": sample_size,
        "first_origin_trade_date": chosen[0]["origin_trade_date"],
        "last_target_trade_date": chosen[-1]["target_trade_date"],
        "candidate_mean_qlike": float(_qlike(actual, candidate).mean()),
        "baseline_mean_qlike": float(_qlike(actual, baseline).mean()),
        "mean_paired_qlike_difference_candidate_minus_baseline": float(paired.mean()),
        "paired_qlike_difference_95pct_circular_moving_block_bootstrap": [
            float(low),
            float(high),
        ],
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_block_length": BOOTSTRAP_BLOCK_LENGTH,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "claim_improvement": bool(high < 0),
        "scope": "single prospective test; one predeclared candidate; no interim score access",
    }
    event = {
        "event_type": "evaluation_complete",
        "protocol_sha256": protocol["protocol_sha256"],
        "result": result,
        "sample_event_sha256": _sha([item["event_sha256"] for item in chosen]),
    }
    record = _append_event(ledger_path, event, unique_key="evaluation_complete")
    return {
        "status": "EVALUATION_COMPLETE",
        "result": result,
        "event_sha256": record["event_sha256"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prospective XAU reported-volume feature protocol"
    )
    parser.add_argument("command", choices=("init", "observe", "mature", "evaluate"))
    parser.add_argument("--protocol", default=str(PROTOCOL_PATH))
    parser.add_argument("--ledger", default=str(LEDGER_PATH))
    args = parser.parse_args()
    if args.command == "init":
        result = initialize_protocol(args.protocol)
        output = {
            "status": result["status"],
            "protocol_sha256": result["protocol_sha256"],
            "eligible_origin_trade_date_strictly_after": result[
                "eligible_origin_trade_date_strictly_after"
            ],
            "baseline_latest_trade_date": result["baseline_snapshot"][
                "latest_trade_date"
            ],
        }
    elif args.command == "observe":
        output = observe_once(protocol_path=args.protocol, ledger_path=args.ledger)
    elif args.command == "mature":
        output = mature_once(protocol_path=args.protocol, ledger_path=args.ledger)
    else:
        output = evaluate_once(protocol_path=args.protocol, ledger_path=args.ledger)
    print(json.dumps(output, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
