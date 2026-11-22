"""Durable append-only SQLite ledger for prospective forecast evidence.

The ledger persists forecast claims and lifecycle events. Its hash chain detects
ordinary edits, but it is not an external timestamp authority and does not prove
that the caller truthfully classified a record as prospective.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sqlite3
from contextlib import closing
from typing import Any, Callable, Iterable


FORECAST_SCHEMA_VERSION = "1.0.0"
CLASSIFICATIONS = frozenset({"PROSPECTIVE", "BACKFILL_DIAGNOSTIC", "SYNTHETIC_TEST"})
EVENT_STATUSES = frozenset({"PENDING", "MATURED", "SCORED", "INVALIDATED"})
_TRANSITIONS = {
    None: frozenset({"PENDING", "INVALIDATED"}),
    "PENDING": frozenset({"PENDING", "MATURED", "INVALIDATED"}),
    "MATURED": frozenset({"SCORED", "INVALIDATED"}),
    "SCORED": frozenset(),
    "INVALIDATED": frozenset(),
}


class ForecastLedgerError(ValueError):
    """Raised when a forecast or event violates the frozen ledger contract."""


def _canonical(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _utc(value: Any, name: str) -> str:
    try:
        stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError) as exc:
        raise ForecastLedgerError(
            f"{name} must be an explicit timezone-aware timestamp"
        ) from exc
    if stamp.tzinfo is None or stamp.utcoffset() is None:
        raise ForecastLedgerError(
            f"{name} must be an explicit timezone-aware timestamp"
        )
    return stamp.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _required(record: dict[str, Any], *names: str) -> None:
    missing = [name for name in names if name not in record or record[name] is None]
    if missing:
        raise ForecastLedgerError(f"forecast missing required fields: {missing}")


def _validate_forecast(record: dict[str, Any]) -> dict[str, Any]:
    item = dict(record)
    _required(
        item,
        "protocol_version",
        "protocol_sha256",
        "created_at_utc",
        "source",
        "instrument",
        "frequency",
        "snapshot_id",
        "source_watermark",
        "origin",
        "observed_read_at_utc",
        "eligible_row_count",
        "input_sha256",
        "model_id",
        "model_code_sha256",
        "model_config_sha256",
        "model_state_sha256",
        "horizon",
        "target_definition",
        "forecast_variance",
        "classification",
    )
    if item.get("schema_version", FORECAST_SCHEMA_VERSION) != FORECAST_SCHEMA_VERSION:
        raise ForecastLedgerError("unsupported forecast schema_version")
    item["schema_version"] = FORECAST_SCHEMA_VERSION
    for name in (
        "protocol_sha256",
        "input_sha256",
        "model_code_sha256",
        "model_config_sha256",
        "model_state_sha256",
    ):
        value = item[name]
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)
        ):
            raise ForecastLedgerError(f"{name} must be a lowercase SHA-256 digest")
    item["created_at_utc"] = _utc(item["created_at_utc"], "created_at_utc")
    item["observed_read_at_utc"] = _utc(
        item["observed_read_at_utc"], "observed_read_at_utc"
    )
    if not isinstance(item["horizon"], int) or item["horizon"] not in (1, 5, 20):
        raise ForecastLedgerError(
            "horizon must be one of the frozen values 1, 5, or 20"
        )
    if (
        not isinstance(item["eligible_row_count"], int)
        or item["eligible_row_count"] < 1
    ):
        raise ForecastLedgerError("eligible_row_count must be a positive integer")
    variance = item["forecast_variance"]
    if (
        isinstance(variance, bool)
        or not isinstance(variance, (int, float))
        or not math.isfinite(variance)
        or variance <= 0
    ):
        raise ForecastLedgerError(
            "forecast_variance must be finite and strictly positive"
        )
    if item["classification"] not in CLASSIFICATIONS:
        raise ForecastLedgerError(
            f"classification must be one of {sorted(CLASSIFICATIONS)}"
        )
    item["forecast_variance"] = float(variance)
    # This value records an application timestamp captured immediately before
    # the SQLite commit; SQLite does not provide a trusted commit-time clock.
    item["clock_claim"] = item.get(
        "clock_claim", "APPLICATION_UTC_PRECOMMIT_UNATTESTED"
    )
    item["expected_next_observed_bar_count"] = item.get(
        "expected_next_observed_bar_count", item["horizon"]
    )
    if item["expected_next_observed_bar_count"] != item["horizon"]:
        raise ForecastLedgerError("expected_next_observed_bar_count must equal horizon")
    if item["classification"] == "PROSPECTIVE":
        if item["source"] != "postgresql":
            raise ForecastLedgerError(
                "prospective empirical forecasts must use source='postgresql'"
            )
        _required(item, "prospective_guard")
        guard = item["prospective_guard"]
        if not isinstance(guard, dict):
            raise ForecastLedgerError("prospective_guard must be an object")
        _required(
            guard,
            "snapshot_max_origin",
            "future_target_rows_visible",
            "guard_read_at_utc",
        )
        if guard["future_target_rows_visible"] is not False:
            raise ForecastLedgerError(
                "prospective forecast rejected: target observations were visible at commitment"
            )
        if str(guard["snapshot_max_origin"]) != str(item["origin"]):
            raise ForecastLedgerError(
                "prospective origin must equal the captured snapshot maximum"
            )
        guard["guard_read_at_utc"] = _utc(
            guard["guard_read_at_utc"], "prospective_guard.guard_read_at_utc"
        )
        if guard["guard_read_at_utc"] != item["observed_read_at_utc"]:
            raise ForecastLedgerError(
                "prospective guard and source snapshot read clocks must agree"
            )
        if datetime.fromisoformat(
            item["created_at_utc"].replace("Z", "+00:00")
        ) < datetime.fromisoformat(guard["guard_read_at_utc"].replace("Z", "+00:00")):
            raise ForecastLedgerError(
                "forecast creation time precedes its source snapshot read"
            )
        item["prospective_guard"] = guard
    identity = {
        "protocol_version": item["protocol_version"],
        "protocol_sha256": item["protocol_sha256"],
        "source": item["source"],
        "instrument": item["instrument"],
        "origin": item["origin"],
        "model_id": item["model_id"],
        "model_config_sha256": item["model_config_sha256"],
        "horizon": item["horizon"],
        "snapshot_id": item["snapshot_id"],
    }
    computed_key = _sha256(_canonical(identity))
    supplied = item.get("idempotency_key")
    if supplied is not None and supplied != computed_key:
        raise ForecastLedgerError(
            "supplied idempotency_key does not match forecast identity"
        )
    item["idempotency_key"] = computed_key
    return item


class SQLiteForecastLedger:
    """SQLite append-only forecast/event ledger with an auditable hash chain."""

    def __init__(
        self, path: str | Path, *, utcnow: Callable[[], datetime] | None = None
    ):
        self.path = Path(path)
        self._utcnow = utcnow or (lambda: datetime.now(timezone.utc))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA synchronous = FULL")
        return connection

    def _initialize(self) -> None:
        with closing(self._connect()) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS ledger_records (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    record_type TEXT NOT NULL CHECK(record_type IN ('FORECAST','EVENT')),
                    record_id TEXT NOT NULL UNIQUE,
                    payload_json TEXT NOT NULL,
                    previous_sha256 TEXT NOT NULL,
                    record_sha256 TEXT NOT NULL UNIQUE
                );
                CREATE TABLE IF NOT EXISTS forecasts (
                    forecast_id TEXT PRIMARY KEY,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    payload_json TEXT NOT NULL UNIQUE,
                    record_sequence INTEGER NOT NULL UNIQUE REFERENCES ledger_records(sequence)
                );
                CREATE TABLE IF NOT EXISTS evaluation_events (
                    event_id TEXT PRIMARY KEY,
                    forecast_id TEXT NOT NULL REFERENCES forecasts(forecast_id),
                    idempotency_key TEXT NOT NULL UNIQUE,
                    status TEXT NOT NULL CHECK(status IN ('PENDING','MATURED','SCORED','INVALIDATED')),
                    payload_json TEXT NOT NULL,
                    record_sequence INTEGER NOT NULL UNIQUE REFERENCES ledger_records(sequence)
                );
                CREATE INDEX IF NOT EXISTS events_by_forecast ON evaluation_events(forecast_id, record_sequence);
                CREATE TRIGGER IF NOT EXISTS no_update_ledger_records BEFORE UPDATE ON ledger_records
                  BEGIN SELECT RAISE(ABORT, 'append-only ledger'); END;
                CREATE TRIGGER IF NOT EXISTS no_delete_ledger_records BEFORE DELETE ON ledger_records
                  BEGIN SELECT RAISE(ABORT, 'append-only ledger'); END;
                CREATE TRIGGER IF NOT EXISTS no_update_forecasts BEFORE UPDATE ON forecasts
                  BEGIN SELECT RAISE(ABORT, 'immutable forecast'); END;
                CREATE TRIGGER IF NOT EXISTS no_delete_forecasts BEFORE DELETE ON forecasts
                  BEGIN SELECT RAISE(ABORT, 'immutable forecast'); END;
                CREATE TRIGGER IF NOT EXISTS no_update_events BEFORE UPDATE ON evaluation_events
                  BEGIN SELECT RAISE(ABORT, 'append-only events'); END;
                CREATE TRIGGER IF NOT EXISTS no_delete_events BEFORE DELETE ON evaluation_events
                  BEGIN SELECT RAISE(ABORT, 'append-only events'); END;
            """)

    @staticmethod
    def _append_chain_record(
        db: sqlite3.Connection, record_type: str, record_id: str, payload_json: str
    ) -> int:
        last = db.execute(
            "SELECT record_sha256 FROM ledger_records ORDER BY sequence DESC LIMIT 1"
        ).fetchone()
        previous = last[0] if last else "0" * 64
        digest = _sha256(
            _canonical(
                {
                    "record_type": record_type,
                    "record_id": record_id,
                    "payload_json": payload_json,
                    "previous_sha256": previous,
                }
            )
        )
        cursor = db.execute(
            "INSERT INTO ledger_records(record_type,record_id,payload_json,previous_sha256,record_sha256) VALUES(?,?,?,?,?)",
            (record_type, record_id, payload_json, previous, digest),
        )
        return int(cursor.lastrowid)

    def append_forecast_batch(
        self, records: Iterable[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Atomically append one or more forecasts; identical retries are idempotent."""
        prepared = []
        for record in records:
            item = dict(record)
            # Capture the host application's UTC claim internally. It is stored
            # atomically with the forecast, but is not an external timestamp.
            item["created_at_utc"] = _utc(self._utcnow().isoformat(), "created_at_utc")
            prepared.append(_validate_forecast(item))
        if not prepared:
            raise ForecastLedgerError("forecast batch cannot be empty")
        keys = [item["idempotency_key"] for item in prepared]
        if len(set(keys)) != len(keys):
            raise ForecastLedgerError("forecast batch contains duplicate identities")
        results: list[dict[str, Any]] = []
        db = self._connect()
        try:
            db.execute("BEGIN IMMEDIATE")
            for item in prepared:
                forecast_id = (
                    item.get("forecast_id") or _sha256(item["idempotency_key"])[:32]
                )
                item["forecast_id"] = forecast_id
                existing = db.execute(
                    "SELECT forecast_id,payload_json,record_sequence FROM forecasts WHERE idempotency_key=?",
                    (item["idempotency_key"],),
                ).fetchone()
                payload = _canonical(item)
                if existing:
                    old_payload = json.loads(existing["payload_json"])
                    retry_payload = dict(item)
                    old_payload.pop("created_at_utc", None)
                    retry_payload.pop("created_at_utc", None)
                    if _canonical(old_payload) != _canonical(retry_payload):
                        raise ForecastLedgerError(
                            "forecast identity already committed with different payload"
                        )
                    results.append(
                        {
                            "status": "IDEMPOTENT_REPLAY",
                            "forecast_id": existing["forecast_id"],
                            "record_sequence": existing["record_sequence"],
                            "idempotency_key": item["idempotency_key"],
                        }
                    )
                    continue
                seq = self._append_chain_record(db, "FORECAST", forecast_id, payload)
                db.execute(
                    "INSERT INTO forecasts(forecast_id,idempotency_key,payload_json,record_sequence) VALUES(?,?,?,?)",
                    (forecast_id, item["idempotency_key"], payload, seq),
                )
                results.append(
                    {
                        "status": "COMMITTED",
                        "forecast_id": forecast_id,
                        "record_sequence": seq,
                        "idempotency_key": item["idempotency_key"],
                    }
                )
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()
        return results

    def append_event(
        self,
        forecast_id: str,
        status: str,
        *,
        occurred_at_utc: str,
        reason_code: str | None = None,
        target_sha256: str | None = None,
        target_variance: float | None = None,
        qlike: float | None = None,
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append a lifecycle event; retries with the same content are idempotent."""
        if status not in EVENT_STATUSES:
            raise ForecastLedgerError(f"status must be one of {sorted(EVENT_STATUSES)}")
        occurred = _utc(occurred_at_utc, "occurred_at_utc")
        if target_variance is not None and (
            not math.isfinite(target_variance) or target_variance < 0
        ):
            raise ForecastLedgerError("target_variance must be finite and nonnegative")
        if qlike is not None and not math.isfinite(qlike):
            raise ForecastLedgerError("qlike must be finite")
        if status in {"MATURED", "SCORED"} and (
            target_sha256 is None or target_variance is None
        ):
            raise ForecastLedgerError(
                f"{status} event requires target_sha256 and target_variance"
            )
        if target_sha256 is not None and (
            len(target_sha256) != 64
            or any(c not in "0123456789abcdef" for c in target_sha256)
        ):
            raise ForecastLedgerError(
                "target_sha256 must be a lowercase SHA-256 digest"
            )
        if status == "SCORED" and qlike is None:
            raise ForecastLedgerError("SCORED event requires qlike")
        if status == "SCORED":
            with closing(self._connect()) as db:
                forecast_row = db.execute(
                    "SELECT payload_json FROM forecasts WHERE forecast_id=?",
                    (forecast_id,),
                ).fetchone()
            if forecast_row is not None:
                forecast_variance = json.loads(forecast_row[0])["forecast_variance"]
                expected_qlike = (
                    math.log(forecast_variance)
                    + float(target_variance) / forecast_variance
                )
                if not math.isclose(
                    float(qlike), expected_qlike, rel_tol=1e-12, abs_tol=1e-12
                ):
                    raise ForecastLedgerError(
                        "SCORED qlike does not match log(forecast_variance) + target_variance/forecast_variance"
                    )
        payload = {
            "forecast_id": forecast_id,
            "status": status,
            "occurred_at_utc": occurred,
            "clock_claim": "APPLICATION_UTC_PRECOMMIT_UNATTESTED",
            "reason_code": reason_code,
            "target_sha256": target_sha256,
            "target_variance": target_variance,
            "qlike": qlike,
            "details": details or {},
        }
        payload_json = _canonical(payload)
        event_key = _sha256(payload_json)
        event_id = event_key[:32]
        db = self._connect()
        try:
            db.execute("BEGIN IMMEDIATE")
            forecast = db.execute(
                "SELECT forecast_id FROM forecasts WHERE forecast_id=?", (forecast_id,)
            ).fetchone()
            if not forecast:
                raise ForecastLedgerError("event references an unknown forecast")
            existing = db.execute(
                "SELECT event_id,record_sequence FROM evaluation_events WHERE idempotency_key=?",
                (event_key,),
            ).fetchone()
            if existing:
                db.commit()
                return {
                    "status": "IDEMPOTENT_REPLAY",
                    "event_id": existing["event_id"],
                    "record_sequence": existing["record_sequence"],
                }
            prior = db.execute(
                "SELECT status FROM evaluation_events WHERE forecast_id=? ORDER BY record_sequence DESC LIMIT 1",
                (forecast_id,),
            ).fetchone()
            prior_status = prior["status"] if prior else None
            if status not in _TRANSITIONS[prior_status]:
                raise ForecastLedgerError(
                    f"invalid event transition {prior_status!r} -> {status!r}"
                )
            # Lifecycle time must be nondecreasing across an individual forecast.
            prior_time = db.execute(
                "SELECT payload_json FROM evaluation_events WHERE forecast_id=? ORDER BY record_sequence DESC LIMIT 1",
                (forecast_id,),
            ).fetchone()
            if prior_time:
                prior_payload = json.loads(prior_time[0])
                if occurred < prior_payload["occurred_at_utc"]:
                    raise ForecastLedgerError(
                        "event clock cannot precede the previous lifecycle event"
                    )
            seq = self._append_chain_record(db, "EVENT", event_id, payload_json)
            db.execute(
                "INSERT INTO evaluation_events(event_id,forecast_id,idempotency_key,status,payload_json,record_sequence) VALUES(?,?,?,?,?,?)",
                (event_id, forecast_id, event_key, status, payload_json, seq),
            )
            db.commit()
            return {"status": "APPENDED", "event_id": event_id, "record_sequence": seq}
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def status(self) -> dict[str, Any]:
        """Return safe counts by forecast classification and latest event state."""
        with closing(self._connect()) as db:
            forecasts = [
                json.loads(row[0])
                for row in db.execute("SELECT payload_json FROM forecasts")
            ]
            events = list(
                db.execute(
                    "SELECT forecast_id,status FROM evaluation_events ORDER BY record_sequence"
                )
            )
        latest = {row["forecast_id"]: row["status"] for row in events}
        return {
            "forecast_count": len(forecasts),
            "by_classification": {
                classification: sum(
                    item["classification"] == classification for item in forecasts
                )
                for classification in sorted(CLASSIFICATIONS)
            },
            "by_latest_status": {
                status: sum(
                    latest.get(item["forecast_id"], "PENDING") == status
                    for item in forecasts
                )
                for status in sorted(EVENT_STATUSES)
            },
        }

    def list_forecasts(
        self, *, classification: str | None = None, latest_status: str | None = None
    ) -> list[dict[str, Any]]:
        """Read forecast payloads and their latest lifecycle state, without source rows."""
        if classification is not None and classification not in CLASSIFICATIONS:
            raise ForecastLedgerError(
                f"classification must be one of {sorted(CLASSIFICATIONS)}"
            )
        if latest_status is not None and latest_status not in EVENT_STATUSES:
            raise ForecastLedgerError(
                f"latest_status must be one of {sorted(EVENT_STATUSES)}"
            )
        with closing(self._connect()) as db:
            rows = list(
                db.execute(
                    "SELECT forecast_id,payload_json,record_sequence FROM forecasts ORDER BY record_sequence"
                )
            )
            events = list(
                db.execute(
                    "SELECT forecast_id,status,payload_json,record_sequence FROM evaluation_events ORDER BY record_sequence"
                )
            )
        latest: dict[str, sqlite3.Row] = {}
        for event in events:
            latest[event["forecast_id"]] = event
        output = []
        for row in rows:
            payload = json.loads(row["payload_json"])
            event = latest.get(row["forecast_id"])
            current_status = event["status"] if event else "PENDING"
            if (
                classification is not None
                and payload["classification"] != classification
            ):
                continue
            if latest_status is not None and current_status != latest_status:
                continue
            output.append(
                {
                    "forecast": payload,
                    "forecast_record_sequence": row["record_sequence"],
                    "latest_status": current_status,
                    "latest_event": json.loads(event["payload_json"])
                    if event
                    else None,
                    "latest_event_sequence": event["record_sequence"]
                    if event
                    else None,
                }
            )
        return output

    def verify(self) -> dict[str, Any]:
        """Verify payload digests, sequence links, and forecast/event projections."""
        with closing(self._connect()) as db:
            records = list(db.execute("SELECT * FROM ledger_records ORDER BY sequence"))
            forecasts = list(db.execute("SELECT * FROM forecasts"))
            events = list(db.execute("SELECT * FROM evaluation_events"))
        previous = "0" * 64
        for expected_sequence, row in enumerate(records, 1):
            if (
                row["sequence"] != expected_sequence
                or row["previous_sha256"] != previous
            ):
                raise ForecastLedgerError(
                    f"hash-chain ordering/predecessor mismatch at sequence {row['sequence']}"
                )
            digest = _sha256(
                _canonical(
                    {
                        "record_type": row["record_type"],
                        "record_id": row["record_id"],
                        "payload_json": row["payload_json"],
                        "previous_sha256": previous,
                    }
                )
            )
            if digest != row["record_sha256"]:
                raise ForecastLedgerError(
                    f"hash-chain digest mismatch at sequence {row['sequence']}"
                )
            payload = json.loads(row["payload_json"])
            if _canonical(payload) != row["payload_json"]:
                raise ForecastLedgerError(
                    f"noncanonical payload at sequence {row['sequence']}"
                )
            previous = digest
        forecast_by_id = {row["forecast_id"]: row for row in forecasts}
        event_by_id = {row["event_id"]: row for row in events}
        for row in records:
            projection = (
                forecast_by_id.get(row["record_id"])
                if row["record_type"] == "FORECAST"
                else event_by_id.get(row["record_id"])
            )
            if (
                projection is None
                or projection["record_sequence"] != row["sequence"]
                or projection["payload_json"] != row["payload_json"]
            ):
                raise ForecastLedgerError(
                    f"record projection mismatch at sequence {row['sequence']}"
                )
        if len(forecasts) + len(events) != len(records):
            raise ForecastLedgerError(
                "ledger record count does not match forecast/event projections"
            )
        return {
            "status": "OK",
            "record_count": len(records),
            "forecast_count": len(forecasts),
            "event_count": len(events),
            "head_sha256": previous,
        }
