"""Versioned append-only SQLite ledger for multi-asset forecast evidence.

This is an independent Phase 24 namespace. It never opens or migrates the
Phase 21 database. Ledger integrity detects edits; timestamps and identity
claims remain caller-supplied evidence, not an external authority.
"""

from __future__ import annotations

from contextlib import closing
from datetime import date, datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sqlite3
from typing import Any, Callable, Iterable


SCHEMA_VERSION = "2.0.0"
IDENTITY_SCHEMA_VERSION = "quant.daily-bar-identity.v1"
HASH_ZERO = "0" * 64
FORECAST_CLASSES = frozenset(
    {
        "ON_TIME_PROSPECTIVE",
        "DELAYED_ORIGIN",
        "PROSPECTIVE_UNVERIFIED_CLOCK",
        "SYNTHETIC_TEST",
    }
)
STATUSES = frozenset({"PENDING", "MATURED", "SCORED", "INVALIDATED"})
TERMINAL = frozenset({"SCORED", "INVALIDATED"})
_IDENTITY_REQUIRED = (
    "schema_version",
    "source_namespace",
    "provider_label",
    "provider_symbol",
    "canonical_symbol",
    "instrument_type",
    "venue_or_session_assumption",
    "bar_interval",
    "price_basis",
    "calendar_id_or_assumption",
    "timestamp_semantics",
    "timezone",
    "contract_version",
    "source_identity_status",
    "timing_status",
)


class MultiAssetLedgerError(ValueError):
    """Forecast record, lifecycle, or chain violates Phase 24's contract."""


def _canonical(value: Any) -> str:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise MultiAssetLedgerError(f"value is not canonical JSON: {exc}") from exc


def _digest(value: str | bytes) -> str:
    return hashlib.sha256(
        value if isinstance(value, bytes) else value.encode("utf-8")
    ).hexdigest()


def _is_sha(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def _utc(value: Any, field: str) -> str:
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError) as exc:
        raise MultiAssetLedgerError(
            f"{field} must be an explicit timezone-aware timestamp"
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise MultiAssetLedgerError(
            f"{field} must be an explicit timezone-aware timestamp"
        )
    return parsed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _origin_date(value: Any) -> date:
    try:
        return date.fromisoformat(str(value)[:10])
    except (TypeError, ValueError) as exc:
        raise MultiAssetLedgerError("origin_key must begin with an ISO date") from exc


def _validate_identity(raw: Any) -> tuple[dict[str, Any], str]:
    if not isinstance(raw, dict):
        raise MultiAssetLedgerError("identity must be a canonical object")
    missing = [key for key in _IDENTITY_REQUIRED if key not in raw]
    if missing:
        raise MultiAssetLedgerError(f"identity missing contract fields: {missing}")
    for key in _IDENTITY_REQUIRED:
        value = raw[key]
        if not isinstance(value, str):
            raise MultiAssetLedgerError(f"identity field {key} must be a string")
        if value is None or (isinstance(value, str) and not value.strip()):
            raise MultiAssetLedgerError(
                f"identity field {key} must be explicit, use UNVERIFIED/ASSUMED when unknown"
            )
    if raw["schema_version"] != IDENTITY_SCHEMA_VERSION:
        raise MultiAssetLedgerError(
            f"identity schema_version must be {IDENTITY_SCHEMA_VERSION}"
        )
    # Reject NaN/Infinity and non-JSON values before hashing.
    canonical = _canonical(raw)
    return json.loads(canonical), _digest(canonical)


def _validate_forecast(record: dict[str, Any]) -> dict[str, Any]:
    item = dict(record)
    required = (
        "identity",
        "protocol_version",
        "protocol_sha256",
        "model_id",
        "model_version",
        "model_code_sha256",
        "model_config_sha256",
        "model_state_sha256",
        "source_snapshot_sha256",
        "input_sha256",
        "origin_key",
        "horizon",
        "target_definition",
        "target_units",
        "forecast_variance",
        "source_read_at_utc",
        "forecast_clock_utc",
        "classification",
    )
    missing = [key for key in required if key not in item or item[key] is None]
    if missing:
        raise MultiAssetLedgerError(f"forecast missing required fields: {missing}")
    item["identity"], identity_hash = _validate_identity(item["identity"])
    for key in (
        "protocol_sha256",
        "model_code_sha256",
        "model_config_sha256",
        "model_state_sha256",
        "source_snapshot_sha256",
        "input_sha256",
    ):
        if not _is_sha(item[key]):
            raise MultiAssetLedgerError(f"{key} must be a lowercase SHA-256 digest")
    for key in (
        "protocol_version",
        "model_id",
        "model_version",
        "target_definition",
        "target_units",
    ):
        if not isinstance(item[key], str) or not item[key].strip():
            raise MultiAssetLedgerError(f"{key} must be a nonempty string")
    if isinstance(item["horizon"], bool) or item["horizon"] not in (1, 5, 20):
        raise MultiAssetLedgerError(
            "horizon must be one of 1, 5, or 20 native observed bars"
        )
    variance = item["forecast_variance"]
    if (
        isinstance(variance, bool)
        or not isinstance(variance, (int, float))
        or not math.isfinite(variance)
        or variance <= 0
    ):
        raise MultiAssetLedgerError(
            "forecast_variance must be finite and strictly positive"
        )
    item["forecast_variance"] = float(variance)
    item["source_read_at_utc"] = _utc(item["source_read_at_utc"], "source_read_at_utc")
    item["forecast_clock_utc"] = _utc(item["forecast_clock_utc"], "forecast_clock_utc")
    read_at = datetime.fromisoformat(item["source_read_at_utc"].replace("Z", "+00:00"))
    forecast_at = datetime.fromisoformat(
        item["forecast_clock_utc"].replace("Z", "+00:00")
    )
    if forecast_at < read_at:
        raise MultiAssetLedgerError("forecast clock precedes source snapshot read")
    origin_day = _origin_date(item["origin_key"])
    classification = item["classification"]
    if classification not in FORECAST_CLASSES:
        raise MultiAssetLedgerError(
            f"classification must be one of {sorted(FORECAST_CLASSES)}"
        )
    if classification == "DELAYED_ORIGIN" and origin_day >= forecast_at.date():
        raise MultiAssetLedgerError(
            "DELAYED_ORIGIN requires an origin date strictly before commitment date"
        )
    if (
        classification in {"ON_TIME_PROSPECTIVE", "PROSPECTIVE_UNVERIFIED_CLOCK"}
        and origin_day > forecast_at.date()
    ):
        raise MultiAssetLedgerError(
            "prospective classification cannot have an origin after commitment date"
        )
    if (
        classification in {"ON_TIME_PROSPECTIVE", "PROSPECTIVE_UNVERIFIED_CLOCK"}
        and origin_day < forecast_at.date()
    ):
        raise MultiAssetLedgerError(
            "origin predates commitment date; classification must remain DELAYED_ORIGIN"
        )
    if classification == "ON_TIME_PROSPECTIVE":
        raise MultiAssetLedgerError(
            "ON_TIME_PROSPECTIVE is disabled until a trusted external clock-evidence verifier is configured"
        )
    item["identity_sha256"] = identity_hash
    # Uniqueness follows the frozen contract: a revised source snapshot at the
    # same identity/model/origin/horizon/protocol conflicts with the original
    # immutable record; it must never create a second forecast for that origin.
    # Snapshot digests stay in the payload and stable-payload comparison.
    key_material = {
        "identity_sha256": identity_hash,
        "protocol_version": item["protocol_version"],
        "protocol_sha256": item["protocol_sha256"],
        "model_id": item["model_id"],
        "model_version": item["model_version"],
        "model_code_sha256": item["model_code_sha256"],
        "model_config_sha256": item["model_config_sha256"],
        "origin_key": item["origin_key"],
        "horizon": item["horizon"],
    }
    key = _digest(_canonical(key_material))
    if item.get("idempotency_key") not in (None, key):
        raise MultiAssetLedgerError(
            "supplied idempotency_key differs from complete forecast identity"
        )
    item["idempotency_key"] = key
    item["created_at_utc"] = item["forecast_clock_utc"]
    item["schema_version"] = SCHEMA_VERSION
    return item


def _stable_retry_payload(item: dict[str, Any]) -> str:
    stable = dict(item)
    for key in (
        "forecast_clock_utc",
        "created_at_utc",
        "source_read_at_utc",
        "forecast_id",
        "idempotency_key",
    ):
        stable.pop(key, None)
    return _canonical(stable)


class MultiAssetForecastLedger:
    """Append-only v2 forecast/event ledger isolated from legacy databases."""

    def __init__(
        self,
        path: str | Path,
        *,
        legacy_linkage: dict[str, Any] | None = None,
        utcnow: Callable[[], datetime] | None = None,
        read_only: bool = False,
    ):
        self.path = Path(path)
        self._utcnow = utcnow or (lambda: datetime.now(timezone.utc))
        self.read_only = bool(read_only)
        # Linkage is metadata only. Constructor never opens a legacy path.
        self.legacy_linkage = self._validate_legacy_linkage(legacy_linkage or {})
        if not self.read_only:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._initialize()

    @classmethod
    def open_read_only(cls, path: str | Path) -> "MultiAssetForecastLedger":
        """Inspect an existing ledger without initializing or changing any files."""
        return cls(path, read_only=True)

    @staticmethod
    def _validate_legacy_linkage(value: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(value, dict):
            raise MultiAssetLedgerError("legacy_linkage must be an object")
        allowed = {"phase21_file_sha256", "phase21_chain_head_sha256", "note"}
        if set(value) - allowed:
            raise MultiAssetLedgerError("legacy_linkage contains unsupported fields")
        for key in ("phase21_file_sha256", "phase21_chain_head_sha256"):
            if key in value and not _is_sha(value[key]):
                raise MultiAssetLedgerError(f"legacy_linkage.{key} must be SHA-256")
        return dict(value)

    def _connect(self, *, read_only: bool = False) -> sqlite3.Connection:
        if read_only:
            if not self.path.is_file():
                raise MultiAssetLedgerError(f"ledger does not exist: {self.path}")
            wal = Path(str(self.path) + "-wal")
            # A read-only SQLite connection to a WAL database may create a
            # shared-memory sidecar when the last writer has already closed.
            # After an ordinary committed write, SQLite checkpoints on close;
            # in that stable case immutable=1 safely avoids sidecar changes.
            # An outstanding WAL is refused rather than read incompletely or
            # creating a lock/shared-memory file as a side effect.
            if wal.exists() and wal.stat().st_size:
                raise MultiAssetLedgerError(
                    "read-only inspection blocked by nonempty WAL; close writers/checkpoint first"
                )
            db = sqlite3.connect(
                self.path.resolve().as_uri() + "?mode=ro&immutable=1",
                uri=True,
                timeout=30,
                isolation_level=None,
            )
            db.execute("PRAGMA query_only=ON")
        else:
            db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=FULL")
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def _require_writable(self) -> None:
        if self.read_only:
            raise MultiAssetLedgerError("ledger was opened read-only")

    def _initialize(self) -> None:
        db = self._connect()
        try:
            db.executescript("""
                BEGIN IMMEDIATE;
                CREATE TABLE IF NOT EXISTS ledger_metadata (
                    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
                    schema_version TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    legacy_linkage_json TEXT NOT NULL
                );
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
                    payload_json TEXT NOT NULL,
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
                CREATE INDEX IF NOT EXISTS events_by_forecast ON evaluation_events(forecast_id,record_sequence);
                CREATE TRIGGER IF NOT EXISTS no_update_ledger_records BEFORE UPDATE ON ledger_records
                  BEGIN SELECT RAISE(ABORT,'append-only ledger'); END;
                CREATE TRIGGER IF NOT EXISTS no_delete_ledger_records BEFORE DELETE ON ledger_records
                  BEGIN SELECT RAISE(ABORT,'append-only ledger'); END;
                CREATE TRIGGER IF NOT EXISTS no_update_forecasts BEFORE UPDATE ON forecasts
                  BEGIN SELECT RAISE(ABORT,'immutable forecast'); END;
                CREATE TRIGGER IF NOT EXISTS no_delete_forecasts BEFORE DELETE ON forecasts
                  BEGIN SELECT RAISE(ABORT,'immutable forecast'); END;
                CREATE TRIGGER IF NOT EXISTS no_update_events BEFORE UPDATE ON evaluation_events
                  BEGIN SELECT RAISE(ABORT,'append-only events'); END;
                CREATE TRIGGER IF NOT EXISTS no_delete_events BEFORE DELETE ON evaluation_events
                  BEGIN SELECT RAISE(ABORT,'append-only events'); END;
            """)
            existing = db.execute(
                "SELECT schema_version,legacy_linkage_json FROM ledger_metadata WHERE singleton=1"
            ).fetchone()
            linkage_json = _canonical(self.legacy_linkage)
            if existing is None:
                now = _utc(self._utcnow().isoformat(), "ledger created_at")
                db.execute(
                    "INSERT INTO ledger_metadata VALUES(1,?,?,?)",
                    (SCHEMA_VERSION, now, linkage_json),
                )
            elif existing["schema_version"] != SCHEMA_VERSION:
                raise MultiAssetLedgerError(
                    f"unsupported ledger schema version {existing['schema_version']}"
                )
            elif (
                existing["legacy_linkage_json"] != linkage_json and self.legacy_linkage
            ):
                raise MultiAssetLedgerError(
                    "legacy linkage differs from immutable ledger metadata"
                )
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def _append_chain(
        db: sqlite3.Connection, record_type: str, record_id: str, payload_json: str
    ) -> int:
        prev = db.execute(
            "SELECT record_sha256 FROM ledger_records ORDER BY sequence DESC LIMIT 1"
        ).fetchone()
        previous = prev[0] if prev else HASH_ZERO
        digest = _digest(
            _canonical(
                {
                    "record_type": record_type,
                    "record_id": record_id,
                    "payload_json": payload_json,
                    "previous_sha256": previous,
                }
            )
        )
        cur = db.execute(
            "INSERT INTO ledger_records(record_type,record_id,payload_json,previous_sha256,record_sha256) VALUES(?,?,?,?,?)",
            (record_type, record_id, payload_json, previous, digest),
        )
        return int(cur.lastrowid)

    @staticmethod
    def _event_payload(
        forecast_id: str,
        status: str,
        occurred: str,
        reason_code: str | None,
        target_sha256: str | None,
        target_variance: float | None,
        qlike: float | None,
        details: dict[str, Any] | None,
    ) -> dict[str, Any]:
        if status not in STATUSES:
            raise MultiAssetLedgerError(f"status must be one of {sorted(STATUSES)}")
        if status == "PENDING" and any(
            v is not None for v in (target_sha256, target_variance, qlike)
        ):
            raise MultiAssetLedgerError(
                "PENDING event cannot contain a target or score"
            )
        if status in {"MATURED", "SCORED"}:
            if not _is_sha(target_sha256):
                raise MultiAssetLedgerError(f"{status} requires target_sha256")
            if (
                isinstance(target_variance, bool)
                or not isinstance(target_variance, (int, float))
                or not math.isfinite(target_variance)
                or target_variance < 0
            ):
                raise MultiAssetLedgerError(
                    f"{status} requires a finite nonnegative target_variance"
                )
        if status == "SCORED":
            if (
                isinstance(qlike, bool)
                or not isinstance(qlike, (int, float))
                or not math.isfinite(qlike)
            ):
                raise MultiAssetLedgerError("SCORED requires a finite qlike")
        elif qlike is not None:
            raise MultiAssetLedgerError("QLIKE is only persisted on a SCORED event")
        if details is not None and not isinstance(details, dict):
            raise MultiAssetLedgerError("details must be a JSON object")
        body = {
            "forecast_id": forecast_id,
            "status": status,
            "occurred_at_utc": _utc(occurred, "occurred_at_utc"),
            "clock_claim": "APPLICATION_UTC_PRECOMMIT_UNATTESTED",
            "reason_code": reason_code,
            "target_sha256": target_sha256,
            "target_variance": target_variance,
            "qlike": qlike,
            "details": details or {},
        }
        _canonical(body)
        return body

    def append_forecast_batch(
        self, records: Iterable[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Atomically commit forecasts and their initial PENDING events."""
        self._require_writable()
        prepared = [_validate_forecast(dict(record)) for record in records]
        if not prepared:
            raise MultiAssetLedgerError("forecast batch cannot be empty")
        keys = [item["idempotency_key"] for item in prepared]
        if len(set(keys)) != len(keys):
            raise MultiAssetLedgerError("batch has duplicate forecast identities")
        db = self._connect()
        result = []
        try:
            db.execute("BEGIN IMMEDIATE")
            existing = []
            for item in prepared:
                row = db.execute(
                    "SELECT forecast_id,payload_json,record_sequence FROM forecasts WHERE idempotency_key=?",
                    (item["idempotency_key"],),
                ).fetchone()
                existing.append(row)
            if any(existing) and not all(existing):
                raise MultiAssetLedgerError(
                    "partial horizon batch exists; refusing partial replay"
                )
            if all(existing):
                for old, item in zip(existing, prepared):
                    if _stable_retry_payload(
                        json.loads(old["payload_json"])
                    ) != _stable_retry_payload(item):
                        raise MultiAssetLedgerError(
                            "forecast identity already committed with conflicting immutable payload"
                        )
                    result.append(
                        {
                            "status": "IDEMPOTENT_REPLAY",
                            "forecast_id": old["forecast_id"],
                            "record_sequence": old["record_sequence"],
                            "idempotency_key": item["idempotency_key"],
                        }
                    )
                db.commit()
                return result
            for item in prepared:
                forecast_id = (
                    item.get("forecast_id") or _digest(item["idempotency_key"])[:32]
                )
                item["forecast_id"] = forecast_id
                payload_json = _canonical(item)
                seq = self._append_chain(db, "FORECAST", forecast_id, payload_json)
                db.execute(
                    "INSERT INTO forecasts VALUES(?,?,?,?)",
                    (forecast_id, item["idempotency_key"], payload_json, seq),
                )
                pending = self._event_payload(
                    forecast_id,
                    "PENDING",
                    item["forecast_clock_utc"],
                    "AWAITING_H_OBSERVED_BARS_AFTER_COMMIT",
                    None,
                    None,
                    None,
                    {
                        "classification": item["classification"],
                        "origin_key": item["origin_key"],
                    },
                )
                event_json = _canonical(pending)
                event_id = _digest(event_json)[:32]
                event_seq = self._append_chain(db, "EVENT", event_id, event_json)
                db.execute(
                    "INSERT INTO evaluation_events VALUES(?,?,?,?,?,?)",
                    (
                        event_id,
                        forecast_id,
                        _digest(event_json),
                        "PENDING",
                        event_json,
                        event_seq,
                    ),
                )
                result.append(
                    {
                        "status": "COMMITTED",
                        "forecast_id": forecast_id,
                        "record_sequence": seq,
                        "pending_event_sequence": event_seq,
                        "idempotency_key": item["idempotency_key"],
                    }
                )
            db.commit()
            return result
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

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
        """Append one immutable transition; identical retries are idempotent."""
        self._require_writable()
        occurred = _utc(occurred_at_utc, "occurred_at_utc")
        body = self._event_payload(
            forecast_id,
            status,
            occurred,
            reason_code,
            target_sha256,
            target_variance,
            qlike,
            details,
        )
        payload_json = _canonical(body)
        key = _digest(payload_json)
        event_id = key[:32]
        db = self._connect()
        try:
            db.execute("BEGIN IMMEDIATE")
            forecast = db.execute(
                "SELECT payload_json FROM forecasts WHERE forecast_id=?", (forecast_id,)
            ).fetchone()
            if not forecast:
                raise MultiAssetLedgerError("event references unknown forecast")
            forecast_payload = json.loads(forecast["payload_json"])
            if status in {"MATURED", "SCORED"}:
                evidence = body["details"]
                required = (
                    "target_origin_key",
                    "target_horizon",
                    "target_row_count",
                    "target_first_observation_key",
                    "target_last_observation_key",
                    "target_available_at_utc",
                    "target_snapshot_sha256",
                )
                missing = [key for key in required if evidence.get(key) is None]
                if missing:
                    raise MultiAssetLedgerError(
                        f"maturity evidence missing fields: {missing}"
                    )
                if str(evidence["target_origin_key"]) != str(
                    forecast_payload["origin_key"]
                ):
                    raise MultiAssetLedgerError(
                        "target maturity origin differs from committed forecast origin"
                    )
                if evidence["target_horizon"] != forecast_payload["horizon"]:
                    raise MultiAssetLedgerError(
                        "target maturity horizon differs from committed forecast horizon"
                    )
                if evidence["target_row_count"] != forecast_payload["horizon"]:
                    raise MultiAssetLedgerError(
                        "maturity must contain exactly h later native observations"
                    )
                first_day = _origin_date(evidence["target_first_observation_key"])
                last_day = _origin_date(evidence["target_last_observation_key"])
                origin_day = _origin_date(forecast_payload["origin_key"])
                if first_day <= origin_day or last_day < first_day:
                    raise MultiAssetLedgerError(
                        "maturity observations must be strictly later than the forecast origin"
                    )
                available = _utc(
                    evidence["target_available_at_utc"], "target_available_at_utc"
                )
                committed = forecast_payload["forecast_clock_utc"]
                if available <= committed:
                    raise MultiAssetLedgerError(
                        "target observations were available at or before forecast commitment"
                    )
                if datetime.fromisoformat(
                    occurred.replace("Z", "+00:00")
                ) < datetime.fromisoformat(available.replace("Z", "+00:00")):
                    raise MultiAssetLedgerError(
                        "maturity event precedes target availability evidence"
                    )
                if not _is_sha(evidence["target_snapshot_sha256"]):
                    raise MultiAssetLedgerError(
                        "target_snapshot_sha256 must be a lowercase SHA-256 digest"
                    )
                if (
                    evidence["target_snapshot_sha256"]
                    == forecast_payload["source_snapshot_sha256"]
                ):
                    raise MultiAssetLedgerError(
                        "maturity target snapshot must be distinct from forecast input snapshot"
                    )
            prior = db.execute(
                "SELECT status,payload_json FROM evaluation_events WHERE forecast_id=? ORDER BY record_sequence DESC LIMIT 1",
                (forecast_id,),
            ).fetchone()
            old = db.execute(
                "SELECT event_id,record_sequence,payload_json FROM evaluation_events WHERE idempotency_key=?",
                (key,),
            ).fetchone()
            if old:
                if old["payload_json"] != payload_json:
                    raise MultiAssetLedgerError(
                        "event idempotency collision with conflicting payload"
                    )
                db.commit()
                return {
                    "status": "IDEMPOTENT_REPLAY",
                    "event_id": old["event_id"],
                    "record_sequence": old["record_sequence"],
                }
            current = prior["status"] if prior else None
            allowed = {
                "PENDING": {"MATURED", "INVALIDATED"},
                "MATURED": {"SCORED", "INVALIDATED"},
                "SCORED": set(),
                "INVALIDATED": set(),
            }
            if current is None:
                raise MultiAssetLedgerError(
                    "forecast lacks its atomic initial PENDING event"
                )
            if status not in allowed[current]:
                raise MultiAssetLedgerError(
                    f"invalid lifecycle transition {current} -> {status}"
                )
            if occurred < json.loads(prior["payload_json"])["occurred_at_utc"]:
                raise MultiAssetLedgerError(
                    "event clock precedes prior lifecycle event"
                )
            if status in {"MATURED", "SCORED"}:
                expected = (
                    math.log(forecast_payload["forecast_variance"])
                    + float(target_variance) / forecast_payload["forecast_variance"]
                )
                if status == "SCORED" and not math.isclose(
                    float(qlike), expected, rel_tol=1e-12, abs_tol=1e-12
                ):
                    raise MultiAssetLedgerError(
                        "QLIKE does not match frozen forecast and target variance"
                    )
                if current == "MATURED":
                    oldm = json.loads(prior["payload_json"])
                    if (
                        oldm["target_sha256"] != target_sha256
                        or oldm["target_variance"] != target_variance
                        or oldm["details"] != body["details"]
                    ):
                        raise MultiAssetLedgerError(
                            "score target differs from immutable matured target"
                        )
            seq = self._append_chain(db, "EVENT", event_id, payload_json)
            db.execute(
                "INSERT INTO evaluation_events VALUES(?,?,?,?,?,?)",
                (event_id, forecast_id, key, status, payload_json, seq),
            )
            db.commit()
            return {"status": "APPENDED", "event_id": event_id, "record_sequence": seq}
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def list_forecasts(
        self, *, classification: str | None = None, latest_status: str | None = None
    ) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        with closing(self._connect(read_only=True)) as db:
            forecasts = db.execute(
                "SELECT forecast_id,payload_json,record_sequence FROM forecasts ORDER BY record_sequence"
            ).fetchall()
            events = db.execute(
                "SELECT forecast_id,status,payload_json,record_sequence FROM evaluation_events ORDER BY record_sequence"
            ).fetchall()
        event_map: dict[str, list[dict[str, Any]]] = {}
        for row in events:
            event_map.setdefault(row["forecast_id"], []).append(
                json.loads(row["payload_json"])
            )
        output = []
        for row in forecasts:
            item = json.loads(row["payload_json"])
            history = event_map.get(row["forecast_id"], [])
            latest = history[-1] if history else None
            if classification and item["classification"] != classification:
                continue
            if latest_status and (latest or {}).get("status") != latest_status:
                continue
            output.append(
                {
                    "forecast_id": row["forecast_id"],
                    "record_sequence": row["record_sequence"],
                    "forecast": item,
                    "latest_status": latest["status"] if latest else None,
                    "latest_event": latest,
                    "event_history": history,
                }
            )
        return output

    def status(self) -> dict[str, Any]:
        entries = self.list_forecasts()
        by_asset: dict[str, dict[str, dict[str, int]]] = {}
        for row in entries:
            f = row["forecast"]
            symbol = f["identity"]["canonical_symbol"]
            horizon = str(f["horizon"])
            state = row["latest_status"]
            bucket = by_asset.setdefault(symbol, {}).setdefault(horizon, {})
            bucket[state] = bucket.get(state, 0) + 1
        return {
            "schema_version": SCHEMA_VERSION,
            "forecast_count": len(entries),
            "by_asset_horizon_status": by_asset,
            "chain": self.verify(),
            "legacy_linkage": self.metadata()["legacy_linkage"],
        }

    def metadata(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {
                "schema_version": None,
                "created_at_utc": None,
                "legacy_linkage": {},
            }
        with closing(self._connect(read_only=True)) as db:
            row = db.execute(
                "SELECT schema_version,created_at_utc,legacy_linkage_json FROM ledger_metadata WHERE singleton=1"
            ).fetchone()
        if row is None:
            raise MultiAssetLedgerError("ledger metadata row missing")
        return {
            "schema_version": row["schema_version"],
            "created_at_utc": row["created_at_utc"],
            "legacy_linkage": json.loads(row["legacy_linkage_json"]),
        }

    def integrity_check(self) -> str:
        if not self.path.is_file():
            return "NOT_CREATED"
        with closing(self._connect(read_only=True)) as db:
            return str(db.execute("PRAGMA integrity_check").fetchone()[0])

    def verify(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {
                "schema_version": None,
                "record_count": 0,
                "forecast_count": 0,
                "event_count": 0,
                "chain_head_sha256": HASH_ZERO,
                "hash_chain_valid": True,
                "record_references_valid": True,
                "semantic_integrity_valid": True,
                "sqlite_integrity_check": "NOT_CREATED",
                "latest_status_counts": {s: 0 for s in STATUSES},
                "legacy_database_accessed": False,
                "ledger_exists": False,
                "valid": True,
                "status": "EMPTY_NOT_INITIALIZED",
            }
        with closing(self._connect(read_only=True)) as db:
            rows = db.execute(
                "SELECT sequence,record_type,record_id,payload_json,previous_sha256,record_sha256 FROM ledger_records ORDER BY sequence"
            ).fetchall()
            forecasts = db.execute(
                "SELECT forecast_id,payload_json,record_sequence FROM forecasts ORDER BY record_sequence"
            ).fetchall()
            events = db.execute(
                "SELECT event_id,forecast_id,idempotency_key,status,payload_json,record_sequence FROM evaluation_events ORDER BY record_sequence"
            ).fetchall()
            meta = db.execute(
                "SELECT schema_version FROM ledger_metadata WHERE singleton=1"
            ).fetchone()
        previous = HASH_ZERO
        chain = True
        for row in rows:
            if row["previous_sha256"] != previous:
                chain = False
            expected = _digest(
                _canonical(
                    {
                        "record_type": row["record_type"],
                        "record_id": row["record_id"],
                        "payload_json": row["payload_json"],
                        "previous_sha256": row["previous_sha256"],
                    }
                )
            )
            if expected != row["record_sha256"]:
                chain = False
            previous = row["record_sha256"]
        indexed = {
            row["record_sequence"]: (
                "FORECAST",
                row["forecast_id"],
                row["payload_json"],
            )
            for row in forecasts
        }
        for row in events:
            indexed[row["record_sequence"]] = (
                "EVENT",
                row["event_id"],
                row["payload_json"],
            )
        references = len(indexed) == len(rows) and all(
            row["sequence"] in indexed
            and indexed[row["sequence"]]
            == (row["record_type"], row["record_id"], row["payload_json"])
            for row in rows
        )
        forecast_payloads = {}
        semantics = True
        for row in forecasts:
            try:
                item = json.loads(row["payload_json"])
                ident, ident_hash = _validate_identity(item["identity"])
                key_material = {
                    "identity_sha256": ident_hash,
                    "protocol_version": item["protocol_version"],
                    "protocol_sha256": item["protocol_sha256"],
                    "model_id": item["model_id"],
                    "model_version": item["model_version"],
                    "model_code_sha256": item["model_code_sha256"],
                    "model_config_sha256": item["model_config_sha256"],
                    "origin_key": item["origin_key"],
                    "horizon": item["horizon"],
                }
                expected_key = _digest(_canonical(key_material))
                if (
                    item.get("identity_sha256") != ident_hash
                    or item.get("idempotency_key") != expected_key
                    or item.get("schema_version") != SCHEMA_VERSION
                    or item.get("forecast_id") != row["forecast_id"]
                ):
                    semantics = False
                forecast_payloads[row["forecast_id"]] = item
            except Exception:
                semantics = False
        event_history: dict[str, list[dict[str, Any]]] = {}
        for event in events:
            try:
                payload = json.loads(event["payload_json"])
                expected_id = _digest(_canonical(payload))[:32]
                if (
                    payload.get("forecast_id") != event["forecast_id"]
                    or payload.get("status") != event["status"]
                    or event["event_id"] != expected_id
                    or event["idempotency_key"] != _digest(_canonical(payload))
                    or event["forecast_id"] not in forecast_payloads
                ):
                    semantics = False
                event_history.setdefault(event["forecast_id"], []).append(payload)
            except Exception:
                semantics = False
        legal = {
            None: {"PENDING"},
            "PENDING": {"MATURED", "INVALIDATED"},
            "MATURED": {"SCORED", "INVALIDATED"},
            "SCORED": set(),
            "INVALIDATED": set(),
        }
        for forecast_id, item in forecast_payloads.items():
            history = event_history.get(forecast_id, [])
            prior_status = None
            prior_time = None
            matured = None
            if not history or history[0].get("status") != "PENDING":
                semantics = False
            for payload in history:
                status = payload.get("status")
                time = payload.get("occurred_at_utc")
                if status not in legal.get(prior_status, set()):
                    semantics = False
                if prior_time is not None and (
                    not isinstance(time, str) or time < prior_time
                ):
                    semantics = False
                if status == "MATURED":
                    matured = payload
                if status == "SCORED":
                    if matured is None or (
                        matured.get("target_sha256") != payload.get("target_sha256")
                        or matured.get("target_variance")
                        != payload.get("target_variance")
                        or matured.get("details") != payload.get("details")
                    ):
                        semantics = False
                    try:
                        expected = (
                            math.log(item["forecast_variance"])
                            + float(payload["target_variance"])
                            / item["forecast_variance"]
                        )
                        if not math.isclose(
                            float(payload["qlike"]),
                            expected,
                            rel_tol=1e-12,
                            abs_tol=1e-12,
                        ):
                            semantics = False
                    except Exception:
                        semantics = False
                prior_status = status
                prior_time = time
        counts = {s: 0 for s in STATUSES}
        latest = {}
        for event in events:
            latest[event["forecast_id"]] = event["status"]
        for row in forecasts:
            counts[latest.get(row["forecast_id"], "PENDING")] += 1
        return {
            "schema_version": meta["schema_version"] if meta else None,
            "record_count": len(rows),
            "forecast_count": len(forecasts),
            "event_count": len(events),
            "chain_head_sha256": previous,
            "hash_chain_valid": chain,
            "record_references_valid": references,
            "semantic_integrity_valid": semantics,
            "sqlite_integrity_check": self.integrity_check(),
            "latest_status_counts": counts,
            "legacy_database_accessed": False,
            "valid": bool(
                chain
                and references
                and semantics
                and meta
                and meta["schema_version"] == SCHEMA_VERSION
                and self.integrity_check() == "ok"
            ),
        }
