"""Event-driven, idempotent research resumption from terminal Airflow runs.

Warehouse reads are read-only aggregate snapshots. The resumption state and
research ledgers live on Airflow's host-mounted logs volume, not in PostgreSQL.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping
import uuid
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, quote
from urllib.request import Request, urlopen

from sqlalchemy import text

from quant.data.warehouse import commit_snapshot_transaction, get_engine


SCHEMA_VERSION = "1.2.0"
CORE_TASKS = (
    "ingest_raw",
    "clean_data",
    "validate_with_spark",
    "load_warehouse",
    "verify_publication_snapshot",
)
DEFAULT_ROOT = Path(os.environ.get("QUANT_RESUMPTION_ROOT", "logs/research/resumption"))
DEFAULT_OPERATIONAL_LEDGER = Path(
    os.environ.get(
        "XAUUSD_FEATURE_SNAPSHOT_LEDGER_PATH",
        "logs/research/features/ledgers/xauusd_snapshot_realized_volatility_20.jsonl",
    )
)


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
    return hashlib.sha256(
        value if isinstance(value, bytes) else _canonical(value)
    ).hexdigest()


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (
        json.dumps(
            value,
            sort_keys=True,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            default=str,
        ).encode("utf-8")
        + b"\n"
    )
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        parent = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(parent)
        finally:
            os.close(parent)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


@contextmanager
def _state_lock(state_path: Path):
    state_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = state_path.with_suffix(state_path.suffix + ".lock")
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object in {path}")
    return value


def _identity_hash(table: str, identity: Mapping[str, Any]) -> str:
    return _sha({"table": table, "identity": dict(identity)})


def _snapshot_content_hash(database_name: str, tables: Mapping[str, Any]) -> str:
    """Hash warehouse content without optional task-specific fingerprints.

    This keeps the aggregate data identity stable when a new derived-input
    fingerprint is added to snapshot metadata.
    """
    canonical = json.loads(json.dumps(tables, default=str))
    for group in canonical.get("market_prices", {}).get("groups", []):
        group.pop("feature_value_input_fingerprint", None)
    return _sha({"database_name": database_name, "tables": canonical})


def read_warehouse_snapshot(*, engine=None) -> dict[str, Any]:
    """Read aggregate metadata and in-database row fingerprints in one RO snapshot.

    No source row values leave PostgreSQL. Fingerprints are computed server-side
    from ordered row JSON and only the digest and aggregate fields are returned.
    Source timestamp columns are retained as raw labels; they are not treated as
    authenticated publication or point-in-time availability clocks.
    """
    selected = engine or get_engine()
    with selected.connect() as connection:
        connection.exec_driver_sql("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
        meta = (
            connection.execute(
                text(
                    "SELECT current_database() AS database_name, current_user AS database_role, "
                    "txid_current_snapshot()::text AS transaction_snapshot_id, "
                    "transaction_timestamp() AS started_at, "
                    "current_setting('transaction_isolation') AS isolation, "
                    "current_setting('transaction_read_only') AS read_only"
                )
            )
            .mappings()
            .one()
        )
        if meta["isolation"] != "repeatable read" or meta["read_only"] != "on":
            raise RuntimeError("warehouse snapshot is not repeatable-read/read-only")

        queries = {
            "market_prices": """
                SELECT symbol, source, provider_symbol, source_exchange, source_interval,
                       count(*) AS row_count, min(trade_date) AS first_observation_date,
                       max(trade_date) AS maximum_observation_date,
                       max(source_timestamp_th) AS maximum_source_timestamp_label,
                       max(ingested_at) AS maximum_ingested_at_label,
                       md5(string_agg(row_to_json(m)::text, E'\\n' ORDER BY trade_date)) AS content_fingerprint,
                       md5(string_agg(row_to_json(ROW(m.trade_date, m.close, m.price_status, m.ohlc_valid))::text,
                                      E'\\n' ORDER BY trade_date)) AS feature_value_input_fingerprint
                FROM public.market_prices AS m
                GROUP BY symbol, source, provider_symbol, source_exchange, source_interval
                ORDER BY symbol, source, provider_symbol, source_exchange, source_interval
            """,
            "macro_indicators": """
                SELECT series_id, source, count(*) AS row_count,
                       min(obs_date) AS first_observation_date,
                       max(obs_date) AS maximum_observation_date,
                       max(source_obs_date) AS maximum_source_observation_date,
                       max(ingested_at) AS maximum_ingested_at_label,
                       md5(string_agg(row_to_json(m)::text, E'\\n' ORDER BY obs_date)) AS content_fingerprint
                FROM public.macro_indicators AS m
                GROUP BY series_id, source ORDER BY series_id, source
            """,
            "cot_positioning": """
                SELECT commodity, market_name, source, count(*) AS row_count,
                       min(report_date) AS first_observation_date,
                       max(report_date) AS maximum_observation_date,
                       max(ingested_at) AS maximum_ingested_at_label,
                       md5(string_agg(row_to_json(c)::text, E'\\n' ORDER BY report_date)) AS content_fingerprint
                FROM public.cot_positioning AS c
                GROUP BY commodity, market_name, source
                ORDER BY commodity, market_name, source
            """,
            "quant_daily_features": """
                SELECT count(*) AS row_count, min(trade_date) AS first_observation_date,
                       max(trade_date) AS maximum_observation_date,
                       md5(string_agg(row_to_json(f)::text, E'\\n' ORDER BY trade_date)) AS content_fingerprint
                FROM public.quant_daily_features AS f
            """,
        }
        tables: dict[str, Any] = {}
        for table, query in queries.items():
            records = [
                dict(row) for row in connection.execute(text(query)).mappings().all()
            ]
            groups = []
            for record in records:
                identity_fields = {
                    key: record.pop(key)
                    for key in (
                        "symbol",
                        "source",
                        "provider_symbol",
                        "source_exchange",
                        "source_interval",
                        "series_id",
                        "commodity",
                        "market_name",
                    )
                    if key in record
                }
                groups.append(
                    {
                        "source_identity": identity_fields,
                        "source_id_sha256": _identity_hash(table, identity_fields),
                        **record,
                    }
                )
            tables[table] = {"group_count": len(groups), "groups": groups}
        end_meta = (
            connection.execute(
                text(
                    "SELECT current_setting('transaction_isolation') AS isolation, "
                    "current_setting('transaction_read_only') AS read_only, "
                    "txid_current_snapshot()::text AS transaction_snapshot_id, "
                    "clock_timestamp() AS finished_at"
                )
            )
            .mappings()
            .one()
        )
        if (
            end_meta["isolation"] != "repeatable read"
            or end_meta["read_only"] != "on"
            or end_meta["transaction_snapshot_id"] != meta["transaction_snapshot_id"]
        ):
            raise RuntimeError(
                "warehouse snapshot isolation/read-only identity changed during read"
            )
        finished = end_meta["finished_at"]
        commit_snapshot_transaction(connection)

    total_rows = {
        name: sum(int(group["row_count"]) for group in item["groups"])
        for name, item in tables.items()
    }
    query_sha256 = _sha(queries)
    implementation_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return {
        "schema_version": SCHEMA_VERSION,
        "database_name": str(meta["database_name"]),
        "database_role": str(meta["database_role"]),
        "transaction_snapshot_id": str(meta["transaction_snapshot_id"]),
        "transaction_started_at_utc": meta["started_at"]
        .astimezone(timezone.utc)
        .isoformat(),
        "observed_at_utc": finished.astimezone(timezone.utc).isoformat(),
        "transaction_isolation": str(meta["isolation"]),
        "transaction_read_only": meta["read_only"] == "on",
        "source_value_rows_exported": False,
        "timestamp_semantics": "source timestamp fields are raw labels; availability is unverified",
        "aggregate_query_sha256": query_sha256,
        "implementation_sha256": implementation_sha256,
        "total_rows_by_table": total_rows,
        "tables": tables,
        "snapshot_content_sha256": _snapshot_content_hash(
            str(meta["database_name"]), tables
        ),
    }


def _phase64_reference(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Phase64 warehouse reference is required: {path}")
    return _read_json(path)


def _matches_phase64_reference(
    snapshot: Mapping[str, Any], reference: Mapping[str, Any]
) -> bool:
    expected = {
        item["symbol"]: (int(item["row_count"]), str(item["latest_trade_date"]))
        for item in reference.get("symbols", [])
    }
    actual = {}
    for group in snapshot.get("tables", {}).get("market_prices", {}).get("groups", []):
        identity = group.get("source_identity", {})
        symbol = identity.get("symbol")
        if symbol in expected:
            actual[symbol] = (
                int(group["row_count"]),
                str(group["maximum_observation_date"]),
            )
    return bool(expected) and actual == expected


def _sync_research_eligibility(
    state: dict[str, Any], *, checked_at_utc: str | None = None
) -> None:
    """Derive task eligibility and pending external dependencies from persisted gates."""
    checked_at = checked_at_utc or _utcnow()
    pending_dependencies = []
    eligibility = {}
    pending_by_task: dict[str, list[str]] = {}
    for item in state.get("pending_research_tasks", []):
        if item.get("status") == "BLOCKED":
            pending_by_task.setdefault(item.get("task_id", "unknown"), []).extend(
                str(blocker) for blocker in item.get("blockers", [])
            )

    for task_id, dependency in state.get("research_task_dependencies", {}).items():
        blockers = list(dict.fromkeys(pending_by_task.get(task_id, [])))
        source_use = dependency.get("source_use")
        source_status = (
            source_use.get("status")
            if isinstance(source_use, Mapping)
            else source_use
            if isinstance(source_use, str)
            else None
        )
        required_source_status = (
            "OWNER_ATTESTATION_VERIFIED_FOR_ACADEMIC_RESEARCH"
            if task_id == "tier1_snapshot_feature_refresh"
            else "AUTHORIZED_SOURCE_PROTOCOL_SCOPE"
        )
        if source_status != required_source_status:
            blockers.append("SOURCE_USE_AUTHORIZATION_NOT_VERIFIED")

        temporal = dependency.get("temporal")
        temporal_status = (
            temporal.get("status") if isinstance(temporal, Mapping) else None
        )
        required_temporal_status = (
            "SNAPSHOT_SCOPED_ONLY"
            if task_id == "tier1_snapshot_feature_refresh"
            else "VERIFIED"
        )
        if temporal_status != required_temporal_status:
            blockers.append("TEMPORAL_AVAILABILITY_UNVERIFIED")

        evaluation = dependency.get("evaluation")
        evaluation_status = (
            evaluation.get("status") if isinstance(evaluation, Mapping) else None
        )
        required_evaluation_status = (
            "DESCRIPTIVE_ONLY"
            if task_id == "tier1_snapshot_feature_refresh"
            else "ELIGIBLE"
        )
        if evaluation_status != required_evaluation_status:
            blockers.append("EVALUATION_ELIGIBILITY_NOT_MET")
        blockers = list(dict.fromkeys(blockers))
        is_eligible = not blockers
        eligibility[task_id] = {
            "status": "ELIGIBLE" if is_eligible else "BLOCKED",
            "blockers": blockers,
            "checked_at_utc": checked_at,
        }
        pending_dependencies.extend(
            {
                "task_id": task_id,
                "dependency": blocker,
                "status": "PENDING",
                "checked_at_utc": checked_at,
            }
            for blocker in blockers
        )
    state["research_eligibility"] = eligibility
    for run_id, receipt in state.get("pending_publication_receipts", {}).items():
        pending_dependencies.append(
            {
                "run_id": run_id,
                "dependency": "RUN_BOUND_PUBLICATION_RECEIPT",
                "status": "RETRY_PENDING",
                "attempts": receipt.get("attempts", 0),
                "next_retry_at_utc": receipt.get("next_retry_at_utc"),
                "checked_at_utc": checked_at,
            }
        )
    state["pending_external_dependencies"] = pending_dependencies


def _upgrade_state_schema(state: dict[str, Any]) -> bool:
    """Add explicit reconciliation, eligibility, and failure records to old state."""
    changed = False
    defaults = {
        "last_reconciled_dag_run_id": state.get("last_processed_dag_run_id"),
        "pending_external_dependencies": [],
        "research_eligibility": {},
        "failed_airflow_tasks": [],
        "failed_research_tasks": [],
    }
    for key, value in defaults.items():
        if key not in state:
            state[key] = value
            changed = True
    if state.get("schema_version") != SCHEMA_VERSION:
        state["schema_version"] = SCHEMA_VERSION
        changed = True
    for task_id, dependency in state.get("research_task_dependencies", {}).items():
        for field, allowed_status, old_allowed_text in (
            (
                "temporal",
                "SNAPSHOT_SCOPED_ONLY",
                "snapshot-scoped computation only; no historical point-in-time claim",
            ),
            (
                "evaluation",
                "DESCRIPTIVE_ONLY",
                "descriptive feature generation only; no predictive validation",
            ),
        ):
            value = dependency.get(field)
            if isinstance(value, str):
                if (
                    value == old_allowed_text
                    and task_id == "tier1_snapshot_feature_refresh"
                ):
                    status = allowed_status
                elif value.startswith("BLOCKED"):
                    status = "BLOCKED"
                else:
                    status = "UNVERIFIED"
                dependency[field] = {"status": status, "detail": value}
                changed = True
    before = (
        state.get("research_eligibility"),
        state.get("pending_external_dependencies"),
    )
    _sync_research_eligibility(state)
    if before != (
        state.get("research_eligibility"),
        state.get("pending_external_dependencies"),
    ):
        changed = True
    return changed


def _tier1_owner_attestation_status(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {
            "status": "BLOCKED_AUTHORIZATION_REFERENCE_MISSING",
            "evidence_path": str(path),
        }
    payload = path.read_bytes()
    lines = payload.decode("utf-8").splitlines()
    grant_marker = (
        "project owner explicitly confirms that authorization to use the existing "
        "PostgreSQL warehouse observations for academic research"
    )
    scope_marker = (
        "PostgreSQL warehouse only; read-only source access; no warehouse mutation"
    )
    grant_lines = [
        index + 1 for index, line in enumerate(lines) if grant_marker in line
    ]
    scope_lines = [
        index + 1 for index, line in enumerate(lines) if scope_marker in line
    ]
    caveat = any(
        "not independently verified provider or vendor documentation" in line
        for line in lines
    )
    if not grant_lines or not scope_lines or not caveat:
        return {
            "status": "BLOCKED_AUTHORIZATION_SCOPE_UNVERIFIED",
            "evidence_path": str(path),
            "evidence_sha256": hashlib.sha256(payload).hexdigest(),
        }
    return {
        "status": "OWNER_ATTESTATION_VERIFIED_FOR_ACADEMIC_RESEARCH",
        "evidence_path": str(path),
        "source_document": "EDA_MISSION.md",
        "grant_line_numbers": grant_lines,
        "read_only_scope_line_numbers": scope_lines,
        "evidence_sha256": hashlib.sha256(payload).hexdigest(),
        "limitation": "owner-provided; provider/vendor terms not independently verified",
    }


def initialize_state(
    snapshot: Mapping[str, Any],
    *,
    root: str | Path = DEFAULT_ROOT,
    initialized_at_utc: str | None = None,
    phase64_reference: Mapping[str, Any] | None = None,
    tier1_authorization: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Create the immutable initial baseline and recover state idempotently."""
    directory = Path(root)
    baseline_path = directory / "baseline.json"
    state_path = directory / "state.json"
    with _state_lock(state_path):
        if baseline_path.exists() and state_path.exists():
            baseline = _read_json(baseline_path)
            recorded = baseline.pop("baseline_sha256", None)
            if recorded != _sha(baseline):
                raise ValueError("resumption baseline checksum mismatch")
            state = _read_json(state_path)
            prior = state["baseline_verification"].get("baseline_sha256")
            if prior is not None and prior != recorded:
                raise ValueError("state references a different resumption baseline")
            if prior is None:
                state["baseline_verification"]["baseline_sha256"] = recorded
            if _upgrade_state_schema(state) or prior is None:
                _atomic_json(state_path, state)
            return state
        if baseline_path.exists():
            baseline = _read_json(baseline_path)
            recorded = baseline.pop("baseline_sha256", None)
            if recorded != _sha(baseline):
                raise ValueError("resumption baseline checksum mismatch")
            baseline["baseline_sha256"] = recorded
            snapshot = baseline["snapshot"]
            timestamp = baseline["initialized_at_utc"]
            phase64_match = bool(baseline["phase64_market_aggregate_match"])
            phase64_hash = baseline["phase64_reference_sha256"]
        elif state_path.exists():
            prior_state = _read_json(state_path)
            snapshot = prior_state["last_verified_warehouse_snapshot"]
            timestamp = prior_state["initialized_at_utc"]
            phase64_match = bool(
                prior_state["baseline_verification"]["phase64_market_aggregate_match"]
            )
            phase64_hash = prior_state["baseline_verification"][
                "phase64_reference_sha256"
            ]
            baseline = {
                "baseline_id": "phase65-live-initialization",
                "initialized_at_utc": timestamp,
                "snapshot": snapshot,
                "phase64_reference_sha256": phase64_hash,
                "phase64_market_aggregate_match": phase64_match,
            }
            baseline["baseline_sha256"] = _sha(baseline)
            _atomic_json(baseline_path, baseline)
        else:
            timestamp = initialized_at_utc or _utcnow()
            if phase64_reference is None:
                phase64_reference = _phase64_reference(
                    directory / "phase64_reference.json"
                )
            phase64_match = _matches_phase64_reference(snapshot, phase64_reference)
            phase64_hash = _sha(phase64_reference)
            baseline = {
                "baseline_id": "phase65-live-initialization",
                "initialized_at_utc": timestamp,
                "snapshot": dict(snapshot),
                "phase64_reference_sha256": phase64_hash,
                "phase64_market_aggregate_match": phase64_match,
            }
            baseline["baseline_sha256"] = _sha(baseline)
            _atomic_json(baseline_path, baseline)
        if tier1_authorization is None:
            tier1_authorization = _tier1_owner_attestation_status(
                directory / "EDA_MISSION.md"
            )
        state = {
            "schema_version": SCHEMA_VERSION,
            "initialized_at_utc": timestamp,
            "baseline_verification": {
                "phase64_market_aggregate_match": phase64_match,
                "phase64_reference_sha256": phase64_hash,
                "baseline_sha256": baseline["baseline_sha256"],
                "baseline_source": "Phase64 live Docker recheck, verified against current live aggregate snapshot",
            },
            "last_processed_dag_run_id": None,
            "last_reconciled_dag_run_id": None,
            "last_verified_warehouse_snapshot": dict(snapshot),
            "authorization_status": {
                "tier1_snapshot_feature_refresh": dict(tier1_authorization),
                "H49-XAU-REPORTED-VOLUME-SHOCK": "BLOCKED_SOURCE_RIGHTS; reviewed source/protocol manifest absent",
            },
            "research_task_dependencies": {
                "tier1_snapshot_feature_refresh": {
                    "source_use": dict(tier1_authorization),
                    "temporal": {
                        "status": "SNAPSHOT_SCOPED_ONLY",
                        "detail": "No historical point-in-time claim",
                    },
                    "evaluation": {
                        "status": "DESCRIPTIVE_ONLY",
                        "detail": "No predictive validation",
                    },
                },
                "H49-XAU-REPORTED-VOLUME-SHOCK": {
                    "source_use": "BLOCKED; manifest/evidence not present",
                    "temporal": {
                        "status": "BLOCKED",
                        "detail": "Source publication/bar-completion clock unverified",
                    },
                    "evaluation": {
                        "status": "BLOCKED",
                        "detail": "No post-cutoff origins/targets or 252 mature pairs",
                    },
                },
            },
            "completed_research_tasks": [],
            "failed_airflow_tasks": [],
            "failed_research_tasks": [],
            "pending_external_dependencies": [],
            "research_eligibility": {},
            "pending_research_tasks": [],
            "processed_runs": {},
            "resume_decisions": [],
            "pending_publication_receipts": {},
        }
        _sync_research_eligibility(state)
        _atomic_json(state_path, state)
        return state


def publication_receipt_path(run_id: str, *, root: str | Path = DEFAULT_ROOT) -> Path:
    return Path(root) / "publications" / f"{_sha(run_id)[:32]}.json"


def capture_publication_snapshot(
    run_id: str, *, root: str | Path = DEFAULT_ROOT, engine=None
) -> dict[str, Any]:
    """Capture publication evidence after load_warehouse succeeded."""
    if not run_id or not isinstance(run_id, str):
        raise ValueError("Airflow run_id is required")
    snapshot = read_warehouse_snapshot(engine=engine)
    receipt = {
        "schema_version": SCHEMA_VERSION,
        "dag_id": "quant_data_pipeline",
        "run_id": run_id,
        "publication_status": "PUBLISHED_AND_READ_BACK",
        "captured_at_utc": _utcnow(),
        "snapshot": snapshot,
    }
    receipt["receipt_sha256"] = _sha(receipt)
    path = publication_receipt_path(run_id, root=root)
    _atomic_json(path, receipt)
    return {
        "run_id": run_id,
        "receipt_path": str(path),
        "receipt_sha256": receipt["receipt_sha256"],
        "snapshot_content_sha256": snapshot["snapshot_content_sha256"],
        "transaction_snapshot_id": snapshot["transaction_snapshot_id"],
    }


def _receipt_is_valid(receipt_path: Path, run_id: str) -> dict[str, Any] | None:
    if not receipt_path.is_file():
        return None
    receipt = _read_json(receipt_path)
    digest = receipt.pop("receipt_sha256", None)
    snapshot = receipt.get("snapshot", {})
    if (
        digest != _sha(receipt)
        or receipt.get("dag_id") != "quant_data_pipeline"
        or receipt.get("run_id") != run_id
        or receipt.get("publication_status") != "PUBLISHED_AND_READ_BACK"
        or snapshot.get("database_name") != "quant_warehouse"
        or snapshot.get("transaction_read_only") is not True
        or snapshot.get("transaction_isolation") != "repeatable read"
        or not _is_sha256(snapshot.get("snapshot_content_sha256"))
        or not _is_sha256(snapshot.get("aggregate_query_sha256"))
        or not _is_sha256(snapshot.get("implementation_sha256"))
    ):
        return None
    receipt["receipt_sha256"] = digest
    return receipt


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value.lower())
    )


def _h49_authorization_status(root: Path) -> dict[str, Any]:
    protocol_path = root.parent / "prospective" / "volume_shock_protocol_v8.json"
    authorization_path = root.parent / "prospective" / "xauusd_ml_authorization.json"
    if not protocol_path.is_file():
        return {
            "status": "BLOCKED_PROTOCOL_MISSING",
            "protocol_path": str(protocol_path),
        }
    try:
        protocol = _read_json(protocol_path)
        from quant.eda.prospective_features import _source_use_provenance

        provenance = _source_use_provenance(authorization_path, protocol)
    except (OSError, ValueError, TypeError, KeyError):
        provenance = None
    if provenance is None:
        return {
            "status": "BLOCKED_SOURCE_RIGHTS",
            "authorization_path": str(authorization_path),
            "reviewed_source_protocol_manifest_verified": False,
        }
    return {
        "status": "AUTHORIZED_SOURCE_PROTOCOL_SCOPE",
        "authorization_path": str(authorization_path),
        "reviewed_source_protocol_manifest_verified": True,
        **provenance,
    }


def _refresh_authorization_status(root: str | Path = DEFAULT_ROOT) -> dict[str, Any]:
    directory = Path(root)
    state_path = directory / "state.json"
    status = _h49_authorization_status(directory)
    tier1_status = _tier1_owner_attestation_status(directory / "EDA_MISSION.md")
    with _state_lock(state_path):
        state = _read_json(state_path)
        _upgrade_state_schema(state)
        state["authorization_status"]["H49-XAU-REPORTED-VOLUME-SHOCK"] = status
        state["research_task_dependencies"]["H49-XAU-REPORTED-VOLUME-SHOCK"][
            "source_use"
        ] = status
        _apply_tier1_authorization(state, tier1_status)
        _sync_research_eligibility(state)
        _atomic_json(state_path, state)
    return {
        "H49-XAU-REPORTED-VOLUME-SHOCK": status,
        "tier1_snapshot_feature_refresh": tier1_status,
    }


def _apply_tier1_authorization(
    state: dict[str, Any], tier1_status: Mapping[str, Any]
) -> None:
    authorized = (
        tier1_status.get("status") == "OWNER_ATTESTATION_VERIFIED_FOR_ACADEMIC_RESEARCH"
    )
    state["authorization_status"]["tier1_snapshot_feature_refresh"] = dict(tier1_status)
    state["research_task_dependencies"]["tier1_snapshot_feature_refresh"][
        "source_use"
    ] = dict(tier1_status)
    for item in state["pending_research_tasks"]:
        if item.get("task_id") != "tier1_snapshot_feature_refresh":
            continue
        if item.get("status") in {"PENDING", "RETRY_PENDING"} and not authorized:
            item.update(
                {
                    "status": "BLOCKED",
                    "blockers": ["OWNER_ACADEMIC_RESEARCH_AUTHORIZATION_NOT_VERIFIED"],
                    "blocked_at_utc": _utcnow(),
                }
            )
        elif (
            item.get("status") == "BLOCKED"
            and item.get("source_identity_unchanged") is True
            and authorized
        ):
            item.update(
                {
                    "status": "PENDING",
                    "blockers": [],
                    "unblocked_at_utc": _utcnow(),
                    "unblocked_reason": "owner authorization reference verified",
                }
            )
            state["resume_decisions"].append(
                {
                    "run_id": item["run_id"],
                    "task_id": item["task_id"],
                    "status": "TASK_UNBLOCKED",
                    "recorded_at_utc": _utcnow(),
                }
            )


def _event_decision(
    run_id: str,
    dag_state: str,
    task_states: Mapping[str, str | None],
    receipt: Mapping[str, Any] | None,
    previous: Mapping[str, Any],
    *,
    completed_at_utc: str,
    h49_authorization: Mapping[str, Any] | None = None,
    tier1_authorization: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if dag_state != "success":
        return {
            "run_id": run_id,
            "status": "DAG_FAILED",
            "dag_state": dag_state,
            "task_states": dict(task_states),
            "resume_tasks": [],
            "dag_completed_at_utc": completed_at_utc,
            "recorded_at_utc": _utcnow(),
        }
    if any(task_states.get(task) != "success" for task in CORE_TASKS):
        return {
            "run_id": run_id,
            "status": "TASK_TERMINAL_STATE_INCOMPLETE",
            "dag_state": dag_state,
            "task_states": dict(task_states),
            "resume_tasks": [],
            "dag_completed_at_utc": completed_at_utc,
            "recorded_at_utc": _utcnow(),
        }
    if receipt is None:
        return {
            "run_id": run_id,
            "status": "PUBLICATION_UNVERIFIED",
            "dag_state": dag_state,
            "task_states": dict(task_states),
            "resume_tasks": [],
            "dag_completed_at_utc": completed_at_utc,
            "recorded_at_utc": _utcnow(),
        }
    current = receipt["snapshot"]
    old_hash = previous.get("snapshot_content_sha256")
    new_hash = current.get("snapshot_content_sha256")
    if not isinstance(new_hash, str) or len(new_hash) != 64:
        return {
            "run_id": run_id,
            "status": "PUBLICATION_UNVERIFIED",
            "reason": "receipt lacks a valid aggregate snapshot fingerprint",
            "resume_tasks": [],
            "dag_completed_at_utc": completed_at_utc,
            "recorded_at_utc": _utcnow(),
        }
    if new_hash == old_hash:
        return {
            "run_id": run_id,
            "status": "NO_DATA_CHANGE",
            "dag_state": dag_state,
            "loader_publication_verified": True,
            "database_snapshot_id": current.get("transaction_snapshot_id"),
            "snapshot_content_sha256": new_hash,
            "changed_tables": [],
            "resume_tasks": [],
            "dag_completed_at_utc": completed_at_utc,
            "recorded_at_utc": _utcnow(),
        }

    old_tables = previous.get("tables", {})
    new_tables = current.get("tables", {})
    changed_tables = sorted(
        name
        for name in set(old_tables) | set(new_tables)
        if _sha(old_tables.get(name)) != _sha(new_tables.get(name))
    )
    old_market = old_tables.get("market_prices", {}).get("groups", [])
    new_market = new_tables.get("market_prices", {}).get("groups", [])
    old_xau = [
        item
        for item in old_market
        if item.get("source_identity", {}).get("symbol") == "XAUUSD"
    ]
    new_xau = [
        item
        for item in new_market
        if item.get("source_identity", {}).get("symbol") == "XAUUSD"
    ]
    xau_changed = _sha(old_xau) != _sha(new_xau)
    old_tier1_inputs = [item.get("feature_value_input_fingerprint") for item in old_xau]
    new_tier1_inputs = [item.get("feature_value_input_fingerprint") for item in new_xau]
    tier1_input_changed = _sha(old_tier1_inputs) != _sha(new_tier1_inputs)
    resume_tasks = []
    authorization = dict(h49_authorization or {"status": "BLOCKED_SOURCE_RIGHTS"})
    h49_blockers = []
    if authorization.get("reviewed_source_protocol_manifest_verified") is not True:
        h49_blockers.append("REVIEWED_SOURCE_PROTOCOL_AUTHORIZATION_MISSING")
    h49_blockers.extend(
        (
            "SOURCE_PUBLICATION_AND_BAR_COMPLETION_CLOCKS_UNVERIFIED",
            "NO_252_MATURE_PROSPECTIVE_PAIRS",
        )
    )
    blockers = {"H49-XAU-REPORTED-VOLUME-SHOCK": h49_blockers}
    tier1_auth = dict(
        tier1_authorization or {"status": "BLOCKED_AUTHORIZATION_REFERENCE_MISSING"}
    )
    old_ids = {item.get("source_id_sha256") for item in old_xau}
    new_ids = {item.get("source_id_sha256") for item in new_xau}
    tier1_identity_unchanged = bool(old_ids) and old_ids == new_ids
    tier1_relevant_change = tier1_input_changed or not tier1_identity_unchanged
    if tier1_relevant_change:
        # This is the already authorized descriptive, snapshot-scoped Tier1
        # computation. It is not a model fit or a point-in-time validation.
        if (
            tier1_auth.get("status")
            == "OWNER_ATTESTATION_VERIFIED_FOR_ACADEMIC_RESEARCH"
            and tier1_identity_unchanged
            and tier1_input_changed
        ):
            resume_tasks.append("tier1_snapshot_feature_refresh")
        else:
            blockers["tier1_snapshot_feature_refresh"] = [
                (
                    "SOURCE_IDENTITY_CHANGED_OR_NEW; human source review required"
                    if not tier1_identity_unchanged
                    else "OWNER_ACADEMIC_RESEARCH_AUTHORIZATION_NOT_VERIFIED"
                )
            ]
    return {
        "run_id": run_id,
        "status": "DATA_CHANGED",
        "dag_state": dag_state,
        "loader_publication_verified": True,
        "database_snapshot_id": current.get("transaction_snapshot_id"),
        "snapshot_content_sha256": new_hash,
        "changed_tables": changed_tables,
        "xauusd_source_changed": xau_changed,
        "tier1_feature_input_changed": tier1_input_changed,
        "resume_tasks": resume_tasks,
        "blocked_tasks": blockers,
        "dag_completed_at_utc": completed_at_utc,
        "authorization_status": {
            "H49-XAU-REPORTED-VOLUME-SHOCK": authorization,
            "tier1_snapshot_feature_refresh": tier1_auth,
        },
        "recorded_at_utc": _utcnow(),
    }


def process_terminal_run(
    run_id: str,
    dag_state: str,
    task_states: Mapping[str, str | None],
    *,
    end_date: str,
    root: str | Path = DEFAULT_ROOT,
) -> dict[str, Any]:
    """Persist one terminal DAG result; idempotent and safe across processes."""
    directory = Path(root)
    state_path = directory / "state.json"
    with _state_lock(state_path):
        if not state_path.exists():
            raise FileNotFoundError(
                f"resumption baseline/state is missing: {state_path}"
            )
        state = _read_json(state_path)
        _upgrade_state_schema(state)
        existing = state["processed_runs"].get(run_id)
        if existing:
            return {**existing, "duplicate_event": True}
        if end_date <= state["initialized_at_utc"]:
            return {
                "run_id": run_id,
                "status": "BEFORE_BASELINE",
                "resume_tasks": [],
                "duplicate_event": False,
            }
        receipt = _receipt_is_valid(
            publication_receipt_path(run_id, root=directory), run_id
        )
        all_core_tasks_success = all(
            task_states.get(task) == "success" for task in CORE_TASKS
        )
        if dag_state == "success" and all_core_tasks_success and receipt is None:
            repeated = run_id in state["pending_publication_receipts"]
            pending = state["pending_publication_receipts"].setdefault(
                run_id,
                {
                    "run_id": run_id,
                    "attempts": 0,
                    "first_seen_at_utc": _utcnow(),
                },
            )
            retry_at = pending.get("next_retry_at_utc")
            if retry_at and datetime.fromisoformat(retry_at) > datetime.now(
                timezone.utc
            ):
                return {
                    "run_id": run_id,
                    "status": "PUBLICATION_UNVERIFIED",
                    "resume_tasks": [],
                    "retryable": True,
                    "next_retry_at_utc": retry_at,
                    "duplicate_event": True,
                }
            pending["attempts"] += 1
            checked_at = datetime.now(timezone.utc)
            pending["last_checked_at_utc"] = checked_at.isoformat()
            delay_seconds = min(3600, 60 * (2 ** min(pending["attempts"] - 1, 6)))
            pending["next_retry_at_utc"] = datetime.fromtimestamp(
                checked_at.timestamp() + delay_seconds, timezone.utc
            ).isoformat()
            state["last_reconciled_dag_run_id"] = run_id
            decision = {
                "run_id": run_id,
                "status": "PUBLICATION_UNVERIFIED",
                "resume_tasks": [],
                "retryable": True,
                "next_retry_at_utc": pending["next_retry_at_utc"],
                "duplicate_event": repeated,
            }
            state["resume_decisions"].append(decision)
            _sync_research_eligibility(state)
            _atomic_json(state_path, state)
            return decision
        decision = _event_decision(
            run_id,
            dag_state,
            task_states,
            receipt,
            state["last_verified_warehouse_snapshot"],
            completed_at_utc=end_date,
            h49_authorization=_h49_authorization_status(directory),
            tier1_authorization=_tier1_owner_attestation_status(
                directory / "EDA_MISSION.md"
            ),
        )
        if decision["status"] in {"NO_DATA_CHANGE", "DATA_CHANGED"} and not state.get(
            "baseline_verification", {}
        ).get("phase64_market_aggregate_match"):
            decision["resume_tasks"] = []
            decision.setdefault("blocked_tasks", {})["all"] = [
                "PHASE64_REFERENCE_MISMATCH_REQUIRES_BASELINE_REVIEW"
            ]
            decision["status"] = "BASELINE_REVIEW_REQUIRED"
        failed_states = {"failed", "upstream_failed"}
        failed_tasks = sorted(
            task
            for task, task_state in task_states.items()
            if str(task_state).lower() in failed_states
        )
        for task_id in failed_tasks:
            if not any(
                item.get("run_id") == run_id and item.get("task_id") == task_id
                for item in state["failed_airflow_tasks"]
            ):
                state["failed_airflow_tasks"].append(
                    {
                        "run_id": run_id,
                        "task_id": task_id,
                        "task_state": str(task_states[task_id]).lower(),
                        "dag_state": dag_state,
                        "observed_at_utc": _utcnow(),
                    }
                )
        if decision["status"] == "TASK_TERMINAL_STATE_INCOMPLETE":
            # A scheduler/task mismatch is retryable; do not advance the cursor.
            state["last_reconciled_dag_run_id"] = run_id
            retry_decision = {**decision, "retryable": True}
            state["resume_decisions"].append(retry_decision)
            _sync_research_eligibility(state)
            _atomic_json(state_path, state)
            return retry_decision
        if (
            decision["status"] == "NO_DATA_CHANGE"
            or decision["status"] == "DATA_CHANGED"
        ):
            state["last_verified_warehouse_snapshot"] = dict(receipt["snapshot"])
            state["pending_publication_receipts"].pop(run_id, None)
            for task in decision.get("resume_tasks", []):
                pending_key = f"{run_id}:{task}"
                if not any(
                    item.get("key") == pending_key
                    for item in state["pending_research_tasks"]
                ):
                    state["pending_research_tasks"].append(
                        {
                            "key": pending_key,
                            "run_id": run_id,
                            "task_id": task,
                            "status": "PENDING",
                            "attempts": 0,
                        }
                    )
            if decision["status"] == "DATA_CHANGED":
                for task, blockers in decision.get("blocked_tasks", {}).items():
                    if task == "H49-XAU-REPORTED-VOLUME-SHOCK" and not decision.get(
                        "xauusd_source_changed"
                    ):
                        continue
                    pending_key = f"{run_id}:{task}"
                    if any(
                        item.get("key") == pending_key
                        for item in state["pending_research_tasks"]
                    ):
                        continue
                    state["pending_research_tasks"].append(
                        {
                            "key": pending_key,
                            "run_id": run_id,
                            "task_id": task,
                            "status": "BLOCKED",
                            "attempts": 0,
                            "blockers": list(blockers),
                            "source_identity_unchanged": task
                            == "tier1_snapshot_feature_refresh"
                            and "SOURCE_IDENTITY_CHANGED_OR_NEW; human source review required"
                            not in blockers,
                        }
                    )
        state["processed_runs"][run_id] = decision
        state["last_processed_dag_run_id"] = run_id
        state["last_reconciled_dag_run_id"] = run_id
        state["resume_decisions"].append(decision)
        _sync_research_eligibility(state)
        _atomic_json(state_path, state)
        return decision


def reconcile_airflow_runs(*, root: str | Path = DEFAULT_ROOT) -> dict[str, Any]:
    """Reconcile terminal scheduled source DAG runs from Airflow's metadata DB."""
    state = _read_json(Path(root) / "state.json")
    token = _airflow_api_token()
    runs = []
    offset = 0
    while True:
        params = urlencode({"limit": 1000, "offset": offset})
        page = _airflow_api_get(
            f"/api/v2/dags/quant_data_pipeline/dagRuns?{params}", token=token
        ).get("dag_runs")
        if not isinstance(page, list):
            raise RuntimeError("Airflow API run response lacks dag_runs")
        runs.extend(page)
        if len(page) < 1000:
            break
        offset += len(page)
    candidates = []
    for run in runs:
        run_id = run.get("dag_run_id", "")
        dag_state = str(run.get("state", "")).lower()
        end_date = run.get("end_date")
        # Scheduled runs are identified from Airflow's run ID; manual/backfill
        # runs do not create autonomous research events.
        if (
            not run_id.startswith("scheduled__")
            or dag_state not in {"success", "failed"}
            or not end_date
        ):
            continue
        completed = datetime.fromisoformat(end_date.replace("Z", "+00:00")).astimezone(
            timezone.utc
        )
        if completed.isoformat() <= state["initialized_at_utc"]:
            continue
        encoded_run_id = quote(run_id, safe="")
        task_response = _airflow_api_get(
            f"/api/v2/dags/quant_data_pipeline/dagRuns/{encoded_run_id}/taskInstances?limit=1000",
            token=token,
        )
        task_records = task_response.get("task_instances")
        if not isinstance(task_records, list):
            raise RuntimeError(
                f"Airflow API task response lacks task_instances for {run_id}"
            )
        task_states = {item["task_id"]: item.get("state") for item in task_records}
        candidates.append((run_id, dag_state, task_states, completed.isoformat()))
    results = [
        process_terminal_run(*item[:3], end_date=item[3], root=root)
        for item in sorted(candidates, key=lambda value: (value[3], value[0]))
    ]
    state = _read_json(Path(root) / "state.json")
    return {
        "status": "RECONCILED",
        "terminal_run_count": len(candidates),
        "new_event_count": sum(
            not item.get("duplicate_event", False)
            and item.get("status") != "BEFORE_BASELINE"
            for item in results
        ),
        "decisions": results,
        "last_processed_dag_run_id": state.get("last_processed_dag_run_id"),
        "pending_research_task_count": len(state.get("pending_research_tasks", [])),
    }


def _airflow_api_token() -> str:
    """Obtain a short-lived Airflow API bearer token without persisting it."""
    base = os.environ.get(
        "QUANT_AIRFLOW_API_BASE_URL", "http://airflow-api-server:8080"
    ).rstrip("/")
    username = os.environ.get("AIRFLOW_ADMIN_USERNAME")
    password = os.environ.get("AIRFLOW_ADMIN_PASSWORD")
    if not username or not password:
        raise RuntimeError(
            "Airflow API credentials are unavailable in watcher environment"
        )
    token_request = Request(
        base + "/auth/token",
        data=json.dumps(
            {
                "username": username,
                "password": password,
            }
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(token_request, timeout=20) as response:
            token_payload = json.loads(response.read())
    except (HTTPError, URLError, TimeoutError) as error:
        raise RuntimeError(
            f"Airflow API token request failed: {type(error).__name__}"
        ) from error
    token = token_payload.get("access_token")
    if not isinstance(token, str) or not token:
        raise RuntimeError("Airflow API did not return an access token")
    return token


def _airflow_api_get(path: str, *, token: str) -> dict[str, Any]:
    """Use Airflow 3's authenticated public API, never the task ORM/session."""
    base = os.environ.get(
        "QUANT_AIRFLOW_API_BASE_URL", "http://airflow-api-server:8080"
    ).rstrip("/")
    request = Request(base + path, headers={"Authorization": f"Bearer {token}"})
    try:
        with urlopen(request, timeout=30) as response:
            value = json.loads(response.read())
    except (HTTPError, URLError, TimeoutError) as error:
        raise RuntimeError(
            f"Airflow API state request failed: {type(error).__name__}"
        ) from error
    if not isinstance(value, dict):
        raise RuntimeError("Airflow API state response must be a JSON object")
    return value


def _execute_tier1_refresh() -> dict[str, Any]:
    from quant.eda.features.database_snapshot import build_live_snapshot_feature
    from quant.eda.features.incremental_ledger import append_snapshot_artifact

    artifact = build_live_snapshot_feature()
    artifact = _redact_raw_dependency_values(artifact)
    result = append_snapshot_artifact(artifact, DEFAULT_OPERATIONAL_LEDGER)
    return {
        "status": result["status"],
        "last_dependency_date": result["last_dependency_date"],
        "dependency_sha256": result["dependency_sha256"],
        "database_snapshot_id": artifact["database_snapshot_id"],
    }


def _redact_raw_dependency_values(artifact: Mapping[str, Any]) -> dict[str, Any]:
    """Keep reproducible dependency hashes but omit source OHLC values from disk."""
    output = dict(artifact)
    dependencies = artifact.get("dependencies")
    if not isinstance(dependencies, list) or len(dependencies) != 21:
        raise ValueError("Tier1 artifact must have exactly 21 source dependencies")
    redacted = []
    for item in dependencies:
        if not isinstance(item, Mapping) or "close_float_hex" not in item:
            raise ValueError(
                "Tier1 dependency is missing its canonical close representation"
            )
        close_digest = hashlib.sha256(
            str(item["close_float_hex"]).encode("ascii")
        ).hexdigest()
        redacted.append(
            {
                key: value
                for key, value in item.items()
                if key not in {"close", "close_float_hex"}
            }
            | {
                "close_value_sha256": close_digest,
            }
        )
    output["source_dependency_sha256"] = artifact.get("dependency_sha256")
    output["dependencies"] = redacted
    output["dependency_sha256"] = _sha(redacted)
    output["lineage_privacy"] = (
        "raw source values omitted; source close dependencies represented by per-row SHA-256"
    )
    return output


def dispatch_pending_research(
    *,
    root: str | Path = DEFAULT_ROOT,
    feature_runner=None,
    lease_seconds: int = 600,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Claim, execute, and persist eligible work with lease-based crash recovery."""
    runner = feature_runner or _execute_tier1_refresh
    state_path = Path(root) / "state.json"
    dispatch_now = now or datetime.now(timezone.utc)
    claims = []
    with _state_lock(state_path):
        state = _read_json(state_path)
        _upgrade_state_schema(state)
        tier1_status = _tier1_owner_attestation_status(Path(root) / "EDA_MISSION.md")
        _apply_tier1_authorization(state, tier1_status)
        _sync_research_eligibility(state)
        for item in state["pending_research_tasks"]:
            if item.get("task_id") != "tier1_snapshot_feature_refresh":
                continue
            status = item.get("status")
            retry_at = item.get("next_retry_at_utc")
            eligible = status in {"PENDING", "RETRY_PENDING"} and (
                not retry_at or datetime.fromisoformat(retry_at) <= dispatch_now
            )
            if status == "RUNNING":
                lease_until = item.get("lease_expires_at_utc")
                eligible = (
                    bool(lease_until)
                    and datetime.fromisoformat(lease_until) <= dispatch_now
                )
            if not eligible:
                continue
            if (
                state.get("research_eligibility", {})
                .get(item["task_id"], {})
                .get("status")
                != "ELIGIBLE"
            ):
                continue
            token = uuid.uuid4().hex
            item["status"] = "RUNNING"
            item["attempts"] = int(item.get("attempts", 0)) + 1
            item["claim_token"] = token
            item["claimed_at_utc"] = dispatch_now.isoformat()
            item["lease_expires_at_utc"] = datetime.fromtimestamp(
                dispatch_now.timestamp() + max(0, lease_seconds), timezone.utc
            ).isoformat()
            claims.append(
                {
                    "key": item["key"],
                    "run_id": item["run_id"],
                    "task_id": item["task_id"],
                    "attempts": item["attempts"],
                    "claim_token": token,
                }
            )
        _sync_research_eligibility(state)
        _atomic_json(state_path, state)

    outcomes = []
    for claim in claims:
        try:
            result = runner()
            outcome = {
                "key": claim["key"],
                "status": "COMPLETED",
                "result": result,
                "completed_at_utc": _utcnow(),
            }
        except Exception as error:
            attempted = datetime.now(timezone.utc)
            retry_seconds = min(3600, 60 * (2 ** min(max(claim["attempts"] - 1, 0), 6)))
            outcome = {
                "key": claim["key"],
                "status": "RETRY_PENDING",
                "attempted_at_utc": attempted.isoformat(),
                "next_retry_at_utc": datetime.fromtimestamp(
                    attempted.timestamp() + retry_seconds, timezone.utc
                ).isoformat(),
                "error_type": type(error).__name__,
                "error": str(error),
            }
        with _state_lock(state_path):
            state = _read_json(state_path)
            record = next(
                (
                    item
                    for item in state["pending_research_tasks"]
                    if item.get("key") == claim["key"]
                ),
                None,
            )
            if record is None or record.get("claim_token") != claim["claim_token"]:
                outcomes.append({"key": claim["key"], "status": "STALE_CLAIM_IGNORED"})
                continue
            record.update(outcome)
            record.pop("claim_token", None)
            record.pop("lease_expires_at_utc", None)
            if outcome["status"] == "COMPLETED":
                for failure in state["failed_research_tasks"]:
                    if failure.get("key") == claim["key"] and not failure.get(
                        "recovered_at_utc"
                    ):
                        failure.update(
                            {
                                "status": "RECOVERED",
                                "recovered_at_utc": outcome["completed_at_utc"],
                            }
                        )
                completed = {
                    "key": claim["key"],
                    "task_id": claim["task_id"],
                    "run_id": claim["run_id"],
                    **outcome,
                }
                if not any(
                    x.get("key") == claim["key"]
                    for x in state["completed_research_tasks"]
                ):
                    state["completed_research_tasks"].append(completed)
            else:
                state["failed_research_tasks"].append(
                    {
                        "key": claim["key"],
                        "run_id": claim["run_id"],
                        "task_id": claim["task_id"],
                        "attempt": claim["attempts"],
                        "status": "FAILED",
                        "retryable": True,
                        "error_type": outcome["error_type"],
                        "error": outcome["error"],
                        "attempted_at_utc": outcome["attempted_at_utc"],
                        "next_retry_at_utc": outcome["next_retry_at_utc"],
                    }
                )
            _sync_research_eligibility(state)
            _atomic_json(state_path, state)
        outcomes.append(outcome)
    return {"status": "DISPATCHED", "task_count": len(outcomes), "outcomes": outcomes}


def run_resumption_cycle(*, root: str | Path = DEFAULT_ROOT) -> dict[str, Any]:
    """Airflow watcher entry point: reconcile terminal runs, then dispatch eligible work."""
    state_path = Path(root) / "state.json"
    if not state_path.exists():
        snapshot = read_warehouse_snapshot()
        state = initialize_state(snapshot, root=root)
        return {
            "status": "BASELINE_INITIALIZED",
            "baseline_verification": state["baseline_verification"],
            "research_workers_launched": False,
        }
    prior_state = _read_json(state_path)
    initialize_state(prior_state["last_verified_warehouse_snapshot"], root=root)
    authorization = _refresh_authorization_status(root)
    reconciled = reconcile_airflow_runs(root=root)
    dispatched = dispatch_pending_research(root=root)
    return {
        "status": "COMPLETED",
        "reconciliation": reconciled,
        "authorization_status": authorization,
        "dispatch": dispatched,
    }
