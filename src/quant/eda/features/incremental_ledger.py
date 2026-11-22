"""Append-only snapshot history for DB-backed realized-volatility features."""

from __future__ import annotations

import argparse
from datetime import date
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

from quant.eda.features.database_snapshot import FEATURE_ID, build_live_snapshot_feature


DEFAULT_LEDGER = Path(
    "research/features/ledgers/xauusd_snapshot_realized_volatility_20.jsonl"
)


class FeatureLedgerError(ValueError):
    """The feature artifact or append-only ledger violates its contract."""


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str
    ).encode("utf-8")


def _sha(value: Any) -> str:
    return hashlib.sha256(
        value if isinstance(value, bytes) else _canonical_bytes(value)
    ).hexdigest()


def _write_all_append(descriptor: int, payload: bytes) -> None:
    """Append a full payload or restore the original file length on failure."""
    original_size = os.fstat(descriptor).st_size
    remaining = memoryview(payload)
    try:
        while remaining:
            written = os.write(descriptor, remaining)
            if written <= 0:
                raise OSError("append returned a zero-length write")
            remaining = remaining[written:]
        os.fsync(descriptor)
    except BaseException:
        os.ftruncate(descriptor, original_size)
        os.fsync(descriptor)
        raise


def _fsync_parent(path: Path) -> None:
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _read_and_validate(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    payload = path.read_bytes()
    if payload and not payload.endswith(b"\n"):
        raise FeatureLedgerError("feature ledger has an unterminated final record")
    events = []
    previous = "0" * 64
    for sequence, line in enumerate(payload.decode("utf-8").splitlines(), start=1):
        event = json.loads(line)
        stored_hash = event.pop("event_sha256", None)
        if (
            event.get("sequence") != sequence
            or event.get("previous_event_sha256") != previous
        ):
            raise FeatureLedgerError(
                "feature ledger sequence/hash-chain order is invalid"
            )
        calculated = _sha(event)
        if stored_hash != calculated:
            raise FeatureLedgerError("feature ledger event hash mismatch")
        event["event_sha256"] = stored_hash
        events.append(event)
        previous = stored_hash
    return events


def append_snapshot_artifact(
    artifact: dict[str, Any], path: str | Path = DEFAULT_LEDGER
) -> dict[str, Any]:
    """Append one DB snapshot artifact, suppress exact replays, retain revisions."""
    if artifact.get("feature_id") != FEATURE_ID:
        raise FeatureLedgerError("unexpected feature identity")
    required = (
        "last_dependency_date",
        "dependency_sha256",
        "feature_value",
        "database_snapshot_id",
        "feature_available_at",
        "implementation_sha256",
        "transform_sha256",
    )
    missing = [key for key in required if key not in artifact]
    if missing:
        raise FeatureLedgerError(f"snapshot artifact lacks fields: {missing}")
    dependencies = artifact.get("dependencies")
    if not isinstance(dependencies, list) or len(dependencies) != 21:
        raise FeatureLedgerError(
            "snapshot artifact must include exactly 21 dependency rows"
        )
    dates = [
        item.get("trade_date") if isinstance(item, dict) else None
        for item in dependencies
    ]
    if any(not isinstance(item, str) for item in dates):
        raise FeatureLedgerError(
            "dependency dates must be canonical ISO calendar dates"
        )
    try:
        parsed_dates = [date.fromisoformat(item) for item in dates]
    except ValueError as error:
        raise FeatureLedgerError(
            "dependency dates must be ISO calendar dates"
        ) from error
    if (
        any(
            parsed.isoformat() != original
            for parsed, original in zip(parsed_dates, dates, strict=True)
        )
        or parsed_dates != sorted(parsed_dates)
        or len(set(parsed_dates)) != len(parsed_dates)
    ):
        raise FeatureLedgerError(
            "dependency dates must be canonical, unique, and chronological"
        )
    if artifact["last_dependency_date"] != dates[-1]:
        raise FeatureLedgerError(
            "last dependency date does not match the final dependency row"
        )
    if _sha(dependencies) != artifact["dependency_sha256"]:
        raise FeatureLedgerError("dependency hash does not match dependency rows")
    try:
        feature_value = float(artifact["feature_value"])
        if not math.isfinite(feature_value) or feature_value < 0:
            raise FeatureLedgerError(
                "realized volatility feature value must be finite and nonnegative"
            )
    except (TypeError, ValueError) as error:
        if isinstance(error, FeatureLedgerError):
            raise
        raise FeatureLedgerError(
            "feature value must be finite nonnegative numeric data"
        ) from error
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output_existed = output.exists()
    descriptor = os.open(output, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        events = _read_and_validate(output)
        last_date = artifact["last_dependency_date"]
        if events:
            latest_date = max(event["last_dependency_date"] for event in events)
            if last_date < latest_date:
                raise FeatureLedgerError(
                    "snapshot artifact is older than the ledger watermark"
                )
            same_date = [
                event for event in events if event["last_dependency_date"] == last_date
            ]
            exact_replays = [
                event
                for event in same_date
                if event["dependency_sha256"] == artifact["dependency_sha256"]
                and event["snapshot_artifact"].get("implementation_sha256")
                == artifact["implementation_sha256"]
                and event["snapshot_artifact"].get("transform_sha256")
                == artifact["transform_sha256"]
                and event["snapshot_artifact"].get("feature_value")
                == artifact["feature_value"]
            ]
            if exact_replays:
                return {
                    "status": "IDEMPOTENT_REPLAY",
                    "last_dependency_date": last_date,
                    "dependency_sha256": artifact["dependency_sha256"],
                    "event_sha256": exact_replays[-1]["event_sha256"],
                }
            same_input = any(
                event["dependency_sha256"] == artifact["dependency_sha256"]
                for event in same_date
            )
            event_type = (
                (
                    "feature_recomputation_observed"
                    if same_input
                    else "snapshot_revision_observed"
                )
                if same_date
                else "snapshot_feature_appended"
            )
            prior_hashes = sorted({event["dependency_sha256"] for event in same_date})
        else:
            event_type = "snapshot_feature_appended"
            prior_hashes = []
        body = {
            "sequence": len(events) + 1,
            "previous_event_sha256": events[-1]["event_sha256"] if events else "0" * 64,
            "event_type": event_type,
            "feature_id": FEATURE_ID,
            "last_dependency_date": last_date,
            "dependency_sha256": artifact["dependency_sha256"],
            "prior_dependency_hashes_same_date": prior_hashes,
            "snapshot_artifact": artifact,
            "timing_scope": "snapshot_scoped_only; no historical vendor point-in-time claim",
        }
        body["event_sha256"] = _sha(body)
        encoded = (_canonical_bytes(body).decode("utf-8") + "\n").encode("utf-8")
        _write_all_append(descriptor, encoded)
        if not output_existed:
            _fsync_parent(output)
        return {
            "status": "REVISION_RECORDED" if prior_hashes else "FEATURE_APPENDED",
            "last_dependency_date": last_date,
            "dependency_sha256": artifact["dependency_sha256"],
            "event_sha256": body["event_sha256"],
        }
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def sync_snapshot_ledger(source: str | Path, destination: str | Path) -> dict[str, Any]:
    """Append a mounted operational ledger's verified suffix to research history."""
    source_path = Path(source)
    destination_path = Path(destination)
    if not source_path.exists():
        if destination_path.exists():
            existing = _read_and_validate(destination_path)
            if existing:
                raise FeatureLedgerError(
                    "operational feature ledger is missing while research history is nonempty"
                )
        return {"status": "NO_SOURCE_LEDGER", "copied_events": 0, "event_count": 0}
    if source_path.resolve() == destination_path.resolve():
        descriptor = os.open(source_path, os.O_RDONLY)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            events = _read_and_validate(source_path)
            return {
                "status": "IDEMPOTENT_SYNC",
                "copied_events": 0,
                "event_count": len(events),
                "head_event_sha256": events[-1]["event_sha256"] if events else None,
            }
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    destination_existed = destination_path.exists()
    source_fd = os.open(source_path, os.O_RDONLY)
    destination_fd = None
    try:
        fcntl.flock(source_fd, fcntl.LOCK_EX)
        source_lines = source_path.read_bytes().splitlines(keepends=True)
        source_events = _read_and_validate(source_path)
        destination_fd = os.open(
            destination_path, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600
        )
        fcntl.flock(destination_fd, fcntl.LOCK_EX)
        destination_events = _read_and_validate(destination_path)
        if len(destination_events) > len(source_events):
            raise FeatureLedgerError("operational ledger is behind the research ledger")
        for index, event in enumerate(destination_events):
            if event["event_sha256"] != source_events[index]["event_sha256"]:
                raise FeatureLedgerError(
                    "operational and research ledgers have diverged"
                )
        missing_lines = source_lines[len(destination_events) :]
        copied = len(missing_lines)
        if copied:
            original_size = os.fstat(destination_fd).st_size
            try:
                _write_all_append(destination_fd, b"".join(missing_lines))
            except BaseException:
                # _write_all_append rolls back the current payload; preserve any
                # earlier destination prefix and make that rollback durable.
                os.ftruncate(destination_fd, original_size)
                os.fsync(destination_fd)
                raise
            if not destination_existed:
                _fsync_parent(destination_path)
        return {
            "status": "LEDGER_SYNCED" if copied else "IDEMPOTENT_SYNC",
            "copied_events": copied,
            "event_count": len(source_events),
            "head_event_sha256": source_events[-1]["event_sha256"]
            if source_events
            else None,
        }
    finally:
        if destination_fd is not None:
            fcntl.flock(destination_fd, fcntl.LOCK_UN)
            os.close(destination_fd)
        fcntl.flock(source_fd, fcntl.LOCK_UN)
        os.close(source_fd)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Append a DB-backed XAUUSD snapshot feature"
    )
    parser.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    args = parser.parse_args()
    artifact = build_live_snapshot_feature()
    print(
        json.dumps(
            append_snapshot_artifact(artifact, args.ledger),
            sort_keys=True,
            allow_nan=False,
        )
    )


def sync_main() -> None:
    parser = argparse.ArgumentParser(
        description="Sync a verified Airflow ledger into research history"
    )
    parser.add_argument(
        "--source",
        default=(
            "logs/research/features/ledgers/xauusd_snapshot_realized_volatility_20.jsonl"
        ),
    )
    parser.add_argument("--destination", default=str(DEFAULT_LEDGER))
    args = parser.parse_args()
    print(
        json.dumps(
            sync_snapshot_ledger(args.source, args.destination),
            sort_keys=True,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
