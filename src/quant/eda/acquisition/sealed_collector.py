"""Content addressed raw archive for the existing sealed forward collector.

This wrapper persists the exact response bytes before delegating normalized bar
metadata to :mod:`quant.eda.forward`. It never parses labels or computes targets.
An orphan raw object after a crash is harmless and content-addressed; only a
forward batch manifest makes rows part of the sealed collection.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import pandas as pd

from quant.eda.forward import append_forward_batch, verify_precommit_protocol


class SealedCollectorConflict(ValueError):
    """The proposed capture conflicts with immutable prior collection state."""


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _strict_utc_series(values: pd.Series, field: str) -> pd.Series:
    parsed: list[pd.Timestamp] = []
    for value in values:
        stamp = pd.Timestamp(value)
        if pd.isna(stamp) or stamp.tzinfo is None or stamp.utcoffset() is None:
            raise ValueError(f"{field} must contain explicit timezone-aware timestamps")
        parsed.append(stamp.tz_convert("UTC"))
    return pd.Series(parsed, index=values.index)


def _archive_raw(root: Path, payload: bytes, digest: str) -> Path:
    """Write an immutable object atomically, validating existing content."""
    raw_root = root / "raw" / "sha256" / digest[:2]
    raw_root.mkdir(parents=True, exist_ok=True)
    destination = raw_root / f"{digest}.bin"
    if destination.exists():
        if _sha256(destination.read_bytes()) != digest:
            raise SealedCollectorConflict("content-addressed raw object is corrupt")
        return destination
    fd, temporary = tempfile.mkstemp(prefix=".pending-raw-", dir=raw_root)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, destination)
        except FileExistsError:
            if _sha256(destination.read_bytes()) != digest:
                raise SealedCollectorConflict("content-addressed raw object conflicts")
        return destination
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def _check_collection_ingestion_order(root: Path, proposed: pd.Series) -> None:
    """Compare new receipt clocks with metadata from prior immutable batches."""
    prior_latest: pd.Timestamp | None = None
    for manifest_path in sorted(root.glob("batch-*/manifest.json")):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        bars_path = manifest_path.parent / "bars.csv"
        if not bars_path.is_file() or _sha256(bars_path.read_bytes()) != manifest.get(
            "bars_sha256"
        ):
            raise SealedCollectorConflict(
                f"prior batch integrity failed: {manifest_path.parent.name}"
            )
        prior = pd.read_csv(bars_path, usecols=["ingested_at"])
        prior_clocks = _strict_utc_series(prior["ingested_at"], "prior ingested_at")
        if not prior_clocks.is_monotonic_increasing or prior_clocks.duplicated().any():
            raise SealedCollectorConflict(
                "prior ingestion clocks are not strictly monotonic"
            )
        latest = prior_clocks.max()
        prior_latest = latest if prior_latest is None else max(prior_latest, latest)
    if prior_latest is not None and proposed.iloc[0] <= prior_latest:
        raise SealedCollectorConflict(
            "ingested_at must append strictly after prior batches"
        )


def collect_sealed_batch(
    collection_root: str | Path,
    records: pd.DataFrame,
    protocol: dict[str, Any],
    *,
    raw_response: bytes,
    captured_at: Any,
) -> dict[str, Any]:
    """Archive exact raw bytes, then append metadata through frozen protocol.

    Ingestion timestamps must be strictly increasing within the batch. Existing
    forward lifecycle enforces post-precommit time, append-only bar starts,
    crash-safe staging rename, and status-only ordinary inspection. Corrections
    are rejected by bar key; this collector never overwrites them.
    """
    verify_precommit_protocol(protocol)
    if not isinstance(raw_response, bytes) or not raw_response:
        raise ValueError("raw_response must be nonempty exact source response bytes")
    if "ingested_at" not in records.columns or records.empty:
        raise ValueError("records require nonempty ingested_at observations")
    ingested = _strict_utc_series(records["ingested_at"], "ingested_at")
    if not ingested.is_monotonic_increasing or ingested.duplicated().any():
        raise SealedCollectorConflict(
            "ingested_at observations must be strictly increasing"
        )
    digest = _sha256(raw_response)
    root = Path(collection_root)
    root.mkdir(parents=True, exist_ok=True)
    _check_collection_ingestion_order(root, ingested)
    raw_path = _archive_raw(root, raw_response, digest)
    try:
        result = append_forward_batch(
            root, records, protocol, raw_response_sha256=digest, captured_at=captured_at
        )
    except Exception:
        # The raw object is deliberately retained as an unreferenced immutable
        # capture for crash/retry audit. It is not visible as a sealed batch.
        raise
    return {
        "status": "SEALED_UNSCORED",
        "raw_object": str(raw_path.relative_to(root)),
        "raw_response_sha256": digest,
        "batch_directory": result["batch_directory"],
        "protocol_sha256": protocol["protocol_sha256"],
        "performance_visibility": "PROHIBITED_UNTIL_ONE_TIME_UNSEAL",
        "correction_policy": "REJECT_EXISTING_BAR_KEY; require a new governed protocol for corrections",
    }
