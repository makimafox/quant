"""Small append-only ledger for prospective bar collection batches.

The ledger records evidence; it does not authenticate a vendor or infer missing
bar clocks. A batch is accepted only with explicit UTC bar keys and a source
identity. Replaying an identical batch is idempotent; changing an existing key
is a conflict requiring a separately governed revision workflow.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from quant.eda.provenance_contract import strict_utc_series


class LedgerConflict(ValueError):
    """Raised when a batch would rewrite an existing ledger record."""


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


class AppendOnlyBarLedger:
    """Append immutable source batches to a JSONL ledger."""

    REQUIRED = (
        "source_id",
        "instrument_id",
        "bar_start",
        "bar_end",
        "available_at",
        "ingested_at",
    )

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def append(
        self,
        bars: pd.DataFrame,
        *,
        evidence_reference: str,
        expected_interval: str | pd.Timedelta | None = None,
    ) -> dict[str, Any]:
        if not evidence_reference or not evidence_reference.strip():
            raise ValueError("evidence_reference is required")
        missing = [column for column in self.REQUIRED if column not in bars]
        if missing:
            raise ValueError(f"bars missing required acquisition fields: {missing}")
        if bars.empty:
            raise ValueError("cannot append an empty collection batch")

        records = bars.loc[:, self.REQUIRED].copy()
        for column in ("bar_start", "bar_end", "available_at", "ingested_at"):
            try:
                parsed = strict_utc_series(records[column], column)
            except ValueError as exc:
                raise ValueError(
                    f"{column} must contain valid timezone-aware timestamps"
                ) from exc
            if parsed.isna().any():
                raise ValueError(f"{column} must contain valid explicit timestamps")
            records[column] = parsed.map(lambda value: value.isoformat())
        if (
            pd.to_datetime(records["bar_start"]) >= pd.to_datetime(records["bar_end"])
        ).any():
            raise ValueError("bar_start must precede bar_end")
        if records[["source_id", "instrument_id"]].isna().any().any():
            raise ValueError("source_id and instrument_id must be present")
        if (
            records["source_id"].astype(str).nunique() != 1
            or records["instrument_id"].astype(str).nunique() != 1
        ):
            raise ValueError(
                "each append batch must contain one source and one instrument"
            )
        starts = pd.to_datetime(records["bar_start"], utc=True)
        if not starts.is_monotonic_increasing or starts.duplicated().any():
            raise LedgerConflict(
                "batch bars must be in strictly increasing chronological order"
            )
        interval: pd.Timedelta | None = None
        if expected_interval is not None:
            try:
                interval = pd.Timedelta(expected_interval)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "expected_interval must be a positive timedelta"
                ) from exc
            if interval <= pd.Timedelta(0):
                raise ValueError("expected_interval must be positive")

        row_records = records.to_dict(orient="records")
        keys = [
            (r["source_id"], r["instrument_id"], r["bar_start"]) for r in row_records
        ]
        if len(set(keys)) != len(keys):
            raise LedgerConflict(
                "batch contains duplicate source/instrument/bar_start keys"
            )
        existing = self._read()
        interval_text = str(interval) if interval is not None else None
        batch_payload = {
            "evidence_reference": evidence_reference.strip(),
            "bars": row_records,
            "expected_interval": interval_text,
        }
        batch_hash = _digest(batch_payload)
        if any(item.get("batch_sha256") == batch_hash for item in existing):
            return {
                "status": "IDEMPOTENT_REPLAY",
                "batch_sha256": batch_hash,
                "row_count": len(row_records),
                "evidence_reference": evidence_reference.strip(),
            }
        known = {tuple(key) for item in existing for key in item.get("bar_keys", [])}
        overlap = [key for key in keys if key in known]
        if overlap:
            raise LedgerConflict(
                f"batch would rewrite existing bar keys: {overlap[:3]}"
            )
        previous_starts = [
            pd.Timestamp(row["bar_start"])
            for item in existing
            for row in item.get("bars", [])
        ]
        prior_latest = max(previous_starts) if previous_starts else None
        if prior_latest is not None and starts.iloc[0] <= prior_latest:
            raise LedgerConflict("append would add an out-of-order historical bar")

        gaps: list[dict[str, Any]] = []
        if interval is not None:
            comparisons = []
            if prior_latest is not None:
                comparisons.append((prior_latest, starts.iloc[0]))
            comparisons.extend(zip(starts.iloc[:-1], starts.iloc[1:]))
            for previous, following in comparisons:
                delta = following - previous
                if delta != interval:
                    ratio = delta / interval
                    count = (
                        int(ratio) - 1
                        if ratio >= 1 and float(ratio).is_integer()
                        else None
                    )
                    gaps.append(
                        {
                            "previous_bar_start": previous.isoformat(),
                            "next_bar_start": following.isoformat(),
                            "observed_step": str(delta),
                            "expected_interval": str(interval),
                            "missing_intervals": count,
                            "kind": "MISSING_INTERVALS" if count else "IRREGULAR_STEP",
                        }
                    )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "schema_version": "1.0.0",
            "batch_sha256": batch_hash,
            "evidence_reference": evidence_reference.strip(),
            "row_count": len(row_records),
            "bar_keys": [list(key) for key in keys],
            "bars": row_records,
            "expected_interval": str(interval) if interval is not None else None,
            "gap_status": "NOT_CHECKED"
            if interval is None
            else "GAPS_DETECTED"
            if gaps
            else "NO_GAPS",
            "gaps": gaps,
            "identity_status": "UNVERIFIED",
            "pit_status": "BLOCKED",
            "warning": "Ledger integrity does not authenticate source identity or clock semantics.",
        }
        entry["record_sha256"] = _digest(entry)
        line = _canonical(entry) + "\n"
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(line)
            stream.flush()
        return {key: value for key, value in entry.items() if key != "bars"}

    def _read(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        entries: list[dict[str, Any]] = []
        for line_number, line in enumerate(
            self.path.read_text(encoding="utf-8").splitlines(), 1
        ):
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as exc:
                raise LedgerConflict(f"corrupt ledger line {line_number}") from exc
            payload = {
                "evidence_reference": entry.get("evidence_reference"),
                "bars": entry.get("bars"),
            }
            if "expected_interval" in entry:
                payload["expected_interval"] = entry.get("expected_interval")
            if _digest(payload) != entry.get("batch_sha256"):
                raise LedgerConflict(
                    f"ledger integrity check failed on line {line_number}"
                )
            record_sha = entry.get("record_sha256")
            if record_sha:
                record_body = {
                    key: value for key, value in entry.items() if key != "record_sha256"
                }
                if _digest(record_body) != record_sha:
                    raise LedgerConflict(
                        f"ledger record checksum failed on line {line_number}"
                    )
            entries.append(entry)
        return entries
