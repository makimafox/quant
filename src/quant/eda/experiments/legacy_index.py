"""Read-only legacy artifact index; never migrates or mutates historical outputs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable


def build_legacy_index(
    root: str | Path,
    relative_paths: Iterable[str],
    *,
    quarantined_paths: Iterable[str] = (),
    expected_hashes: dict[str, dict[str, object]] | None = None,
    quarantine_reasons: dict[str, str] | None = None,
) -> dict[str, object]:
    """Hash selected files and expose only metadata/classification, never metric values."""
    root = Path(root).resolve()
    quarantine = set(quarantined_paths)
    expected_hashes = expected_hashes or {}
    quarantine_reasons = quarantine_reasons or {}
    entries = []
    for relative in sorted(set(relative_paths)):
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            entries.append(
                {"path": relative, "status": "MISSING", "classification": "UNVERIFIED"}
            )
            continue
        raw = path.read_bytes()
        expected = expected_hashes.get(relative)
        hash_matches = (
            isinstance(expected, dict)
            and expected.get("sha256") == hashlib.sha256(raw).hexdigest()
            and expected.get("bytes", expected.get("size_bytes")) == len(raw)
        )
        manifest_status = (
            "NOT_LISTED_OR_NO_MANIFEST"
            if expected is None
            else "MATCH"
            if hash_matches
            else "MISMATCH"
        )
        source_status = "UNVERIFIED"
        if relative in quarantine:
            source_status = (
                "QUARANTINED_HASH_MATCH"
                if hash_matches
                else "QUARANTINED_HASH_UNVERIFIED"
            )
        else:
            try:
                parsed = json.loads(raw)
                declared = parsed.get("classification") or parsed.get(
                    "research_classification"
                )
                if declared in {
                    "SYNTHETIC_TEST",
                    "SYNTHETIC_SOFTWARE_TEST",
                    "EXPLORATORY_DEVELOPMENT",
                    "UNVERIFIED_EXPLORATORY_REAL",
                    "INDEPENDENT_VALIDATION",
                    "PROSPECTIVE",
                }:
                    source_status = declared
            except (UnicodeDecodeError, json.JSONDecodeError, AttributeError):
                pass
        entries.append(
            {
                "path": relative,
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "status": "PRESENT_HASHED",
                "classification": source_status,
                "historical_manifest_status": manifest_status,
                "quarantined": relative in quarantine,
                "quarantine_reason": quarantine_reasons.get(relative),
                "content_values_imported": False,
                "mutated": False,
            }
        )
    return {
        "schema_version": "1.0.0",
        "mode": "READ_ONLY_METADATA_INDEX",
        "entries": entries,
        "warning": "File hashes establish byte identity only; classifications are copied labels, not upgraded evidence.",
    }
