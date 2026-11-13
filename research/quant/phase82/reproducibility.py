"""SHA-256 helpers for Phase 82 manifests."""
from __future__ import annotations

import hashlib
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_entries(root: Path, entries: dict[str, dict[str, object]]) -> list[dict[str, object]]:
    """Verify each relative path's existence, byte count, and SHA-256."""
    results = []
    for relative, expected in sorted(entries.items()):
        path = root / relative
        if not path.is_file():
            results.append({"path": relative, "status": "MISSING"})
            continue
        actual_hash = sha256_file(path)
        actual_bytes = path.stat().st_size
        hash_ok = actual_hash == expected.get("sha256")
        bytes_ok = actual_bytes == expected.get("bytes")
        results.append({"path": relative, "status": "PASS" if hash_ok and bytes_ok else "MISMATCH",
                        "sha256_matches": hash_ok, "bytes_match": bytes_ok})
    return results
