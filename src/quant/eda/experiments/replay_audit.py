"""Keyed numerical replay audit with durable, actionable divergence detail."""

from __future__ import annotations

import math
import os
from pathlib import Path
import traceback
from typing import Any

from .contracts import canonical_json


def compare_keyed_scores(
    expected: list[dict[str, Any]],
    actual: list[dict[str, Any]],
    *,
    key_columns: tuple[str, ...],
    score_column: str = "qlike",
    tolerance: float = 1e-12,
    scorer_digest: str,
    environment_fingerprint: str,
) -> dict[str, Any]:
    """Compare exact composite keys and record first divergence or a full pass."""
    if tolerance < 0 or len(scorer_digest) != 64 or len(environment_fingerprint) != 64:
        raise ValueError(
            "nonnegative tolerance and SHA-256 scorer/environment fingerprints are required"
        )

    def index(
        rows: list[dict[str, Any]], label: str
    ) -> dict[tuple[Any, ...], dict[str, Any]]:
        result = {}
        for row in rows:
            try:
                key = tuple(row[name] for name in key_columns)
            except KeyError as exc:
                raise ValueError(
                    f"{label} score row lacks key column {exc.args[0]}"
                ) from exc
            if key in result:
                raise ValueError(
                    f"{label} score rows contain duplicate composite key {key}"
                )
            if score_column not in row:
                raise ValueError(f"{label} score row lacks {score_column}")
            result[key] = row
        return result

    try:
        left, right = index(expected, "expected"), index(actual, "actual")
        missing = sorted(set(left) - set(right), key=repr)
        unexpected = sorted(set(right) - set(left), key=repr)
        if missing or unexpected:
            return {
                "status": "KEY_MISMATCH",
                "missing_keys": [list(k) for k in missing],
                "unexpected_keys": [list(k) for k in unexpected],
                "tolerance": tolerance,
                "scorer_digest": scorer_digest,
                "environment_fingerprint": environment_fingerprint,
            }
        for key in sorted(left, key=repr):
            exp, got = float(left[key][score_column]), float(right[key][score_column])
            if not math.isfinite(exp) or not math.isfinite(got):
                raise ValueError(
                    f"nonfinite score at key {key}: expected={exp}, actual={got}"
                )
            absolute = abs(exp - got)
            relative = absolute / max(abs(exp), abs(got), 1e-300)
            if absolute > tolerance:
                return {
                    "status": "DIVERGED",
                    "key": list(key),
                    "expected": exp,
                    "actual": got,
                    "absolute_error": absolute,
                    "relative_error": relative,
                    "tolerance": tolerance,
                    "scorer_digest": scorer_digest,
                    "environment_fingerprint": environment_fingerprint,
                    "exception_type": None,
                    "exception_message": None,
                    "traceback": None,
                }
        return {
            "status": "PASS",
            "row_count": len(left),
            "max_absolute_error": 0.0,
            "tolerance": tolerance,
            "scorer_digest": scorer_digest,
            "environment_fingerprint": environment_fingerprint,
        }
    except Exception as exc:
        return {
            "status": "ERROR",
            "exception_type": type(exc).__name__,
            "exception_message": str(exc),
            "traceback": traceback.format_exc(),
            "tolerance": tolerance,
            "scorer_digest": scorer_digest,
            "environment_fingerprint": environment_fingerprint,
        }


def write_replay_audit(path: str | Path, audit: dict[str, Any]) -> Path:
    """Persist a replay result once; never overwrite a prior divergence record."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = (canonical_json(audit) + "\n").encode("utf-8")
    fd = os.open(destination, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    return destination
