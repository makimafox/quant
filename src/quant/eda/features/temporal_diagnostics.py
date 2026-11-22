"""Small row-preserving descriptive diagnostics for serially dependent features."""

from __future__ import annotations

import numpy as np


def lag_correlation(values, lag: int) -> tuple[float | None, int]:
    """Pearson correlation at an exact row lag; missing rows are never bridged."""
    x = np.asarray(values, dtype=float)
    if lag < 1:
        raise ValueError("lag must be >= 1")
    if len(x) <= lag:
        return None, 0
    a, b = x[lag:], x[:-lag]
    valid = np.isfinite(a) & np.isfinite(b)
    a, b = a[valid], b[valid]
    n = len(a)
    if n < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None, n
    return float(np.corrcoef(a, b)[0, 1]), n


def nonoverlap_indices(length: int, window: int, offset: int = 0) -> np.ndarray:
    """Select trailing-window output indices whose input windows are disjoint.

    First eligible output index is W-1. Offsets 0..W-1 shift that alignment.
    Returned indices represent window endpoints and preserve original spacing.
    """
    if length < 0 or window < 1 or not 0 <= offset < window:
        raise ValueError("invalid length, window, or offset")
    first = window - 1 + offset
    if first >= length:
        return np.array([], dtype=int)
    return np.arange(first, length, window, dtype=int)


def first_difference(values) -> np.ndarray:
    """Adjacent-row differences, leaving warmup and missing-adjacency as NaN."""
    x = np.asarray(values, dtype=float)
    out = np.full(x.shape, np.nan, dtype=float)
    if x.ndim != 1:
        raise ValueError("values must be one-dimensional")
    if len(x) > 1:
        valid = np.isfinite(x[1:]) & np.isfinite(x[:-1])
        out[1:][valid] = x[1:][valid] - x[:-1][valid]
    return out


def relative_difference(values, denominator_floor: float = 0.0) -> np.ndarray:
    """Adjacent relative changes divided by abs(previous), masked near zero."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or denominator_floor < 0:
        raise ValueError("values must be 1D and denominator_floor nonnegative")
    out = np.full(x.shape, np.nan, dtype=float)
    if len(x) > 1:
        denom = np.abs(x[:-1])
        valid = np.isfinite(x[1:]) & np.isfinite(x[:-1]) & (denom > denominator_floor)
        out[1:][valid] = (x[1:][valid] - x[:-1][valid]) / denom[valid]
    return out


def sha256_file(path) -> str:
    """Return a file's SHA-256 digest for reproducibility manifests."""
    import hashlib
    from pathlib import Path

    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(path, expected: str) -> bool:
    """Verify a source/export digest; missing files and mismatches return False."""
    from pathlib import Path

    if not expected or not Path(path).is_file():
        return False
    return sha256_file(path) == expected


def next_export_basename(
    directory, basename: str, extensions=("png", "svg", "pdf")
) -> str:
    """Choose an unused export basename, preserving any existing format files."""
    from pathlib import Path

    folder = Path(directory)
    version = 1
    while True:
        candidate = basename if version == 1 else f"{basename}_v{version}"
        if not any((folder / f"{candidate}.{ext}").exists() for ext in extensions):
            return candidate
        version += 1


def window_overlap_count(window_length: int, endpoint_stride: int = 1) -> int:
    """Count shared observations between equal windows at a fixed endpoint stride."""
    if window_length < 1 or endpoint_stride < 1:
        raise ValueError("window_length and endpoint_stride must be >= 1")
    return max(0, window_length - endpoint_stride)
