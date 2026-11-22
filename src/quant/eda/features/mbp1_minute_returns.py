"""Source-neutral MBP-1 canonical-row adapter for paired minute returns.

This module accepts already decoded and common-clock-adjusted rows only. It
does not parse provider files or certify clock, contract, session, or quote-age
policy. Those validations must be supplied explicitly by the caller.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from quant.eda.features.intraday_cojump import intraday_cojump_feature


NS_PER_MINUTE = 60_000_000_000


@dataclass(frozen=True)
class PairedMinuteReturns:
    """Exact-grid valid paired returns and the feature computed from them."""

    interval_end_ns: np.ndarray
    gc_returns: np.ndarray
    vx_returns: np.ndarray
    valid_paired_mask: np.ndarray
    diagnostics: Mapping[str, object]
    feature: Mapping[str, float | int]


def _integer(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _validated_flag(value: object, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an explicit boolean validation result")
    if not bool(value):
        raise ValueError(f"{name} must be true before adapting observations")
    return True


def _validate_rows(
    rows: Sequence[Mapping[str, object]], stream: str
) -> list[tuple[int, int, float, float, bool]]:
    normalized = []
    for row_num, row in enumerate(rows):
        try:
            ts = _integer(row["ts_recv_ns"], "ts_recv_ns")
            seq = _integer(row["sequence"], "sequence")
            updated = row["quote_state_updated"]
            if not isinstance(updated, (bool, np.bool_)):
                raise ValueError("quote_state_updated must be an explicit boolean")
            bid, ask = float(row["bid_px"]), float(row["ask_px"])
        except (KeyError, TypeError) as exc:
            raise ValueError(
                f"{stream} row {row_num} is missing a canonical field"
            ) from exc
        if updated and (
            not np.isfinite(bid)
            or not np.isfinite(ask)
            or bid <= 0
            or ask <= 0
            or ask < bid
        ):
            raise ValueError(
                f"{stream} row {row_num} has an invalid quote-state update"
            )
        normalized.append((ts, seq, bid, ask, bool(updated)))
    if not normalized:
        raise ValueError(f"{stream} rows must not be empty")
    keys = [(row[0], row[1]) for row in normalized]
    if any(keys[i] >= keys[i + 1] for i in range(len(keys) - 1)):
        raise ValueError(
            f"{stream} canonical rows must be strictly ordered by (ts_recv_ns, sequence)"
        )
    return normalized


def _sample_boundary(
    rows: list[tuple[int, int, float, float, bool]],
    boundaries: np.ndarray,
    max_quote_age_ns: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mid = np.full(boundaries.size, np.nan, dtype=float)
    quote_ts = np.full(boundaries.size, -1, dtype=np.int64)
    quote_age = np.full(boundaries.size, -1, dtype=np.int64)
    cursor = 0
    state_mid: float | None = None
    last_quote_ts: int | None = None
    for i, boundary in enumerate(boundaries):
        # Inclusive boundary: process only rows with adjusted ts_recv_ns <= b.
        while cursor < len(rows) and rows[cursor][0] <= int(boundary):
            ts, _seq, bid, ask, quote_updated = rows[cursor]
            if quote_updated:
                state_mid = (bid + ask) / 2.0
                last_quote_ts = ts
            # Trade-only records deliberately do not refresh last_quote_ts.
            cursor += 1
        if state_mid is not None and last_quote_ts is not None:
            age = int(boundary) - last_quote_ts
            quote_ts[i] = last_quote_ts
            quote_age[i] = age
            if 0 <= age <= max_quote_age_ns:
                mid[i] = state_mid
    return mid, quote_ts, quote_age


def mbp1_to_paired_minute_returns(
    gc_rows: Sequence[Mapping[str, object]],
    vx_rows: Sequence[Mapping[str, object]],
    boundary_ns: Sequence[int],
    *,
    clock_alignment_validated: bool,
    gc_contract_session_validated: bool,
    vx_contract_session_validated: bool,
    max_quote_age_ns: int,
    min_coverage: float,
) -> PairedMinuteReturns:
    """Sample quote state at exact common-grid boundaries and form returns.

    The caller must provide rows with common-grid-adjusted ``ts_recv_ns`` and
    independently validate cross-feed clock alignment and each contract/session
    mapping. All validation flags and the age limit are mandatory; numeric row
    values never imply that those upstream checks passed.

    Quote state at boundary ``b`` uses the latest quote-state update with
    ``ts_recv_ns <= b``. A trade-only record can carry prices but cannot reset
    quote age. Return interval ``i`` exists only when both adjacent boundary
    samples are valid for both streams; invalid/missing boundaries are never
    bridged. Return arrays retain chronological order over the exact-grid
    intersection, and diagnostics report interval indices for reconstruction.
    """
    clock_ok = _validated_flag(clock_alignment_validated, "clock_alignment_validated")
    gc_ok = _validated_flag(
        gc_contract_session_validated, "gc_contract_session_validated"
    )
    vx_ok = _validated_flag(
        vx_contract_session_validated, "vx_contract_session_validated"
    )
    max_age = _integer(max_quote_age_ns, "max_quote_age_ns")
    if max_age <= 0:
        raise ValueError("max_quote_age_ns must be positive")
    if not np.isfinite(min_coverage) or not (0 < min_coverage <= 1):
        raise ValueError("min_coverage must be finite and in (0, 1]")

    boundaries = np.asarray(boundary_ns, dtype=object)
    if boundaries.ndim != 1 or boundaries.size < 2:
        raise ValueError(
            "boundary_ns must contain at least two exact minute boundaries"
        )
    boundary_values = [_integer(v, "boundary_ns element") for v in boundaries.tolist()]
    b = np.asarray(boundary_values, dtype=np.int64)
    if np.any(np.diff(b) != NS_PER_MINUTE):
        raise ValueError(
            "boundary_ns must be strictly increasing exact one-minute boundaries"
        )

    gc = _validate_rows(gc_rows, "GC")
    vx = _validate_rows(vx_rows, "VX")
    gc_mid, gc_quote_ts, gc_quote_age = _sample_boundary(gc, b, max_age)
    vx_mid, vx_quote_ts, vx_quote_age = _sample_boundary(vx, b, max_age)
    gc_boundary_valid = np.isfinite(gc_mid)
    vx_boundary_valid = np.isfinite(vx_mid)
    gc_return_valid = gc_boundary_valid[:-1] & gc_boundary_valid[1:]
    vx_return_valid = vx_boundary_valid[:-1] & vx_boundary_valid[1:]
    paired_mask = gc_return_valid & vx_return_valid
    gc_returns_all = np.full(b.size - 1, np.nan, dtype=float)
    vx_returns_all = np.full(b.size - 1, np.nan, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        gc_returns_all[gc_return_valid] = np.diff(np.log(gc_mid))[gc_return_valid]
        vx_returns_all[vx_return_valid] = np.diff(np.log(vx_mid))[vx_return_valid]
    paired_mask &= np.isfinite(gc_returns_all) & np.isfinite(vx_returns_all)

    gc_returns = gc_returns_all[paired_mask]
    vx_returns = vx_returns_all[paired_mask]
    expected_bins = int(b.size - 1)
    valid_count = int(np.count_nonzero(paired_mask))
    coverage = valid_count / expected_bins
    diagnostics: dict[str, object] = {
        "expected_return_bins": expected_bins,
        "valid_gc_boundary_samples": int(np.count_nonzero(gc_boundary_valid)),
        "valid_vx_boundary_samples": int(np.count_nonzero(vx_boundary_valid)),
        "valid_gc_returns": int(np.count_nonzero(gc_return_valid)),
        "valid_vx_returns": int(np.count_nonzero(vx_return_valid)),
        "valid_paired_returns": valid_count,
        "coverage": float(coverage),
        "valid_interval_indices": np.flatnonzero(paired_mask).astype(int).tolist(),
        "gc_quote_state_ts_ns_at_boundaries": gc_quote_ts.astype(object).tolist(),
        "vx_quote_state_ts_ns_at_boundaries": vx_quote_ts.astype(object).tolist(),
        "gc_quote_age_ns_at_boundaries": gc_quote_age.astype(object).tolist(),
        "vx_quote_age_ns_at_boundaries": vx_quote_age.astype(object).tolist(),
        "invalid_gc_boundary_indices": np.flatnonzero(~gc_boundary_valid)
        .astype(int)
        .tolist(),
        "invalid_vx_boundary_indices": np.flatnonzero(~vx_boundary_valid)
        .astype(int)
        .tolist(),
        "stale_gc_boundary_indices": np.flatnonzero(gc_quote_age > max_age)
        .astype(int)
        .tolist(),
        "stale_vx_boundary_indices": np.flatnonzero(vx_quote_age > max_age)
        .astype(int)
        .tolist(),
        "max_quote_age_ns": max_age,
    }
    if coverage < min_coverage:
        raise ValueError(
            f"paired return coverage {coverage:.6f} is below required {min_coverage:.6f}; diagnostics={diagnostics}"
        )
    feature = intraday_cojump_feature(
        gc_returns,
        vx_returns,
        expected_bins=expected_bins,
        clock_validated=clock_ok,
        contract_session_validated=(gc_ok and vx_ok),
        quote_age_validated=True,
        min_coverage=min_coverage,
    )
    return PairedMinuteReturns(
        interval_end_ns=b[1:][paired_mask].copy(),
        gc_returns=gc_returns,
        vx_returns=vx_returns,
        valid_paired_mask=paired_mask,
        diagnostics=diagnostics,
        feature=feature,
    )
