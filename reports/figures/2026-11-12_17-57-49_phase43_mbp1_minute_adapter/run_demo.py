"""Single deterministic synthetic plumbing demonstration; contract is not executed yet."""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from quant.eda.features.mbp1_minute_returns import NS_PER_MINUTE, mbp1_to_paired_minute_returns

OUT = Path(__file__).resolve().parent
SEED, INTERVALS = 4301, 80
NS_PER_SECOND = 1_000_000_000


def _event(ts: int, seq: int, mid: float, updated: bool) -> dict[str, object]:
    spread = mid * 0.00002
    return {"ts_recv_ns": ts, "sequence": seq, "bid_px": mid - spread / 2,
            "ask_px": mid + spread / 2, "quote_state_updated": updated}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    rng = np.random.default_rng(SEED)
    gc_ret = rng.normal(0.0, 0.00025, INTERVALS)
    vx_ret = rng.normal(0.0, 0.00025, INTERVALS)
    jump_bins = [11, 37, 61]
    gc_ret[jump_bins] += np.array([0.008, -0.009, 0.007])
    vx_ret[jump_bins] += np.array([0.007, -0.008, 0.006])
    gc_mid = 2000.0 * np.exp(np.r_[0.0, np.cumsum(gc_ret)])
    vx_mid = 20.0 * np.exp(np.r_[0.0, np.cumsum(vx_ret)])
    boundaries = np.arange(INTERVALS + 1, dtype=np.int64) * NS_PER_MINUTE
    gc_rows: list[dict[str, object]] = [_event(0, 0, float(gc_mid[0]), True)]
    vx_rows: list[dict[str, object]] = [_event(0, 0, float(vx_mid[0]), True)]
    for i in range(1, INTERVALS + 1):
        # A GC quote-update omission at boundary 25 deliberately makes that
        # exact boundary stale. Adjacent intervals are dropped, never bridged.
        quote_ts = int(boundaries[i] - 20 * NS_PER_SECOND)
        if i != 25:
            gc_rows.append(_event(quote_ts, 2 * i - 1, float(gc_mid[i]), True))
        vx_rows.append(_event(quote_ts, 2 * i - 1, float(vx_mid[i]), True))
        trade_ts = int(boundaries[i] - 10 * NS_PER_SECOND)
        gc_rows.append(_event(trade_ts, 2 * i, float(gc_mid[i]), False))
        vx_rows.append(_event(trade_ts, 2 * i, float(vx_mid[i]), False))

    # Persist the exact generated fixture before adapter execution or checks so
    # any subsequent failure can be independently replayed without regeneration.
    canonical_rows = [
        {"classification": "SYNTHETIC", "stream": stream, **row}
        for stream, rows in (("GC", gc_rows), ("VX", vx_rows))
        for row in rows
    ]
    boundary_rows = [{"classification": "SYNTHETIC", "boundary_index": int(i),
                      "boundary_ns": int(boundary)} for i, boundary in enumerate(boundaries)]
    _write_csv(OUT / "synthetic_canonical_events.csv", canonical_rows)
    _write_csv(OUT / "synthetic_minute_boundaries.csv", boundary_rows)

    result = mbp1_to_paired_minute_returns(
        gc_rows, vx_rows, boundaries,
        clock_alignment_validated=True,
        gc_contract_session_validated=True,
        vx_contract_session_validated=True,
        max_quote_age_ns=30 * NS_PER_SECOND,
        min_coverage=0.95,
    )
    diagnostics = dict(result.diagnostics)
    valid_indices = np.flatnonzero(result.valid_paired_mask).astype(int)
    invalid_indices = np.flatnonzero(~result.valid_paired_mask).astype(int).tolist()

    # Frozen adapter acceptance conditions, checked before emitting success.
    if diagnostics["stale_gc_boundary_indices"] != [25]:
        raise AssertionError(f"expected stale GC boundary [25], got {diagnostics['stale_gc_boundary_indices']}")
    if diagnostics["invalid_gc_boundary_indices"] != [25]:
        raise AssertionError(f"expected invalid GC boundary [25], got {diagnostics['invalid_gc_boundary_indices']}")
    if invalid_indices != [24, 25]:
        raise AssertionError(f"expected invalid paired intervals [24, 25], got {invalid_indices}")
    if diagnostics["valid_paired_returns"] != 78 or result.gc_returns.size != 78 or result.vx_returns.size != 78:
        raise AssertionError("expected exactly 78 paired returns out of 80")
    if not np.isclose(diagnostics["coverage"], 0.975, rtol=0, atol=0):
        raise AssertionError(f"expected coverage 0.975, got {diagnostics['coverage']}")
    if diagnostics["gc_quote_age_ns_at_boundaries"][24] != 20 * NS_PER_SECOND:
        raise AssertionError("trade-only record incorrectly reset GC quote age at boundary 24")
    if diagnostics["gc_quote_age_ns_at_boundaries"][25] != 80 * NS_PER_SECOND:
        raise AssertionError("expected stale GC quote age of 80 seconds at boundary 25")

    # Retained returns must match their own generated minute, not a bridged one.
    if not np.allclose(result.gc_returns, gc_ret[valid_indices], rtol=0, atol=1e-12):
        raise AssertionError("returned GC returns differ from generated exact-grid returns")
    if not np.allclose(result.vx_returns, vx_ret[valid_indices], rtol=0, atol=1e-12):
        raise AssertionError("returned VX returns differ from generated exact-grid returns")
    if not np.array_equal(result.interval_end_ns, boundaries[1:][valid_indices]):
        raise AssertionError("returned interval timestamps do not match retained exact-grid intervals")

    payload = {
        "classification": "SYNTHETIC_SOFTWARE_VALIDATION",
        "warning": "Synthetic-only adapter plumbing; not empirical or predictive evidence.",
        "seed": SEED,
        "feature": dict(result.feature),
        "returned_array_lengths": {"gc": int(result.gc_returns.size), "vx": int(result.vx_returns.size),
                                    "interval_end_ns": int(result.interval_end_ns.size)},
        "acceptance": {"stale_gc_boundary_indices": diagnostics["stale_gc_boundary_indices"],
                       "invalid_paired_interval_indices": invalid_indices,
                       "valid_paired_return_count": int(result.gc_returns.size),
                       "coverage": float(diagnostics["coverage"]),
                       "exact_grid_absolute_tolerance": 1e-12,
                       "exact_grid_relative_tolerance": 0.0,
                       "invariants_passed": True},
    }
    runtime = {"python": platform.python_version(), "numpy": np.__version__,
               "platform": platform.platform(), "utc": datetime.now(timezone.utc).isoformat()}
    result_path = OUT / "synthetic_result.json"
    diagnostics_path = OUT / "synthetic_diagnostics.json"
    runtime_path = OUT / "synthetic_runtime.json"
    result_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    diagnostics_path.write_text(json.dumps(diagnostics, indent=2, sort_keys=True) + "\n")
    runtime_path.write_text(json.dumps(runtime, indent=2, sort_keys=True) + "\n")

    hashed_paths = [OUT / "contract.json", Path(__file__),
                    ROOT / "src/quant/eda/features/mbp1_minute_returns.py",
                    ROOT / "src/quant/eda/features/intraday_cojump.py",
                    OUT / "synthetic_canonical_events.csv", OUT / "synthetic_minute_boundaries.csv",
                    result_path, diagnostics_path, runtime_path]
    manifest = {
        "classification": "SYNTHETIC_SOFTWARE_VALIDATION",
        "warning": "Synthetic only; not empirical or predictive evidence.",
        "execution_count": 1,
        "files": {p.relative_to(ROOT).as_posix(): {"sha256": _sha256(p), "bytes": p.stat().st_size}
                  for p in sorted(hashed_paths)},
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        failure = {
            "classification": "SYNTHETIC_SOFTWARE_VALIDATION",
            "status": "FAILED",
            "exception_type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
            "contract_sha256": _sha256(OUT / "contract.json"),
            "script_sha256": _sha256(Path(__file__)),
            "replay_inputs": {
                name: {"sha256": _sha256(OUT / name), "bytes": (OUT / name).stat().st_size}
                for name in ("synthetic_canonical_events.csv", "synthetic_minute_boundaries.csv")
                if (OUT / name).exists()
            },
        }
        (OUT / "exact_failure.json").write_text(json.dumps(failure, indent=2, sort_keys=True) + "\n")
        raise
