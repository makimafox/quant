# Phase 43 MBP-1 minute adapter

**PRE-EXECUTION ONLY — SYNTHETIC SOFTWARE VALIDATION, NOT MARKET OR PREDICTIVE
EVIDENCE.** This package adapts canonical, already decoded rows to the co-jump
feature. It performs no provider parsing and does not verify real-source clock,
contract, session, or licensing claims.

The frozen `contract.json` specifies the sampling rules. In particular, a quote
update at timestamp `t` can contribute at boundary `b` only when `t <= b`, and
only `quote_state_updated=true` resets quote age. Each return needs valid quote
samples at both adjacent boundaries for both streams. Invalid boundaries are
not bridged.

The deterministic fixture includes trade-only records and one intentionally
stale GC boundary to demonstrate freshness handling and exact-grid exclusions.
The frozen acceptance conditions are: stale GC boundary `[25]`, invalid paired
intervals `[24, 25]`, exactly `78/80` valid paired returns (`0.975` coverage),
and every retained GC/VX value matches its generated return for that exact
minute within absolute tolerance `1e-12` and relative tolerance `0`. At boundary
24 the GC quote age must remain 20 seconds even though a later trade-only row is
present; at boundary 25 it must be 80 seconds and stale. The script checks these
conditions before writing success artifacts.

Immediately after fixture generation and before adapter execution or acceptance
checks, the script writes `synthetic_canonical_events.csv` and
`synthetic_minute_boundaries.csv`. These are round-trip-safe replay inputs, so a
later failure can be audited without regenerating the fixture.

It is not executed yet. After contract/code review, the single intended command
is:

```sh
.venv/bin/python reports/figures/2026-11-12_17-57-49_phase43_mbp1_minute_adapter/run_demo.py
```

On success the script writes `synthetic_result.json`,
`synthetic_diagnostics.json`, `synthetic_runtime.json`, and `manifest.json`.
The manifest contains SHA-256 and byte size for the contract, script, adapter,
co-jump feature, replay inputs, result, diagnostics, and runtime metadata. On
any exception after fixture persistence, `exact_failure.json` records the
exception, traceback, and replay-input hashes. Run once only; preserve any exact
failure and do not tune or retry.
