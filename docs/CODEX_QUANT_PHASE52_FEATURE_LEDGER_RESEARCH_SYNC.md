# Phase 52 — Synchronize Airflow Feature History into Research (2026-11-12)

## Decision

`SYNC_COMMAND_IMPLEMENTED; CURRENT_COPIES_MATCH; WAITING_FOR_FUTURE_EVENTS`. The feature task writes to the host-mounted Airflow logs volume so it is visible to the running scheduler. A new host-side sync command now safely copies verified append-only events into the tracked research ledger without replacing or silently reconciling divergent histories.

## Synchronization contract

`quant-feature-snapshot-sync` reads the operational ledger under an exclusive file lock, verifies its sequence and hash chain, locks the research ledger, verifies its chain, and checks that the research ledger is an exact prefix of the operational ledger. It appends only the missing raw event lines and fsyncs the destination. It rejects unterminated records and rolls back partial writes to the original file length. It returns an idempotent no-op if both heads match (validating even when source and destination are the same path), and refuses when the operational history is behind or diverges from research history. It does not change PostgreSQL or the source operational ledger.

Default paths:

- Source: `logs/research/features/ledgers/xauusd_snapshot_realized_volatility_20.jsonl`
- Destination: `research/features/ledgers/xauusd_snapshot_realized_volatility_20.jsonl`

Run after a normal Airflow feature task:

```sh
uv run quant-feature-snapshot-sync
```

## Current evidence

The operational and tracked research ledgers each contain the same one event. Both have SHA-256 `a11e5f86e1515404aefac0bd5c19375cb20c80afbb84ddead52785f6e1d1e01d`; their head event is `893d976586aa8fac922b7658d1ff6bec8043d763da6b6478c3c4ad3c380c26da`. The live sync command returned `IDEMPOTENT_SYNC`, copied 0 events, count 1. The event records the current database snapshot's RV20 calculation and is not historical availability evidence.

The live Docker database is unchanged at snapshot `783:783:` with latest XAUUSD trade date 2026-11-05. Airflow's latest observed run remains failed on a historical volume-only conflict; no new operational ledger event has been produced. H49 remains at zero prospective forecasts/targets and no score.

## Verification and limits

- Focused prospective, feature ledger, Airflow, and loader suite after short-write and same-path validation: 46 passed; 12 Phase25 compatibility subtests passed.
- Tests verify new-suffix append, idempotent sync, divergence refusal, feature dependency checks, chain tamper detection, unterminated-record rejection, short-write rollback, and same-path integrity validation.
- A live sync command confirmed the current mounted and tracked copies are equal. No DAG was triggered and no PostgreSQL write occurred.
- The source ledger remains under gitignored host logs and can be removed by host cleanup. Sync after each successful task and retain a backup outside logs when durable history is required.
- Independent review: `PASS_WITH_LIMITATIONS`; see `research/audits/phase52_feature_ledger_sync_review.md`.

## Artifacts

- `src/quant/eda/features/incremental_ledger.py`
- `tests/eda/test_incremental_feature_ledger.py`
- `pyproject.toml` (`quant-feature-snapshot-sync`)
- `research/features/ledgers/xauusd_snapshot_realized_volatility_20.jsonl`
