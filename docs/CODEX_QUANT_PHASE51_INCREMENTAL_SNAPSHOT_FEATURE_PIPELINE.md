# Phase 51 — Incremental Tier 1 Snapshot Feature Pipeline (2026-11-12)

## Decision

`INCREMENTAL_PIPELINE_IMPLEMENTED; WAITING_FOR_NEXT_SUCCESSFUL_LOAD`. The Phase48 snapshot feature now has a hash-chained append-only ledger and is wired as the last Airflow task after successful warehouse publication. This advances feature engineering reproducibility; it does not establish historical vendor availability or predictive value.

## Implementation

- `quant-feature-snapshot-ledger` reads the latest 21 eligible XAUUSD rows inside a read-only repeatable-read PostgreSQL snapshot and records the existing RV20 feature with all source dependencies and snapshot/code hashes.
- The append-only ledger uses file locking, sequence numbers, predecessor hashes, and `fsync`. Exact replay is idempotent only when the last dependency date, recomputed dependency hash, implementation hash, transform hash, and feature value all match. A same-input implementation/transform change appends a recomputation event. An input change for the same last date is appended as `snapshot_revision_observed`; prior records are not rewritten. A stale snapshot older than the ledger watermark is rejected.
- Airflow task `append_snapshot_feature` runs after `load_warehouse` succeeds. It receives its path through an explicit environment variable and writes to `/opt/airflow/logs/research/features/ledgers/xauusd_snapshot_realized_volatility_20.jsonl` on the verified host-mounted logs volume. A failed warehouse publication prevents the feature task from running. If the database commit succeeds but feature append fails, a later run can retry; exact replay is idempotent.
- The research artifact ledger is `research/features/ledgers/xauusd_snapshot_realized_volatility_20.jsonl`. It was seeded from the live database snapshot. The Airflow-mounted ledger was seeded with the same bytes; current SHA-256 for both copies: `a11e5f86e1515404aefac0bd5c19375cb20c80afbb84ddead52785f6e1d1e01d`. Following future Airflow updates, synchronize the mounted copy back into the research artifact path and verify the hash chain. Independent review: `PASS_WITH_LIMITATIONS`; see `research/audits/phase51_independent_review.md`.

## Current database evidence

The current read-only observation still finds XAUUSD latest trade date 2026-11-05, database snapshot `783:783:`, and latest ingestion timestamp `2026-11-07T23:12:00.676808+00:00`. The first ledger event captures the computation of this current snapshot: trailing RV20 value `0.06711273645932263`, dependency hash `10186e13660005f0325e5268f3ed31ca014ffb6da39dd9fcc8fb86c1fd228f73`, event hash `893d976586aa8fac922b7658d1ff6bec8043d763da6b6478c3c4ad3c380c26da`. A second live CLI invocation returned `IDEMPOTENT_REPLAY` with the same event hash. This initial event records when the computation was performed on the existing rows; it does not claim historical feature availability.

The prospective H49 protocol remains separate: 0 forecasts, 0 targets, no model fit, and no score. `observe` waits for a quality-valid XAUUSD row strictly after 2026-11-12; evaluation waits for 252 mature prospective targets.

## Verification and limits

- Focused prospective/feature/loader/Airflow checks after independent-review fixes: 40 passed; 12 phase25 compatibility subtests passed.
- In-container checks confirmed both audit and feature-ledger directories are writable through the host-mounted logs volume. `docker inspect` identified the host mount as repository `logs/`. `python -m quant.eda.features.incremental_ledger --help` ran inside the live scheduler container without import warnings.
- No DAG task was triggered and no PostgreSQL write was made. The live Airflow scheduler lists `append_snapshot_feature` in the loaded DAG. It has not yet been exercised by a scheduled run.
- Test fixtures verify dependency hash/date integrity, append/replay/revision/recomputation/tamper behavior only. No scheduled Airflow run has exercised this path. Empirical feature content comes from the live internal Docker warehouse.
- Airflow's mounted ledger is operational log storage, gitignored and subject to host cleanup. Sync it back to the tracked research artifact and archive it outside `logs/` for long-term retention.

## Next action

Wait for the next normal pipeline run. Confirm a successful `load_warehouse` is followed by `append_snapshot_feature`, verify the event in the mounted ledger, and synchronize the ledger into `research/features/ledgers/`. Then rerun the H49 observe/mature/evaluate commands; only eligible post-cutoff internal rows can advance that protocol.

## Artifacts

- `src/quant/eda/features/incremental_ledger.py`
- `src/quant/eda/features/database_snapshot.py`
- `dags/quant_data_pipeline.py`
- `tests/eda/test_incremental_feature_ledger.py`
- `tests/test_airflow_pipeline.py`
- `research/features/ledgers/xauusd_snapshot_realized_volatility_20.jsonl`
- `research/prospective/volume_shock_protocol_v5.json`
