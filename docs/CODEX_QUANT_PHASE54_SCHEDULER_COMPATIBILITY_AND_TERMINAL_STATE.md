# Phase 54 — Scheduler Compatibility and Frozen Protocol Terminal State (2026-11-12)

## Decision

`SCHEDULER_READ_ONLY_PATH_VERIFIED; PROTOCOL_V7_FROZEN; WAITING_FOR_NEW_DATA`. A live scheduler-container smoke test uncovered a SQLAlchemy API mismatch that would have broken read-only snapshot completion. The H49 reader and Tier1 snapshot builder now commit their explicitly opened read-only transactions through a compatibility helper. H49 observe/mature now return a successful no-op after the frozen evaluation event exists, so future daily ETL runs do not fail after protocol completion. Protocol v7 was frozen before any eligible forecast or target.

## Runtime issue and fix

The Airflow scheduler has SQLAlchemy `1.4.54`; its legacy `Connection` class has no `.commit()` method. Before the fix, the H49 command queried successfully and then raised `AttributeError: 'Connection' object has no attribute 'commit'` while closing the read-only snapshot. The same direct-commit call existed in the Tier1 snapshot feature builder.

`quant.data.warehouse.commit_snapshot_transaction` now uses `Connection.commit()` when available and falls back to `exec_driver_sql("COMMIT")` on the legacy API. Unit tests cover both paths. This is transaction completion only; both callers explicitly begin `REPEATABLE READ READ ONLY` transactions.

## Protocol terminal behavior

After the single predeclared 252-label evaluation, the ledger contains `evaluation_complete`. Observe and mature now validate the ledger, return `EVALUATION_ALREADY_FROZEN` with `database_read=false` and `ledger_write=false`, and exit successfully. Evaluate returns the stored result. This preserves the no-tuning/no-post-evaluation-write rule without making later scheduled pipeline runs fail.

Protocol v7 supersedes v5/v6 before any prospective events. Internal protocol SHA-256: `f6c86c2f68b64b74b52cc25e0d716199fe6b21bfb7da9aa037ca5e02ac62d224`. Protocol file SHA-256: `f0461184899ae32ef1f0406c40e40e80e4bf7476311fdefc816b68a7e03ee717`. Tracked file: `research/prospective/volume_shock_protocol_v7.json`; mounted copy: `logs/research/prospective/volume_shock_protocol_v7.json`. Both are byte-identical. Operational event ledger: `logs/research/prospective/volume_shock_events_v7.jsonl`; it does not exist because no eligible observation has been committed.

## Live internal data and runtime evidence

The live warehouse remains snapshot `783:783:`, latest XAUUSD trade date 2026-11-05, latest XAUUSD ingestion `2026-11-07T23:12:00.676808+00:00`. From inside the live scheduler container, using the mounted v7 protocol, commands returned:

- `observe`: `WAITING_FOR_FRESH_INTERNAL_OBSERVATION`, origin 2026-11-05, eligible only after 2026-11-12.
- `mature`: `NO_PROSPECTIVE_FORECASTS`.
- `evaluate`: `WAITING_FOR_PROSPECTIVE_TARGETS`, 0/252, `scores_computed=false`.

No prospective event ledger was created. The same scheduler-container runtime executed the Tier1 feature CLI after the SQLAlchemy compatibility fix. The tracked snapshot artifact was refreshed from the same database rows at `2026-11-12T13:32:46.557881+00:00`; value remains `0.06711273645932263` and latest dependency date remains 2026-11-05. It appended `feature_recomputation_observed` for the same source dependencies/date, retaining value `0.06711273645932263`; this is a code-version recomputation, not a new data point. The sync command copied the new suffix to tracked research. Both Tier1 ledgers now have two events, head `8e8feb6c0880f476663db78daa78b278c3515a9287a3f0126ecfb247c78c12af`, and file SHA-256 `b6e98d6fbd5884f5d34e092fe3287c733fca6377be72861bb1ec34016597ef09`.

## Verification and limits

- Focused test suite: 51 passed; 12 Phase25 compatibility subtests passed.
- Live scheduler reports SQLAlchemy 1.4.54; H49 and Tier1 commands ran inside that container with the v7 protocol and current internal database.
- The Airflow DAG includes load -> feature append -> H49 observe -> mature -> evaluate. The DAG itself was not triggered; a successful scheduled run remains unverified.
- No PostgreSQL write, external provider access, synthetic empirical observation, target, model fit, or predictive score occurred.
- Independent review: `PASS_WITH_LIMITATIONS`; see `research/audits/phase54_scheduler_compatibility_review.md`.

## Exact next dependency

A quality-valid XAUUSD native row with trade date strictly after 2026-11-12, fetched after protocol creation and visible in a successful internal warehouse load, is required to create the first H49 forecast. A later next-native row is required to mature that target. Continue syncing mounted JSONL ledgers into `research/` after scheduled runs and archive them outside gitignored logs for retention.

## Artifacts

- `src/quant/data/warehouse.py`
- `src/quant/eda/features/database_snapshot.py`
- `src/quant/eda/prospective_features.py`
- `dags/quant_data_pipeline.py`
- `research/prospective/volume_shock_protocol_v7.json`
- `tests/test_warehouse_snapshot_transaction.py`
- `tests/eda/test_prospective_features.py`
