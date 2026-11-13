# Phase 65 — Event-Driven Research Resumption (2026-11-12)

## Decision

`IMPLEMENTED_AWAITING_LIVE_VERIFICATION`. A two-minute Airflow DAG reconciles terminal scheduled ingestion runs against read-back publication snapshots. Offline engineering acceptance checks pass, and the watcher is succeeding live. The ordinary Nov 12 ingestion is still scheduled for 23:00 UTC; no post-baseline source event has been processed, so live publication and event handling remain unverified. H49 stays fail-closed.

## Existing infrastructure and changes

- `quant_data_pipeline` now ends with `verify_publication_snapshot` after `load_warehouse`. That task captures a reproducible aggregate snapshot and run-bound publication receipt in a repeatable-read, read-only PostgreSQL transaction.
- Redundant post-load Tier1/H49 tasks were removed from the ingestion DAG. The separate `quant_research_resumption` DAG uses the same Airflow deployment, runs every two minutes, reads actual terminal DAG and task states using the authenticated Airflow 3 public API, and processes only scheduled runs after its baseline time. It creates no separate orchestration service.
- Airflow 3 forbids direct metadata-database ORM access inside task workers, and its task environment deliberately replaces the metadata database URL so a CLI subprocess cannot bypass that boundary. Reconciliation now obtains a short-lived bearer token from the configured simple auth manager and reads run/task states from the public API. Two early watcher runs exposed these restrictions; later scheduled watcher runs, including `scheduled__2026-11-12T16:30:00+00:00`, completed successfully with zero import errors.
- The implementation is in `src/quant/eda/research_resumption.py`; DAG wiring is in `dags/quant_data_pipeline.py`.
- Reconciliation pages all scheduled source DAG runs, then filters using the actual completion timestamp relative to baseline. This includes a run with a prior-day logical date that finishes after the baseline. Failed runs, incomplete task terminal states, missing read-back receipts, duplicates, and successful no-change publications have separate outcomes.

## Snapshot and baseline

The snapshot query covers `market_prices`, `macro_indicators`, `cot_positioning`, and `quant_daily_features`. It records database and transaction identity, isolation/read-only status, per-source row counts and date bounds, source identity hashes, maximum observation dates, raw maximum source/ingestion timestamp labels, and server-computed row-content fingerprints. Source row values are not returned or persisted by the freshness query. Timestamp labels are not interpreted as provider publication or availability clocks.

The warehouse-wide content hash intentionally excludes task-specific input fingerprints, so adding a fingerprint does not create a false data-change event. For XAUUSD, the Tier1 dependency has its own server-side fingerprint over trade date, close, price status, and OHLC validity. Volume-only or ingestion-metadata changes therefore appear as source changes without causing an unnecessary Tier1 refresh. The existing immutable baseline was retained; after a fresh read-only Docker database snapshot reproduced its aggregate hash exactly, mutable watcher state was enriched with the XAUUSD feature-input fingerprint and the baseline hash was recorded alongside that upgrade.

At `2026-11-12T15:27:57Z`, initialization read the live Docker database `quant_warehouse` in a repeatable-read, read-only transaction. It observed snapshot `783:783:`, 12,706 market rows, 6,380 macro rows, 522 COT rows, and 2,068 daily-feature rows. All five market symbols and row counts/latest dates matched the Phase64 live recheck. The immutable Phase65 baseline and mutable process state are stored under Airflow’s host-mounted `logs/research/resumption/` directory. The Phase64 reference file is copied there byte-for-byte; its canonical JSON hash is stored in the baseline. `EDA_MISSION.md` is also copied there byte-for-byte so the task worker can recheck the existing owner attestation without creating or approving a new authorization artifact. The baseline is checksum-verified on every watcher cycle. Publication receipts include the aggregate query hash, implementation hash, and self-checksum.

Each successful ingestion run must have all five core task states successful and a valid run-ID-bound `PUBLISHED_AND_READ_BACK` receipt before it can change freshness state. Failed DAGs and partial loader failures are recorded without reading research targets. Missing receipts remain retryable with exponential delay.

## Change detection and task eligibility

- The comparison fingerprint excludes transaction IDs and observation-time metadata, so a new database transaction alone is not a data change.
- A matching content fingerprint records `NO_DATA_CHANGE`; it queues no feature or model work.
- A changed aggregate queues Tier1 only when its close/status input fingerprint changes and the existing owner academic-research attestation is verified; source identity changes require human review.
- An XAUUSD content change queues only the existing snapshot-scoped Tier1 feature when its stable source identity is unchanged and the exact owner academic-research attestation plus read-only scope is found in the byte-identical mounted `EDA_MISSION.md` reference. The evidence SHA and matching line numbers are recorded; vendor terms remain unverified. Before writing its operational ledger event, the dispatcher removes source close values and stores per-row close hashes instead. The derived feature output is not a model evaluation.
- H49 authorization is checked against its existing source/protocol manifest contract each watcher cycle. The current result is `BLOCKED_SOURCE_RIGHTS`; publication/bar-completion clocks and the 252-pair evaluation requirement are also unsatisfied. The watcher never creates or approves authorization and does not run H49 while those dependencies remain closed.
- A changed non-XAU source with no eligible registered task is recorded; it does not trigger a full research cycle.

## Persistence and recovery

`state.json` schema 1.2.0 stores the last reconciled and last processed run IDs, last verified snapshot, research eligibility, pending external dependencies, failed Airflow tasks, failed/recovered research attempts, completed tasks, retryable publication receipts, pending work, and resume decisions. Temporal and evaluation gates use explicit status values; missing or unknown values fail closed. The live state was migrated atomically; the immutable baseline checksum remains unchanged. Updates use a cross-process file lock, temporary-file replacement, file and directory `fsync`, and atomic rename.

Dispatch rechecks the owner-attestation file and current temporal/evaluation dependency gates at claim time. It claims work under the state lock with a unique lease token, preventing concurrent dispatchers from starting the same task. A crashed `RUNNING` claim can be reclaimed after lease expiry; the append-only feature ledger suppresses an exact replay if the process stopped after writing the artifact but before recording completion. Failed attempts remain in state and are marked recovered after a later successful retry.

## Verification

- Twenty-four isolated software-correctness tests passed in `tests/eda/test_research_resumption.py`. They cover new data, no change, failed ingestion, partial loader/read-back publication, missing or revoked authorization, temporal/evaluation gates including missing/unknown states, reconciliation filtering and ordering across the baseline date, duplicate events, schema migration, restart recovery, concurrent event processing and dispatch, missing receipt retry, process interruption after a durable ledger append, task retry/failure history, and lineage redaction. Fixtures are synthetic software fixtures only and are not empirical evidence.
- Four database snapshot feature tests and four Airflow DAG wiring tests passed. The Airflow tests assert the read-back publication task and separate two-minute resumption DAG.
- `py_compile` passed for the implementation, DAG, and relevant tests; `git diff --check` passed.
- Live Docker snapshot read passed: repeatable-read/read-only verified; Phase64 market aggregate match `true`; snapshot hash `51c177f042683da5104dedc8c15a118c908790b49b23610b45e9c46af27d6d5d`.
- Live scheduler DAG import errors: none. Both DAGs are unpaused. The scheduled watcher run `scheduled__2026-11-12T16:30:00+00:00` succeeded; authenticated API reconciliation found zero terminal source runs after baseline and queued zero work. Airflow reports the latest source run, `scheduled__2026-11-11T23:00:00+00:00`, failed at `load_warehouse` after three attempts; its actual terminal task states were ingest/clean/Spark success and loader failure. The live state now reports Tier1 eligible under the existing owner attestation and H49 blocked with three pending external dependencies.
- A read-only repeatable-read comparison of the live database with the last cleaned market snapshot found 22 incoming keys absent from the warehouse and 132 historical key conflicts: 130 VIX OHLC revisions and two metal volume revisions. The current loader is fail-closed for OHLC revisions and only has an explicit audited policy for volume revisions. This comparison made no database write; historical OHLC corrections need a separately approved correction policy before publication can proceed. The next normal ingestion will regenerate the cleaned snapshot, so this is a pre-run finding rather than a prediction of its exact contents.
- Independent code/spec audit findings were fixed: task permissions and explicit temporal/evaluation statuses are enforced at dispatch; missing and unrecognized gate states fail closed; partial read-back failure tasks are persisted; and prior-day logical-date runs completed after baseline are no longer missed. The offline regression tests cover each case. No source database write, target read, forecast, score, or manual DAG trigger occurred. The ordinary `2026-11-12T23:00:00Z` ingestion run remains the first live test of post-load publication capture and event dispatch.

## Operational checks

After the ordinary ingestion run reaches a terminal state:

1. Let `quant_research_resumption` run on its normal two-minute schedule; do not trigger either DAG manually.
2. Inspect `airflow dags list-runs quant_data_pipeline --output json` and `airflow tasks states-for-dag-run quant_data_pipeline <run-id> --output json`.
3. Check `logs/research/resumption/publications/` for that run’s receipt. If the source DAG failed or a required task is not successful, no freshness snapshot is accepted.
4. Inspect `logs/research/resumption/state.json`. Expect `NO_DATA_CHANGE` when the content fingerprint matches; otherwise inspect changed tables, task eligibility, authorization status, and pending work.
5. Confirm Tier1 operational ledger events contain hashed dependencies but no `close` or `close_float_hex` fields. H49 stays blocked until its manifest/evidence is reviewed and timing/evaluation gates become valid.

## Artifacts

- `src/quant/eda/research_resumption.py`
- `dags/quant_data_pipeline.py`
- `tests/eda/test_research_resumption.py`
- `logs/research/resumption/baseline.json`
- `logs/research/resumption/state.json`
- `logs/research/resumption/phase64_reference.json`
- `logs/research/resumption/EDA_MISSION.md` (byte-identical authorization source reference)
