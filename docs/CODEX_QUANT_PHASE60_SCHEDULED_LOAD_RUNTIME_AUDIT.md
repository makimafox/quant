# Phase 60 — Scheduled Load Runtime Audit (2026-11-12)

## Decision

`CURRENT_SCHEDULER_HAS_VOLUME_REVISION_POLICY; WAITING_FOR_NEXT_NORMAL_LOAD`. The latest scheduled run did not advance the warehouse or execute any of the newly added feature/prospective tasks. Its failure is consistent with running before the repository's current volume-only revision policy and expanded DAG were mounted. Current host and scheduler code match and expose the intended policy. A successful normal load has not yet verified the end-to-end path.

## Observed scheduled run

Read-only Airflow metadata inspection found the most recent DAG run:

- DAG/run: `quant_data_pipeline` / `scheduled__2026-11-11T23:00:00+00:00`
- Run state: `failed`; task `load_warehouse` failed after `ingest_raw`, `clean_data`, and `validate_with_spark` succeeded.
- Error from its existing task log: `market history conflict for key XAGUSD 2026-11-05; correction policy is not enabled; changed fields: ['volume']`.
- Later tasks `append_snapshot_feature`, `prospective_volume_observe`, `prospective_volume_mature`, and `prospective_volume_evaluate` were not present in that run's task states.
- The last successful warehouse run remains `scheduled__2026-11-07T23:00:00+00:00`.

The failure log timestamp is `2026-11-12T09:51:25Z` (16:51 Bangkok). The current mounted loader file modification time is 19:36 Bangkok and the DAG file modification time is 20:41 Bangkok, both after the failure. This chronology explains why that run cannot verify the updated policy.

## Current scheduler contents

The scheduler's `/opt/quant/src/quant/data/pipeline/db_loader.py` SHA-256 exactly matches the current host file: `62ac5e1a56f50352ac28f1a3ab483ce1ddcb02fc8f4c85074da0c463665daec0`. The scheduler's `/opt/airflow/dags/quant_data_pipeline.py` SHA-256 matches the host DAG: `4750d57e7f99e11a279fd32ddd3703314e70052ef797ac3033a8dd084b205ae4`.

Current `WarehouseLoader.load_all()` passes `allow_volume_revisions=True` and a revision-event list to `_reconcile_market_history()`. For a volume-only conflict it retains the committed historical value, records the incoming revision to the configured append-only audit path, and continues with new keys. The scheduler's loaded task list contains all eight current tasks:

`ingest_raw -> clean_data -> validate_with_spark -> load_warehouse -> append_snapshot_feature -> prospective_volume_observe -> prospective_volume_mature -> prospective_volume_evaluate`

The rendered current `load_warehouse` command is `python -m quant.data.pipeline.db_loader --load-all`; it supplies `MARKET_VOLUME_REVISION_AUDIT_PATH` on the mounted Airflow logs volume. The CLI does not expose a separate opt-in flag because the current `load_all()` path enables the narrowly scoped policy internally. Scheduler-container source inspection confirmed the same setting is loaded.

## Next normal schedule

At the latest independent review (`2026-11-12T14:11:00Z`), Airflow reported the next execution as `2026-11-12T23:00:00Z`. That schedule had not yet occurred, so the current loader path has not been exercised by a new run.

## Research consequence

The live database snapshot and current XAUUSD end date are not refreshed in this phase. No feature append, H49 observation, target maturity, model fit, or evaluation has occurred through the failed run. Phase 58's `BLOCKED_SOURCE_RIGHTS` result remains authoritative for H49, independent of future ingestion success. The next safe operational observation is the next ordinary scheduled run; do not trigger a manual run to test the changed pipeline. After a successful normal run, verify its task states, inspect the volume-revision audit event if one was recorded, synchronize operational feature/prospective ledgers if present, and only then assess whether fresh post-cutoff rows exist. H49 still must remain blocked until the required authorization evidence is present.

## Verification scope and limits

- Read-only commands: Airflow `dags list-runs`, `tasks states-for-dag-run`, `tasks list`, and `tasks render`; filesystem reads of the existing failed task log; scheduler-container import/source/hash inspection.
- The current loader and DAG bind mounts match host hashes. The previous failed run used an earlier file version by timestamp; no successful run has yet exercised the current implementation.
- No `quant_warehouse` query or write, DAG trigger, loader invocation, model use, or test run occurred. Airflow CLI read run/task metadata from its metadata service.
- The warehouse facts remain carried forward from Phase 56 (`783:783:`, XAUUSD through 2026-11-05); this phase makes no new empirical price claim.


## Independent review

The independent runtime review is [`phase60_scheduled_load_runtime_review.md`](../research/audits/phase60_scheduled_load_runtime_review.md), with decision `PASS_WITH_LIMITATIONS`. It confirms the last failed run, host/scheduler hashes, current task order, and that the next routine run was not yet due. It does not claim a successful post-change load or new warehouse data.

## Relationship to Phase 59

Phase 59 is the separate live database metadata audit recorded in [`CODEX_QUANT_PHASE59_INTERNAL_TIMESTAMP_METADATA.md`](CODEX_QUANT_PHASE59_INTERNAL_TIMESTAMP_METADATA.md). An independent database-quality reviewer re-executed its query at snapshot `783:783:` and matched all reported counts, date ranges, and ingestion-time aggregates; see [`phase59_timestamp_metadata_review.md`](../research/audits/phase59_timestamp_metadata_review.md). Phase 60 does not repeat that query or claim a new database snapshot; it records scheduler history, task states, mounted-code hashes, and the current rendered task command. Both phases leave H49 blocked.

## Independent review

Independent review: `PASS_WITH_LIMITATIONS`; current Airflow run history, failed-task diagnosis, task ordering, mounted hashes, and the fact that no successful post-change run exists were confirmed. See [`Phase60 review`](../research/audits/phase60_scheduled_load_runtime_review.md).
