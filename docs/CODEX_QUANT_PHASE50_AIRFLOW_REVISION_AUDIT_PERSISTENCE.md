# Phase 50 — Persist Airflow Volume Revision Evidence (2026-11-12)

## Decision

`PERSISTENT_AUDIT_PATH_CONFIGURED; WAITING_FOR_NORMAL_PIPELINE_RUN`. The prior Phase49 loader fix wrote its default audit file under the repository's `research/` directory. The live Airflow containers do not mount that directory, so a future run would create the file in a container-local filesystem layer. I changed the warehouse task to direct revision events to a writable directory inside the host-mounted Airflow logs volume.

## Live Docker evidence

Read-only inspection confirmed the relevant containers are running. The scheduler mounts host `/Users/taechin_kittikraisak/Documents/GitHub/quant/logs` at `/opt/airflow/logs`; its `src/` mount exposes the current loader and DAG files. It has no `/opt/quant/research` mount. The selected directory `/opt/airflow/logs/research/prospective` was created on the mounted host path and verified writable from the scheduler container. Therefore the audit file resolves on the host as:

`/Users/taechin_kittikraisak/Documents/GitHub/quant/logs/research/prospective/market_volume_revision_audit.jsonl`

A read-only query of Airflow's metadata database found latest `quant_data_pipeline` scheduled run `scheduled__2026-11-11T23:00:00+00:00` failed after three warehouse-load attempts; the last successful run was `scheduled__2026-11-07T23:00:00+00:00`. Mounted task logs show XAGUSD 2026-11-05 conflicts with changed field `volume`. Warehouse snapshot remains `783:783:`; latest XAUUSD trade date is 2026-11-05.

## Change

The `load_warehouse` BashOperator now passes `MARKET_VOLUME_REVISION_AUDIT_PATH=/opt/airflow/logs/research/prospective/market_volume_revision_audit.jsonl` with `append_env=True`. The mounted logs volume survives normal task/container replacement and is visible on the host. It is gitignored operational storage, so host cleanup, log retention, or host loss can still remove the audit; it is not a backup or versioned archive. The loader still preserves original stored volume values, records incoming revision observations as not committed at audit time, and appends unrelated new market keys only as part of the normal transaction.

## Verification and limits

- `docker inspect` confirms the host-to-container mount; an in-container check confirms the destination directory is writable.
- `python -m py_compile dags/quant_data_pipeline.py src/quant/data/pipeline/db_loader.py` passed.
- Independent read-only review confirmed the setting, LocalExecutor mount, locked append, and `fsync` path. It recommends archiving/copying the JSONL outside `logs/` if it must outlive log retention.
- No Airflow task was triggered. Thus the new environment value has not yet been observed in a task process, and no audit event has been generated. The next scheduled run must verify that behavior.
- No PostgreSQL write, provider call, synthetic market observation, target, model fit, or score occurred.
- Phase49 protocol v5 remains unchanged and waiting: latest eligible market date is absent, 0 prospective forecasts, 0 mature targets, scores disabled until 252.

## Next action

On the next normal internal pipeline run, inspect the load task's environment/logs and check the host audit file. Confirm that volume-only revisions are recorded in the mounted audit path, existing stored values are retained, and new market keys commit successfully. Then rerun the prospective `observe` command; only a new quality-valid XAUUSD date strictly after 2026-11-12 can start a prospective forecast.

## Artifacts

- `dags/quant_data_pipeline.py`
- `src/quant/data/pipeline/db_loader.py`
- `docs/CODEX_QUANT_PHASE49_PROSPECTIVE_VOLUME_PROTOCOL.md`
- `research/prospective/volume_shock_protocol_v5.json`
