# Phase 53 — Automate Prospective H49 Gates After Ingestion (2026-11-12)

## Decision

`PROSPECTIVE_GATES_WIRED; WAITING_FOR_NORMAL_SUCCESSFUL_LOAD`. A successful daily data pipeline now runs the frozen H49 observe, mature, and evaluate commands after warehouse publication and Tier1 snapshot-ledger append. These commands use the v5 frozen protocol and a hash-chained ledger stored in the host-mounted Airflow logs volume. No run was triggered in this phase.

## DAG flow

`ingest_raw -> clean_data -> validate_with_spark -> load_warehouse -> append_snapshot_feature -> prospective_volume_observe -> prospective_volume_mature -> prospective_volume_evaluate`

Airflow's default `all_success` dependency means no prospective command runs if ingestion, validation, warehouse publication, feature append, or an earlier prospective gate fails. Each H49 task uses the same explicit environment paths:

- Protocol: `/opt/airflow/logs/research/prospective/volume_shock_protocol_v5.json`
- Ledger: `/opt/airflow/logs/research/prospective/volume_shock_events_v5.jsonl`

The protocol file was copied from tracked research to the host-mounted logs path; both currently have SHA-256 `1f52017ec3a71e0c763d6f6c97f9d64eae2d4335a2cc1906fa43fecad28c0562`. The event ledger is created by observe only when an eligible origin exists. After successful runs, synchronize that operational ledger into tracked research with:

```sh
uv run quant-ledger-sync \
  --source logs/research/prospective/volume_shock_events_v5.jsonl \
  --destination research/prospective/volume_shock_events_v5.jsonl
```

The shared sync helper checks record termination, hash chains, matching prefix, divergence, and partial-write recovery. The feature ledger uses the same helper through `quant-feature-snapshot-sync`.

## Current state and empirical limits

The live Docker warehouse is still snapshot `783:783:` with XAUUSD through 2026-11-05. The latest observed Airflow run remains the failed `scheduled__2026-11-11T23:00:00+00:00`; no successful run has exercised these new tasks. The tracked H49 ledger remains empty: 0 forecasts, 0 targets, no model fit, no score. The latest H49 CLI states were `WAITING_FOR_FRESH_INTERNAL_OBSERVATION`, `NO_PROSPECTIVE_FORECASTS`, and `WAITING_FOR_PROSPECTIVE_TARGETS` (0/252; scoring disabled).

The exact next data requirement remains a quality-valid XAUUSD native row with trade date strictly after 2026-11-12, ingested after protocol start, plus a later next-native row for target maturity. No external/synthetic observations are used for empirical claims. The Tier1 feature remains a duplicate RV20 engineering artifact; this prospective automation does not imply predictive value.

## Verification and limits

- Focused Airflow, feature-ledger, prospective protocol, and loader suite: 48 passed; 12 Phase25 compatibility subtests passed.
- Live scheduler `airflow tasks list quant_data_pipeline` includes all three H49 tasks in the intended chain.
- `python -m quant.eda.prospective_features --help` runs inside the live scheduler container; frozen protocol is readable there; mounted ledger directory is writable.
- Independent review is pending. No DAG was triggered, no PostgreSQL write occurred, and scheduled execution remains unverified.
- Operational logs are gitignored and subject to host cleanup; sync ledgers after successful runs and archive outside logs for long-term retention.

## Artifacts

- `dags/quant_data_pipeline.py`
- `src/quant/eda/prospective_features.py`
- `src/quant/eda/features/incremental_ledger.py`
- `research/prospective/volume_shock_protocol_v5.json`
- `tests/test_airflow_pipeline.py`


**Superseding update:** this phase originally wired protocol v5. Phase54 supersedes that runtime configuration with protocol v7 (`research/prospective/volume_shock_protocol_v7.json`) and ledger `volume_shock_events_v7.jsonl`. Observe/mature now succeed as no-ops after evaluation is frozen; see [Phase54](CODEX_QUANT_PHASE54_SCHEDULER_COMPATIBILITY_AND_TERMINAL_STATE.md).
