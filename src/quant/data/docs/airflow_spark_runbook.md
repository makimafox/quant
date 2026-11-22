# Airflow + Spark Runbook

Infrastructure was verified on 2026-10-02 from branch `re-ingestion`.
The pipeline wiring described below replaces that original demo.

## Verified stack

| Component | Service/container | Local endpoint | Verified state |
|---|---|---|---|
| Airflow API/UI | `airflow-api-server` | `http://127.0.0.1:8000` | running |
| Airflow scheduler | `airflow-scheduler` | internal | running |
| Airflow DAG processor | `airflow-dag-processor` | internal | running |
| Airflow triggerer | `airflow-triggerer` | internal | running |
| Airflow metadata DB | `postgres` | internal | healthy |
| Data warehouse | `postgres-warehouse` / `quant-warehouse` | `127.0.0.1:5433` | healthy |
| Spark master | `spark-master` | `http://127.0.0.1:18081` | healthy |
| Spark worker | `spark-worker` | `http://127.0.0.1:8082` | 1 worker alive |

## Start

Create the host mount directories and set `AIRFLOW_UID` in `.env` to the output
of `id -u` on macOS/Linux (keep 50000 on Docker Desktop for Windows):

```sh
mkdir -p logs plugins src/quant/data/raw src/quant/data/cleaned
```

Build local images when they are not present:

```powershell
docker compose build airflow-init airflow-api-server airflow-scheduler airflow-dag-processor airflow-triggerer spark-master spark-worker
```

Start dependencies and initialize Airflow metadata:

```powershell
docker compose up -d postgres postgres-warehouse spark-master spark-worker airflow-init
```

Start Airflow runtime services after `airflow-init` exits successfully:

```powershell
docker compose up -d airflow-api-server airflow-scheduler airflow-dag-processor airflow-triggerer
```

Check the stack:

```powershell
docker compose ps
docker compose exec -T airflow-api-server airflow dags list
```

## Quant data pipeline

`quant_data_pipeline` replaces the Spark demo. The DAG is created paused and runs
at 06:00 Asia/Bangkok after it is unpaused, with catchup disabled and one active
run at a time. Tasks retry twice, five minutes apart.

1. `ingest_raw`: fetch all twelve sources with strict failure reporting, including six FRED series required by the Gold macro feature pipeline.
2. `clean_data`: run the existing source validation and pandas cleaning policy.
3. `validate_with_spark`: submit the real four-CSV validation job to
   `spark://spark-master:7077`; executors check required columns, nonempty data,
   null contracts (including authentic macro source-null values), and unique keys.
4. `load_warehouse`: publish all four tables atomically using the existing loader. Spark blocks publication if any required FRED series is absent.

A failure prevents downstream tasks from publishing data. Spark reads the same
cleaned directory mounted into Airflow. The driver runs in `airflow-scheduler`
(client mode); executors can reach it through the Compose network. The warehouse
uses its internal port 5432, independent of the host-facing port in `.env`.

Run from the existing raw snapshot without downloading:

```sh
docker compose exec -T airflow-api-server airflow dags trigger quant_data_pipeline --conf '{"skip_ingest": true}'
docker compose exec -T airflow-api-server airflow dags list-runs quant_data_pipeline -o json
```

Trigger full ingestion, or enable the daily schedule:

```sh
docker compose exec -T airflow-api-server airflow dags trigger quant_data_pipeline
docker compose exec -T airflow-api-server airflow dags unpause quant_data_pipeline
```

Cleaned CSVs and quality manifests are written to `src/quant/data/cleaned/`.

If `clean_data` fails with `Raw inventory mismatch` and unexpected
`GC_F_raw.csv` / `SI_F_raw.csv`, these are legacy futures files replaced by
the TradingView spot sources. Move them out of the raw directory's top level
into `src/quant/data/raw/archive/legacy_futures/` (keep them for reference).
The cleaner requires exactly the twelve current catalog files; do not disable
that check or substitute futures for spot prices. Clear `clean_data` and its
downstream tasks for the affected run in Airflow to retry from cleaning.

Avoid running the local CLI concurrently with the DAG: both use the same snapshot
paths. External source failures can leave a partially refreshed raw snapshot;
strict mode stops the DAG before cleaning or warehouse publication. Retry ingestion
to obtain a complete snapshot before continuing.

### Integration verification

Verified on 2026-10-03 in an isolated Compose stack with synthetic nine-source
fixtures, `skip_ingest=true`, and the clock schedule disabled in the test copy.
All four task states and the DAG run state were `success`. Spark used the
standalone master/worker cluster; PostgreSQL contained 13,045 market rows,
6,382 macro rows, 522 COT rows and 2,609 feature rows. These are fixture counts,
not live source results. The image passed `python -m pip check`.

The initial local suite passed 10 tests; the existing real-snapshot cleaning suite was
skipped because raw CSVs are not present in this checkout. The nullable-volume
regression test also passed with the container's pandas/NumPy versions. Live API
ingestion was not exercised by this isolated smoke test.

Subsequent live verification on 2026-10-03 used the project's running stack.
Run `live-wiring-check` succeeded in all four tasks, fetching all nine sources
(92,376 raw rows, zero ingestion failures). Spark validated and PostgreSQL
published 12,705 market rows, 6,381 macro rows, 522 COT rows and 2,068 feature
rows. The existing `TREASURY_BOUNDED` policy excluded 514 gold dates; those
exclusions remain audited in the quality CSV. All 26 tests passed with no skips
against this downloaded snapshot. Tests for window boundaries and session
accounting now follow the rolling ten-year contract instead of freezing the
September snapshot's dates and counts. The demo DAG's metadata was deleted,
and `quant_data_pipeline` was unpaused for daily execution.

## Stop

Stop containers while keeping database volumes:

```powershell
docker compose down
```

Do not use `docker compose down -v` unless deleting the Airflow, warehouse, and Spark-related
persisted data is intentional.

## Troubleshooting

- `No such image: quant-spark:local` or `quant-airflow:local`: run the build command first.
- Docker pipe/engine unavailable: start Docker Desktop, then rerun `docker compose up`.
- DAG is not listed: inspect `docker compose logs --no-color airflow-dag-processor`.
- DAG stays queued: inspect `docker compose logs --no-color airflow-scheduler` and confirm the DAG
  is unpaused.
- Spark submit fails: inspect Spark master/worker logs and confirm both use the same
  `SPARK_AUTH_SECRET`.
