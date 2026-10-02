# Airflow + Spark Runbook

Verified on 2026-10-02 from branch `re-ingestion`.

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

## Spark DAG smoke test

The verified DAG is `example_spark_job`. It submits `dags/spark_job.py` with:

```text
spark-submit --master spark://spark-master:7077
```

Run it manually:

```powershell
docker compose exec -T airflow-api-server airflow dags unpause example_spark_job
docker compose exec -T airflow-api-server airflow dags trigger example_spark_job
docker compose exec -T airflow-api-server airflow dags list-runs example_spark_job -o json
```

Verified smoke-test result on 2026-10-02:

- Run ID: `manual__2026-10-02T07:34:41.979111+00:00_VmeT4WvV`
- DAG state: `success`
- Task: `submit_spark_job`
- Task exit code: `0`
- Task duration: about 25 seconds
- DAG parse errors: `0`
- Spark master workers: `1 alive`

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