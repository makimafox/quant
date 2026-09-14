# quant

Python project managed with [uv](https://docs.astral.sh/uv/).

## Setup

```sh
uv sync
```

## Run

```sh
uv run quant
```

## Airflow and Spark

Docker Compose provides Airflow, PostgreSQL, and a Spark master/worker pair.

```sh
mkdir -p dags logs plugins
cp .env.example .env
docker compose up airflow-init
docker compose up -d
```

Open Airflow at <http://localhost:8000> or <http://localhost:8080>. Use the
`AIRFLOW_ADMIN_USERNAME` and `AIRFLOW_ADMIN_PASSWORD` values from your local
`.env` file to sign in. Do not commit `.env`.
Spark master is available at <http://localhost:18081>.

Run the example DAG from the Airflow UI with the `example_spark_job` DAG. Stop
the services with `docker compose down`; add `-v` when you also want to remove
the Airflow PostgreSQL data.

## Project Structure

```text
.
├── configs/              # Configuration files for experiments and pipelines
├── data/
│   ├── external/         # Third-party reference datasets
│   ├── processed/        # Cleaned datasets ready for modeling
│   └── raw/              # Original immutable data files
├── models/               # Saved model artifacts
├── notebooks/            # Exploratory research notebooks
├── reports/
│   └── figures/          # Charts and generated visuals
├── scripts/              # One-off scripts and command-line helpers
├── src/
│   └── quant/
│       ├── backtesting/  # Strategy simulation and performance evaluation
│       ├── data/         # Data ingestion and dataset builders
│       ├── features/     # Feature engineering
│       ├── models/       # Training, inference, and evaluation
│       └── utils/        # Shared utilities
└── tests/                # Automated tests
```
