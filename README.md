# quant

Find your way around the repository with the [documentation index](docs/DOCUMENTATION_INDEX.md).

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
mkdir -p dags logs plugins src/quant/data/raw src/quant/data/cleaned
cp .env.example .env
```

Set `AIRFLOW_UID` in `.env` to the output of `id -u` so tasks can write the
mounted data directories. Then build and start:

```sh
docker compose build
docker compose up airflow-init
docker compose up -d
```

Open Airflow at <http://localhost:8000> or <http://localhost:8080>. Use the
`AIRFLOW_ADMIN_USERNAME` and `AIRFLOW_ADMIN_PASSWORD` values from your local
`.env` file to sign in. Do not commit `.env`.
Spark master is available at <http://localhost:18081>.

The `quant_data_pipeline` DAG runs ingestion → policy cleaning → Spark validation
→ transactional PostgreSQL loading. It is created paused; unpause it to run daily
at 06:00 Asia/Bangkok. Trigger it manually with `skip_ingest=true` to use the
existing nine raw CSVs without calling external APIs. Failed ingestion or Spark
validation blocks warehouse publication. Only one DAG run executes at a time
because runs share the raw and cleaned snapshot directories.

Spark distributes validation of all four cleaned CSVs; cleaning preserves the
existing pandas rules, and loading preserves the four-table database transaction.
The containers mount the repository data directories, so CSV outputs are visible
locally. Warehouse connections use the internal `postgres-warehouse:5432` endpoint.
See the [Airflow runbook](src/quant/data/docs/airflow_spark_runbook.md) for commands.
Stop services with `docker compose down` to retain database volumes.

## Data engineering: 9 core raw sources → 4 cleaned datasets

The active ingestion catalog consumes 5 market CSVs, 3 FRED series and one gold COT CSV. The cleaning and warehouse contracts use only these 9 core inputs. Cleaning groups them by grain, then builds a gold-session table for **EDA**, not a training dataset. All four published CLEAN tables are restricted to the latest complete ten-year window. The macro table preserves authentic source-null `value` cells; the other three tables have zero null cells:

| Cleaned CSV in `src/quant/data/cleaned/` | Sources | Grain / purpose | Rows | Null cells |
| :--- | :--- | :--- | ---: | ---: |
| `cleaned_market_prices.csv` | 2 TradingView spot + 3 yfinance | One asset per trade date, original OHLCV plus quality flags | 12,703 | 0 |
| `cleaned_macro_indicators.csv` | 3 FRED | All native observations; source-null values retained and audited | 6,381 | 111 (`value` only) |
| `cleaned_cot_positioning.csv` | 1 CFTC | One gold positioning report per report date; quantities are contracts, not gold prices | 522 | 0 |
| `quant_daily_features.csv` | Selected fields from the source-clean tables | Gold-session EDA projection with bounded last-known features and provenance | 2,581 | 0 |

Counts are from the local September 2026 raw snapshot, not fixed contract numbers. The retained EDA window spans 2016-08-31 to 2026-09-25; four gold sessions were excluded with reasons in `src/quant/data/cleaned/quality/quant_daily_features_exclusions.csv`. `quality/clean_run_manifest.json` records the 9 raw-file hashes, policy version, counts and carry/skipped-period diagnostics. Zero nulls do **not** make the wide table a point-in-time model matrix.

Cleaning policy from the raw-data audit:

- Validate all 9 core inputs, unique date keys and native cadence (DFF calendar days, DFII10 weekdays, CPI months, COT weekly report gaps). Preserve raw files: no blanket forward-fill, mean imputation, automatic outlier removal or replacement of missing volume/position with zero. Zero volume already reported by a source stays zero. Flag inconsistent OHLC without silently changing high/low.
- Macro long output contains reported values only; source-null rows are audited, not filled. On the gold-session wide table, a single DFII10 or DFF gap may use a prior reported value aged at most three calendar days, matching the 1–3-day gaps observed in this snapshot. CPI uses the latest reported observation within two observation months and never uses a future observation to fill the missing October 2025 CPI.
- Keep observed gold sessions. For another market with no same-date row, the wide table may use its latest observed close aged at most three days, with source date, age and carry flag; invalid source rows and snapshot edges are not silently carried. S&P returns are computed on native sessions, so a closed-day wide value is the most recent observed return, not a synthetic zero. These are observation-date EDA rules, **not proof that any value was published or the bar had closed by that date**.
- Convert market `timestamp_utc` to `source_timestamp_th` (`Asia/Bangkok`) while keeping `trade_date` as the original session label. The raw timestamp marks midnight/session date, **not bar close**. FRED/COT contain dates but no historical publication time, so none is invented.

Run from the existing raw snapshot without calling any data API:

```sh
docker compose up -d --no-build postgres-warehouse
uv run python src/quant/data/pipeline/run_pipeline.py --skip-ingest
```

Add `--skip-load` to regenerate CSVs without touching the warehouse. Tests: `PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v`. The active loader syncs only these four tables. An earlier `gold_model_ready` table may still exist in a local warehouse, but is no longer produced or refreshed; it is outside this DE/EDA stage.

Post-clean EDA gate: inspect yearly/source coverage, 111 preserved macro source-null rows and the 202 bounded market-as-of uses on 70 gold dates; review OHLC/volume and outlier flags before modeling. Before any point-in-time model or backtest, obtain historical FRED vintages/release times, COT publication times, verified market-bar availability and product-specific session calendars. See the [source inventory](src/quant/data/docs/data_sources.md), [current pre-clean analysis](src/quant/data/raw/raw_data_profiling/pre_clean_raw_data_analysis.md), and [snapshot data-quality report](src/quant/data/docs/data_quality_report.md). PostgreSQL uses a transactional four-table loader; the unrelated legacy `gold_model_ready` table remains outside its contract. See [database schema](src/quant/data/docs/database_schema.md).

## Project Structure

```text
.
├── configs/              # Configuration files for experiments and pipelines
├── data/
│   ├── external/         # Third-party reference datasets
│   ├── processed/        # Future model-specific prepared datasets
│   └── raw/              # Original immutable data files
├── models/               # Saved model artifacts
├── notebooks/            # Exploratory research notebooks
├── reports/
│   └── figures/          # Charts and generated visuals
├── scripts/              # One-off scripts and command-line helpers
├── src/
│   └── quant/
│       ├── backtesting/  # Strategy simulation and performance evaluation
│       ├── data/         # Raw ingestion, cleaned DE/EDA datasets, warehouse client
│       ├── features/     # Feature engineering
│       ├── models/       # Training, inference, and evaluation
│       └── utils/        # Shared utilities
└── tests/                # Automated tests
```
