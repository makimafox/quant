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

## Data engineering: 9 core raw sources → 4 cleaned datasets

The active ingestion catalog consumes 5 market CSVs, 3 FRED series and one gold COT CSV. The local raw directory may also contain ignored legacy CSVs, but the current cleaning and warehouse contracts use only these 9 core inputs. Cleaning groups them by grain, then builds a gold-session table for **EDA**, not a training dataset:

| Cleaned CSV in `src/quant/data/cleaned/` | Sources | Grain / purpose | Rows | Null cells |
| :--- | :--- | :--- | ---: | ---: |
| `cleaned_market_prices.csv` | 5 yfinance | One asset per trade date, original OHLCV plus quality flags | 61,292 | 0 |
| `cleaned_macro_indicators.csv` | 3 FRED | One series per observation date, source missing retained | 33,531 | 255 |
| `cleaned_cot_positioning.csv` | 1 CFTC | One gold positioning report per report date; quantities are contracts, not gold prices | 456 | 0 |
| `quant_daily_features.csv` | Selected fields from the source-clean tables | Gold-session complete-case EDA projection with observation-date provenance | 2,527 | 0 |

Counts are from the local September 2026 raw snapshot, not fixed contract numbers. The retained EDA window spans 2016-08-31 to 2026-09-25; four gold sessions were excluded with reasons in `src/quant/data/cleaned/quality/quant_daily_features_exclusions.csv`. `quality/clean_run_manifest.json` records the 9 raw-file hashes, policy version, counts and carry/skipped-period diagnostics. Zero nulls do **not** make the wide table a point-in-time model matrix.

Cleaning policy from the raw-data audit:

- Validate all 9 core inputs and unique date keys. Preserve raw values: no blanket forward-fill, mean imputation, automatic outlier removal or replacement of missing volume/position with zero. Zero volume already reported by a source stays zero. Flag inconsistent OHLC without silently changing high/low.
- Required market closes and DFF must be observed on the gold session; otherwise exclude that wide row and log it. Compute S&P returns on its own observed sessions before joining. A Treasury value may use the previous actual observation only across one co-missing gold session and at most five calendar days; record its source date/age/carry flag.
- For the exploratory monthly CPI column, use the last **non-null** observation no later than the gold date, bounded to two observation-month indices. The 2025-10 CPI null remains null in the long table; an eligible wide row may use September's actual value, with the source date and a skipped-null-period flag. This is calendar alignment for EDA, **not proof that the value was published by that date**.
- Convert market `timestamp_utc` to `source_timestamp_th` (`Asia/Bangkok`) while keeping `trade_date` as the original session label. The raw timestamp marks midnight/session date, **not bar close**. FRED/COT contain dates but no historical publication time, so none is invented.

Run from the existing raw snapshot without calling any data API:

```sh
docker compose up -d --no-build postgres-warehouse
uv run python src/quant/data/pipeline/run_pipeline.py --skip-ingest
```

Add `--skip-load` to regenerate CSVs without touching the warehouse. Tests: `PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v`. The active loader syncs only these four tables. An earlier `gold_model_ready` table may still exist in a local warehouse, but is no longer produced or refreshed; it is outside this DE/EDA stage.

Post-clean EDA gate: inspect yearly/source coverage and long missing runs; review OHLC/volume flags and zero volumes; compare distributions in each source unit; inspect matched observation dates/ages and the four excluded days before selecting a modeling period. The wide EDA projection is already complete-case, but source-clean FRED nulls remain authentic. Before any point-in-time model or backtest, obtain historical FRED vintages/release times, COT publication times, verified market-bar availability and product-specific session calendars. See [source inventory](src/quant/data/docs/data_sources.md) and [cleaning policy](src/quant/data/docs/cleaning_policy_and_validation.md).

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
