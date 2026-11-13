# Phase 61 — Live Docker Database Timestamp Inventory (2026-11-12)

## Scope

Read-only inspection of the live `postgres-warehouse` Docker service. Empirical statements below are copied from query results in the database; no external market observations or synthetic data were used.

## Query provenance

- Service: `postgres-warehouse` (`docker compose exec -T`)
- Database snapshot: `783:783:`
- SQL: [`phase59_timestamp_metadata.sql`](../research/data/phase59_timestamp_metadata.sql)
- Transaction: `REPEATABLE READ READ ONLY`
- Result: successful; transaction committed.

## Database results

### Market prices

| Source | Symbol | Exchange | Interval | Rows | First date | Latest date | Distinct `ingested_at` values |
|---|---|---|---|---:|---|---|---:|
| tradingview | XAGUSD | OANDA | 1d | 2,582 | 2016-11-06 | 2026-11-05 | 1 |
| tradingview | XAUUSD | OANDA | 1d | 2,582 | 2016-11-06 | 2026-11-05 | 1 |
| yfinance | DX-Y.NYB | not_supplied | not_supplied | 2,514 | 2016-11-07 | 2026-11-05 | 1 |
| yfinance | ^GSPC | not_supplied | not_supplied | 2,513 | 2016-11-07 | 2026-11-05 | 1 |
| yfinance | ^VIX | not_supplied | not_supplied | 2,515 | 2016-11-07 | 2026-11-05 | 1 |

For every listed market-price group, `first_ingested_at` equals `latest_ingested_at`; the database query reports one distinct ingestion timestamp per group.

### Macro indicators

| Series | Source | Rows | First observation | Latest observation | Distinct `ingested_at` values |
|---|---|---:|---|---|---:|
| CPIAUCSL | fred | 118 | 2016-12-01 | 2026-09-01 | 1 |
| DFF | fred | 3,653 | 2016-11-05 | 2026-11-05 | 1 |
| DFII10 | fred | 2,609 | 2016-11-07 | 2026-11-05 | 1 |

For every listed macro series, `first_ingested_at` equals `latest_ingested_at`. The query reports one distinct ingestion timestamp per series.

### COT positioning

| Commodity | Source | Rows | First report date | Latest report date | Distinct `ingested_at` values |
|---|---|---:|---|---|---:|
| GOLD | cftc | 522 | 2016-11-08 | 2026-11-03 | 1 |

`first_ingested_at` equals `latest_ingested_at` for this group.

### Existing daily features

| Feature status | Market availability status | Rows | First date | Latest date |
|---|---|---:|---|---|
| exploratory_observation_date_aligned_not_pit | session_label_only_not_bar_end | 2,068 | 2016-11-07 | 2026-11-05 |

### Timestamp columns present in schema

- `market_prices`: `trade_date`, `source_timestamp_th`, `ingested_at`, `provider_timestamp_raw`
- `macro_indicators`: `obs_date`, `source_obs_date`, `ingested_at`
- `cot_positioning`: `report_date`, `ingested_at`
- `quant_daily_features`: `trade_date`

The inspected schema does not list separate authenticated release, publication, first-received, or point-in-time vintage timestamp columns for these tables.

## Next database-dependent action

Phase60 records the next ordinary Airflow run as scheduled for `2026-11-12T23:00:00Z`; at this inventory time (`2026-11-12 14:16:46 UTC`) that run had not occurred. Inspect that ordinary run after it completes, then rerun this read-only inventory to establish whether the live warehouse advanced. Do not infer new rows before observing them in the database.

## Limits

This phase records schema and aggregate query results only. It does not determine data-use rights, reconstruct historical availability times, create features or targets, or evaluate predictive hypotheses.
