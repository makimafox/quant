# PostgreSQL warehouse schema

This document records the live warehouse schema and categorical value counts queried on **2026-11-15 18:22 UTC**. The local endpoint was `127.0.0.1:5433`, database `quant_warehouse`, PostgreSQL `16.15`. Counts and category frequencies are a snapshot and can change after a data load.

The warehouse has four base tables and one analytical view in the `public` schema:

| Relation | Kind | Rows at snapshot | Date range | Primary key |
|---|---|---:|---|---|
| `market_prices` | Table | 12,706 | 2016-11-06 – 2026-11-05 | `(symbol, trade_date)` |
| `macro_indicators` | Table | 6,380 | 2016-11-05 – 2026-11-05 | `(series_id, obs_date)` |
| `cot_positioning` | Table | 522 | 2016-11-08 – 2026-11-03 | `(commodity, report_date)` |
| `quant_daily_features` | Table | 2,068 | 2016-11-07 – 2026-11-05 | `trade_date` |
| `view_gold_eda_daily` | View | — | Based on `quant_daily_features` | — |

## Column schema

`NULL` means PostgreSQL permits a null value. View columns are reported nullable by PostgreSQL, even where their underlying source columns are not nullable.

### `market_prices`

| Column | PostgreSQL type | Nullable |
|---|---|---|
| `trade_date` | `date` | No |
| `symbol` | `varchar(64)` | No |
| `open` | `double precision` | No |
| `high` | `double precision` | No |
| `low` | `double precision` | No |
| `close` | `double precision` | No |
| `adj_close` | `double precision` | No |
| `volume` | `bigint` | No |
| `price_status` | `varchar(64)` | No |
| `ohlc_valid` | `boolean` | No |
| `volume_status` | `varchar(64)` | No |
| `source` | `varchar(64)` | No |
| `source_timestamp_th` | `varchar(64)` | No |
| `ingested_at` | `varchar(128)` | No |
| `provider_timestamp_raw` | `varchar(64)` | No |
| `provider_symbol` | `varchar(64)` | No |
| `source_exchange` | `varchar(64)` | No |
| `source_interval` | `varchar(64)` | No |

### `macro_indicators`

| Column | PostgreSQL type | Nullable |
|---|---|---|
| `obs_date` | `date` | No |
| `series_id` | `varchar(64)` | No |
| `value` | `double precision` | Yes |
| `value_status` | `varchar(64)` | No |
| `source` | `varchar(64)` | No |
| `ingested_at` | `varchar(128)` | No |
| `source_obs_date` | `date` | No |

The `chk_macro_source_missing` check constraint permits `value_status` values `observed` and `source_missing`, and requires `value IS NULL` exactly when status is `source_missing`.

### `cot_positioning`

| Column | PostgreSQL type | Nullable |
|---|---|---|
| `report_date` | `date` | No |
| `commodity` | `varchar(64)` | No |
| `market_name` | `varchar(64)` | No |
| `open_interest` | `bigint` | No |
| `net_speculative_position` | `bigint` | No |
| `noncomm_long` | `bigint` | No |
| `noncomm_short` | `bigint` | No |
| `noncomm_spread` | `bigint` | No |
| `comm_long` | `bigint` | No |
| `comm_short` | `bigint` | No |
| `reportable_long` | `bigint` | No |
| `reportable_short` | `bigint` | No |
| `nonreportable_long` | `bigint` | No |
| `nonreportable_short` | `bigint` | No |
| `source` | `varchar(64)` | No |
| `ingested_at` | `varchar(128)` | No |

### `quant_daily_features`

| Column | PostgreSQL type | Nullable |
|---|---|---|
| `trade_date` | `date` | No |
| `gold_close` | `double precision` | No |
| `silver_close` | `double precision` | No |
| `sp500_close` | `double precision` | No |
| `vix_close` | `double precision` | No |
| `dxy_close` | `double precision` | No |
| `fed_funds_rate` | `double precision` | No |
| `real_yield_10y` | `double precision` | No |
| `cpi` | `double precision` | No |
| `gold_return_1d` | `double precision` | No |
| `sp500_return_1d` | `double precision` | No |
| `gold_volume_status` | `varchar(64)` | No |
| `gold_ohlc_valid` | `boolean` | No |
| `market_availability_status` | `varchar(64)` | No |
| `outlier_review_status` | `varchar(64)` | No |
| `feature_status` | `varchar(128)` | No |
| `silver_close_obs_date` | `date` | No |
| `silver_close_age_days` | `bigint` | No |
| `silver_close_is_carried` | `boolean` | No |
| `silver_close_availability_status` | `varchar(64)` | No |
| `sp500_close_obs_date` | `date` | No |
| `sp500_close_age_days` | `bigint` | No |
| `sp500_close_is_carried` | `boolean` | No |
| `sp500_close_availability_status` | `varchar(64)` | No |
| `vix_close_obs_date` | `date` | No |
| `vix_close_age_days` | `bigint` | No |
| `vix_close_is_carried` | `boolean` | No |
| `vix_close_availability_status` | `varchar(64)` | No |
| `dxy_close_obs_date` | `date` | No |
| `dxy_close_age_days` | `bigint` | No |
| `dxy_close_is_carried` | `boolean` | No |
| `dxy_close_availability_status` | `varchar(64)` | No |
| `fed_funds_rate_obs_date` | `date` | No |
| `fed_funds_rate_age_days` | `bigint` | No |
| `fed_funds_rate_is_carried` | `boolean` | No |
| `fed_funds_rate_availability_status` | `varchar(64)` | No |
| `real_yield_10y_obs_date` | `date` | No |
| `real_yield_10y_age_days` | `bigint` | No |
| `real_yield_10y_is_carried` | `boolean` | No |
| `real_yield_10y_availability_status` | `varchar(64)` | No |
| `cpi_obs_date` | `date` | No |
| `cpi_age_days` | `bigint` | No |
| `cpi_is_carried` | `boolean` | No |
| `cpi_availability_status` | `varchar(64)` | No |
| `cpi_skipped_null_period` | `boolean` | No |

The `*_obs_date`, `*_age_days`, `*_is_carried`, and `*_availability_status` columns describe the source observation used for each market or macro value. Availability fields explicitly retain unverified timing status; this table is for exploratory analysis and is not a point-in-time-safe backtest dataset.

### `view_gold_eda_daily`

| Column | PostgreSQL type | Nullable |
|---|---|---|
| `trade_date` | `date` | Yes |
| `spot_gold_close` | `double precision` | Yes |
| `spot_silver_close` | `double precision` | Yes |
| `gold_silver_ratio` | `numeric` | Yes |
| `sp500_close` | `double precision` | Yes |
| `sp500_close_obs_date` | `date` | Yes |
| `sp500_close_age_days` | `bigint` | Yes |
| `sp500_close_is_carried` | `boolean` | Yes |
| `vix_close` | `double precision` | Yes |
| `vix_close_obs_date` | `date` | Yes |
| `vix_close_is_carried` | `boolean` | Yes |
| `dxy_close` | `double precision` | Yes |
| `dxy_close_obs_date` | `date` | Yes |
| `dxy_close_is_carried` | `boolean` | Yes |
| `fed_funds_rate` | `double precision` | Yes |
| `real_yield_10y` | `double precision` | Yes |
| `real_yield_10y_obs_date` | `date` | Yes |
| `real_yield_10y_is_carried` | `boolean` | Yes |
| `cpi` | `double precision` | Yes |
| `cpi_obs_date` | `date` | Yes |
| `cpi_skipped_null_period` | `boolean` | Yes |
| `gold_return_1d` | `double precision` | Yes |
| `sp500_return_1d` | `double precision` | Yes |
| `feature_status` | `varchar(128)` | Yes |

## Sample categorical values

These are observed values and row counts from the snapshot. Timestamp and ingestion metadata are omitted because they are identifiers, not useful categories.

### `market_prices`

| Column | Value | Rows |
|---|---|---:|
| `symbol` | `DX-Y.NYB` | 2,514 |
| `symbol` | `^GSPC` | 2,513 |
| `symbol` | `^VIX` | 2,515 |
| `symbol` | `XAGUSD` | 2,582 |
| `symbol` | `XAUUSD` | 2,582 |
| `source` | `tradingview` | 5,164 |
| `source` | `yfinance` | 7,542 |
| `price_status` | `observed` | 12,706 |
| `volume_status` | `index_volume_unreported` | 1 |
| `volume_status` | `not_applicable` | 5,029 |
| `volume_status` | `observed` | 7,676 |
| `provider_symbol` | `OANDA:XAGUSD` | 2,582 |
| `provider_symbol` | `OANDA:XAUUSD` | 2,582 |
| `provider_symbol` | `not_supplied` | 7,542 |
| `source_exchange` | `OANDA` | 5,164 |
| `source_exchange` | `not_supplied` | 7,542 |
| `source_interval` | `1d` | 5,164 |
| `source_interval` | `not_supplied` | 7,542 |

### `macro_indicators`

| Column | Value | Rows |
|---|---|---:|
| `series_id` | `CPIAUCSL` | 118 |
| `series_id` | `DFF` | 3,653 |
| `series_id` | `DFII10` | 2,609 |
| `source` | `fred` | 6,380 |
| `value_status` | `observed` | 6,269 |
| `value_status` | `source_missing` | 111 |

### `cot_positioning`

| Column | Value | Rows |
|---|---|---:|
| `commodity` | `GOLD` | 522 |
| `market_name` | `GOLD - COMMODITY EXCHANGE INC.` | 522 |
| `source` | `cftc` | 522 |

### `quant_daily_features`

| Column | Value | Rows |
|---|---|---:|
| `gold_volume_status` | `observed` | 2,068 |
| `gold_ohlc_valid` | `true` | 2,068 |
| `market_availability_status` | `session_label_only_not_bar_end` | 2,068 |
| `outlier_review_status` | `not_flagged` | 1,975 |
| `outlier_review_status` | `unresolved` | 93 |
| `feature_status` | `exploratory_observation_date_aligned_not_pit` | 2,068 |
| `*_close_availability_status` | `unverified_bar_end` | 2,068 each for silver, S&P 500, VIX, and DXY |
| `fed_funds_rate_availability_status`, `real_yield_10y_availability_status` | `unverified_release_time` | 2,068 each |
| `cpi_availability_status` | `unverified_release_time` | 2,068 |
| `silver_close_is_carried` | `false` | 2,068 |
| `sp500_close_is_carried` | `false` / `true` | 1,989 / 79 |
| `vix_close_is_carried` | `false` / `true` | 1,991 / 77 |
| `dxy_close_is_carried` | `false` / `true` | 1,991 / 77 |
| `fed_funds_rate_is_carried` | `false` | 2,068 |
| `real_yield_10y_is_carried` | `false` / `true` | 1,974 / 94 |
| `cpi_is_carried` | `false` / `true` | 2,050 / 18 |
| `cpi_skipped_null_period` | `false` / `true` | 2,050 / 18 |

## Indexes

The live schema has these non-primary-key B-tree indexes:

| Index | Relation | Columns |
|---|---|---|
| `idx_market_prices_sym_date` | `market_prices` | `(symbol, trade_date)` |
| `idx_market_prices_date` | `market_prices` | `(trade_date)` |
| `idx_macro_indicators_series_date` | `macro_indicators` | `(series_id, obs_date)` |
| `idx_cot_positioning_rep_date` | `cot_positioning` | `(report_date)` |
| `idx_features_trade_date` | `quant_daily_features` | `(trade_date)` |

Each base table also has a unique primary-key index matching the primary key listed above.

## Read-only inspection queries

List columns, exact PostgreSQL types, and nullability for the current schema:

```sql
SELECT table_name, ordinal_position, column_name,
       format_type(a.atttypid, a.atttypmod) AS postgres_type,
       is_nullable
FROM information_schema.columns c
JOIN pg_namespace n ON n.nspname = c.table_schema
JOIN pg_class r ON r.relnamespace = n.oid AND r.relname = c.table_name
JOIN pg_attribute a ON a.attrelid = r.oid
                    AND a.attname = c.column_name
                    AND a.attnum = c.ordinal_position
WHERE c.table_schema = current_schema()
ORDER BY table_name, ordinal_position;
```

Sample current category counts:

```sql
SELECT symbol, count(*) AS row_count
FROM market_prices
GROUP BY symbol
ORDER BY symbol;

SELECT series_id, value_status, count(*) AS row_count
FROM macro_indicators
GROUP BY series_id, value_status
ORDER BY series_id, value_status;

SELECT feature_status, market_availability_status, count(*) AS row_count
FROM quant_daily_features
GROUP BY feature_status, market_availability_status;
```
