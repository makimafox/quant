-- Phase 46 database opportunity/integrity inventory.
-- Run against the configured Docker warehouse. Aggregate/schema-only reads;
-- do not query protected forecast ledgers or labels.
BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY;

SELECT current_database() AS database_name,
       current_user AS database_role,
       inet_server_addr() AS server_address,
       inet_server_port() AS server_port,
       current_setting('transaction_read_only') AS transaction_read_only,
       txid_current_snapshot()::text AS snapshot_id;

SELECT table_name, column_name, data_type
FROM information_schema.columns
WHERE table_schema = 'public'
  AND table_name IN ('market_prices', 'quant_daily_features', 'macro_indicators', 'cot_positioning')
ORDER BY table_name, ordinal_position;

SELECT symbol, source, source_interval, source_exchange,
       COUNT(*) AS rows,
       MIN(trade_date) AS first_date,
       MAX(trade_date) AS last_date,
       COUNT(*) FILTER (WHERE close IS NULL) AS null_close_count,
       COUNT(*) FILTER (WHERE price_status <> 'observed') AS nonobserved_price_count,
       COUNT(*) FILTER (WHERE NOT ohlc_valid) AS invalid_ohlc_count,
       COUNT(DISTINCT volume) AS distinct_volume_values,
       COUNT(*) FILTER (WHERE volume_status = 'observed') AS observed_volume_rows,
       COUNT(*) FILTER (WHERE volume_status = 'missing') AS missing_volume_rows,
       COUNT(*) FILTER (WHERE volume_status = 'zero_reported') AS zero_volume_rows,
       MIN(volume) AS minimum_volume,
       MAX(volume) AS maximum_volume,
       COUNT(*) FILTER (WHERE provider_timestamp_raw = 'not_supplied') AS provider_time_not_supplied_rows,
       COUNT(DISTINCT ingested_at) AS ingest_batches
FROM market_prices
GROUP BY symbol, source, source_interval, source_exchange
ORDER BY symbol;

SELECT series_id, COUNT(*) AS rows,
       MIN(obs_date) AS first_date,
       MAX(obs_date) AS last_date,
       COUNT(*) FILTER (WHERE value IS NULL) AS null_values,
       COUNT(DISTINCT source) AS source_count
FROM macro_indicators
GROUP BY series_id
ORDER BY series_id;

SELECT commodity, COUNT(*) AS rows,
       MIN(report_date) AS first_report_date,
       MAX(report_date) AS last_report_date,
       COUNT(DISTINCT source) AS source_count
FROM cot_positioning
GROUP BY commodity
ORDER BY commodity;

SELECT feature_status, market_availability_status,
       COUNT(*) AS rows,
       COUNT(*) FILTER (WHERE outlier_review_status = 'unresolved') AS unresolved_outliers
FROM quant_daily_features
GROUP BY feature_status, market_availability_status;

SELECT feature_name,
       COUNT(*) FILTER (WHERE age_days > 0) AS older_carried_rows,
       COUNT(*) FILTER (WHERE age_days = 0) AS same_date_rows,
       COUNT(*) FILTER (WHERE age_days < 0) AS future_dated_rows
FROM (
  SELECT 'silver_close' AS feature_name, silver_close_age_days AS age_days FROM quant_daily_features
  UNION ALL SELECT 'sp500_close', sp500_close_age_days FROM quant_daily_features
  UNION ALL SELECT 'vix_close', vix_close_age_days FROM quant_daily_features
  UNION ALL SELECT 'dxy_close', dxy_close_age_days FROM quant_daily_features
  UNION ALL SELECT 'fed_funds_rate', fed_funds_rate_age_days FROM quant_daily_features
  UNION ALL SELECT 'real_yield_10y', real_yield_10y_age_days FROM quant_daily_features
  UNION ALL SELECT 'cpi', cpi_age_days FROM quant_daily_features
) AS ages
GROUP BY feature_name
ORDER BY feature_name;

SELECT COUNT(*) AS paired_same_date_rows,
       COUNT(*) FILTER (WHERE g.source_timestamp_th = s.source_timestamp_th) AS same_derived_timestamp_rows,
       COUNT(*) FILTER (WHERE g.provider_timestamp_raw = s.provider_timestamp_raw) AS same_raw_timestamp_rows
FROM market_prices g
JOIN market_prices s USING (trade_date)
WHERE g.symbol = 'XAUUSD' AND s.symbol = 'XAGUSD';

COMMIT;
