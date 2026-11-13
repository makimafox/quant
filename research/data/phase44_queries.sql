-- Phase 44 aggregate-only inventory queries.
-- Run using the repository's configured warehouse connection.
-- Never writes to the database.
BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY;

SELECT
  current_database() AS database_name,
  current_user AS database_role,
  inet_server_addr() AS server_address,
  inet_server_port() AS server_port,
  current_setting('transaction_read_only') AS transaction_read_only,
  txid_current_snapshot()::text AS snapshot_id;

SELECT
  symbol,
  source,
  source_interval,
  source_exchange,
  COUNT(*) AS row_count,
  MIN(trade_date) AS first_date,
  MAX(trade_date) AS last_date,
  COUNT(*) FILTER (WHERE close IS NULL) AS null_close_count,
  COUNT(*) FILTER (WHERE NOT ohlc_valid) AS invalid_ohlc_count,
  COUNT(*) FILTER (WHERE price_status <> 'observed') AS nonobserved_price_count,
  COUNT(*) FILTER (WHERE volume_status IN ('missing', 'zero_reported')) AS volume_issue_count,
  COUNT(*) FILTER (WHERE provider_timestamp_raw = 'not_supplied') AS provider_time_not_supplied_count,
  COUNT(DISTINCT ingested_at) AS ingest_batch_count,
  MIN(ingested_at) AS first_ingested_at,
  MAX(ingested_at) AS last_ingested_at
FROM market_prices
GROUP BY symbol, source, source_interval, source_exchange
ORDER BY symbol;

SELECT
  COUNT(*) AS row_count,
  MIN(trade_date) AS first_date,
  MAX(trade_date) AS last_date,
  feature_status,
  market_availability_status,
  COUNT(*) FILTER (WHERE outlier_review_status = 'unresolved') AS unresolved_outlier_count
FROM quant_daily_features
GROUP BY feature_status, market_availability_status;

SELECT feature_name,
       COUNT(*) FILTER (WHERE age_days > 0) AS carried_older_count,
       COUNT(*) FILTER (WHERE age_days = 0) AS same_date_count,
       COUNT(*) FILTER (WHERE age_days < 0) AS future_dated_count,
       COUNT(*) FILTER (WHERE observation_date IS NULL) AS null_observation_date_count
FROM (
  SELECT 'silver_close' AS feature_name, silver_close_age_days AS age_days, silver_close_obs_date AS observation_date FROM quant_daily_features
  UNION ALL SELECT 'sp500_close', sp500_close_age_days, sp500_close_obs_date FROM quant_daily_features
  UNION ALL SELECT 'vix_close', vix_close_age_days, vix_close_obs_date FROM quant_daily_features
  UNION ALL SELECT 'dxy_close', dxy_close_age_days, dxy_close_obs_date FROM quant_daily_features
  UNION ALL SELECT 'fed_funds_rate', fed_funds_rate_age_days, fed_funds_rate_obs_date FROM quant_daily_features
  UNION ALL SELECT 'real_yield_10y', real_yield_10y_age_days, real_yield_10y_obs_date FROM quant_daily_features
  UNION ALL SELECT 'cpi', cpi_age_days, cpi_obs_date FROM quant_daily_features
) AS age_audit
GROUP BY feature_name
ORDER BY feature_name;

COMMIT;
