-- Phase59: database-only inventory of source and ingestion-time fields.
-- No price or indicator values are selected.
BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY;

SELECT txid_current_snapshot() AS database_snapshot;

SELECT table_name, column_name, data_type
FROM information_schema.columns
WHERE table_schema = current_schema()
  AND table_name IN ('market_prices', 'macro_indicators', 'cot_positioning', 'quant_daily_features')
ORDER BY table_name, ordinal_position;

SELECT source, source_exchange, source_interval, symbol,
       COUNT(*) AS rows,
       MIN(trade_date) AS first_date,
       MAX(trade_date) AS latest_date,
       MIN(ingested_at) AS first_ingested_at,
       MAX(ingested_at) AS latest_ingested_at,
       COUNT(DISTINCT ingested_at) AS distinct_ingestion_times
FROM public.market_prices
GROUP BY 1, 2, 3, 4
ORDER BY 1, 4;

SELECT series_id, source,
       COUNT(*) AS rows,
       MIN(obs_date) AS first_observation_date,
       MAX(obs_date) AS latest_observation_date,
       MIN(source_obs_date) AS first_source_observation_date,
       MAX(source_obs_date) AS latest_source_observation_date,
       MIN(ingested_at) AS first_ingested_at,
       MAX(ingested_at) AS latest_ingested_at,
       COUNT(DISTINCT ingested_at) AS distinct_ingestion_times
FROM public.macro_indicators
GROUP BY 1, 2
ORDER BY 1;

SELECT commodity, source,
       COUNT(*) AS rows,
       MIN(report_date) AS first_report_date,
       MAX(report_date) AS latest_report_date,
       MIN(ingested_at) AS first_ingested_at,
       MAX(ingested_at) AS latest_ingested_at,
       COUNT(DISTINCT ingested_at) AS distinct_ingestion_times
FROM public.cot_positioning
GROUP BY 1, 2
ORDER BY 1, 2;

SELECT feature_status, market_availability_status,
       COUNT(*) AS rows,
       MIN(trade_date) AS first_date,
       MAX(trade_date) AS latest_date
FROM public.quant_daily_features
GROUP BY 1, 2
ORDER BY 1, 2;

COMMIT;
