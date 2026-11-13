-- Phase 47: refresh the live Docker database inventory.
-- Read-only schema/aggregate queries only; no row-level observations exported.
BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY;

SELECT current_database() AS database_name,
       current_user AS database_role,
       current_setting('transaction_read_only') AS transaction_read_only,
       txid_current_snapshot()::text AS snapshot_id,
       now() AS database_time;

SELECT table_schema, table_name
FROM information_schema.tables
WHERE table_type = 'BASE TABLE'
  AND table_schema NOT IN ('pg_catalog', 'information_schema')
ORDER BY table_schema, table_name;

SELECT symbol, COUNT(*) AS rows,
       MIN(trade_date) AS first_date,
       MAX(trade_date) AS last_date,
       COUNT(*) FILTER (WHERE provider_timestamp_raw = 'not_supplied') AS raw_provider_time_missing,
       COUNT(DISTINCT ingested_at) AS ingest_batches
FROM public.market_prices
GROUP BY symbol
ORDER BY symbol;

SELECT source, source_interval, source_exchange,
       COUNT(*) AS rows,
       MIN(ingested_at) AS first_ingested_at,
       MAX(ingested_at) AS last_ingested_at,
       COUNT(DISTINCT source_timestamp_th) AS distinct_derived_timestamps
FROM public.market_prices
GROUP BY source, source_interval, source_exchange
ORDER BY source, source_interval, source_exchange;

SELECT table_name, column_name, data_type
FROM information_schema.columns
WHERE table_schema = 'public'
  AND (column_name ILIKE '%avail%'
    OR column_name ILIKE '%publish%'
    OR column_name ILIKE '%revision%'
    OR column_name ILIKE '%vintage%'
    OR column_name ILIKE '%event%'
    OR column_name ILIKE '%complete%'
    OR column_name ILIKE '%receipt%'
    OR column_name ILIKE '%ingest%')
ORDER BY table_name, ordinal_position;

SELECT symbol, COUNT(*) AS rows,
       MIN(volume) AS min_volume,
       MAX(volume) AS max_volume,
       COUNT(*) FILTER (WHERE volume_status = 'observed') AS observed_volume,
       COUNT(*) FILTER (WHERE volume_status = 'zero_reported') AS zero_volume,
       COUNT(*) FILTER (WHERE volume_status = 'missing') AS missing_volume
FROM public.market_prices
WHERE symbol IN ('XAUUSD', 'XAGUSD')
GROUP BY symbol
ORDER BY symbol;

COMMIT;
