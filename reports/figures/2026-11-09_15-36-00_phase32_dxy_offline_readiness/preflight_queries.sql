-- Phase32 read-only Gate A. All statements run in one SQLAlchemy transaction after:
-- SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY;
SELECT current_database() AS database_name,
       current_setting('transaction_isolation') AS isolation,
       current_setting('transaction_read_only') AS read_only,
       txid_current_snapshot()::text AS snapshot_id,
       transaction_timestamp() AS transaction_started_at,
       clock_timestamp() AS wall_clock_at_start;

SELECT table_schema, table_name, column_name, ordinal_position,
       data_type, udt_name, is_nullable
FROM information_schema.columns
WHERE table_schema='public' AND table_name='market_prices'
ORDER BY ordinal_position;

SELECT tc.constraint_name, tc.constraint_type, kcu.column_name, kcu.ordinal_position
FROM information_schema.table_constraints tc
LEFT JOIN information_schema.key_column_usage kcu
  ON tc.constraint_name=kcu.constraint_name AND tc.table_schema=kcu.table_schema
WHERE tc.table_schema='public' AND tc.table_name='market_prices'
ORDER BY tc.constraint_name, kcu.ordinal_position;

SELECT trade_date, symbol, open, high, low, close, adj_close, volume,
       price_status, ohlc_valid, volume_status, source, source_timestamp_th,
       ingested_at, provider_timestamp_raw, provider_symbol, source_exchange,
       source_interval
FROM public.market_prices
WHERE symbol=:symbol
ORDER BY trade_date ASC, symbol ASC;

SELECT current_setting('transaction_isolation') AS isolation,
       current_setting('transaction_read_only') AS read_only,
       txid_current_snapshot()::text AS snapshot_id,
       clock_timestamp() AS wall_clock_at_end;
