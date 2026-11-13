-- Phase63: compare market symbol/date keys from the cleaned pipeline artifact
-- with the live warehouse. No price, volume, target, or indicator values selected.
BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY;

SELECT txid_current_snapshot() AS database_snapshot_id,
       current_setting('transaction_read_only') AS transaction_read_only;

SELECT trade_date::text AS trade_date, symbol
FROM public.market_prices
ORDER BY symbol, trade_date;

COMMIT;
