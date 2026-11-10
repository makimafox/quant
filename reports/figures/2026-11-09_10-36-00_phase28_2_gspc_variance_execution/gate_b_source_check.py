import json, hashlib, math, pathlib, sys
from datetime import date, datetime
from sqlalchemy import text
from quant.data.warehouse import get_engine

repo = pathlib.Path.cwd()
base = repo / 'reports/figures/2026-11-09_09-55-25_phase28_1_protocol_reconciliation'
run = repo / 'reports/figures/2026-11-09_10-36-00_phase28_2_gspc_variance_execution'
run.mkdir(parents=True, exist_ok=True)
protocol = json.loads((base/'phase28_protocol_v2.json').read_text())
contract = json.loads((base/'source_fingerprint_contract.json').read_text())
expected_schema = [(x['ordinal_position'], x['column_name'], x['data_type'], x['is_nullable']) for x in contract['expected_schema_ordered_tuples']]
engine = get_engine()
connection = engine.connect()
transaction = connection.begin()
connection.execute(text('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY'))
snapshot_row = connection.execute(text("SELECT current_database(), current_setting('transaction_isolation'), current_setting('transaction_read_only'), pg_current_snapshot()::text, transaction_timestamp()::text")).one()
actual_schema = [tuple(x) for x in connection.execute(text("SELECT ordinal_position, column_name, data_type, is_nullable FROM information_schema.columns WHERE table_schema='public' AND table_name='market_prices' ORDER BY ordinal_position")).all()]
# The ordered close query is exactly the approved query. Values remain in this process only.
close_rows = connection.execute(text('SELECT symbol, trade_date, close FROM public.market_prices WHERE symbol=:symbol ORDER BY trade_date'), {'symbol': '^GSPC'}).all()
dates = []
close_digest = hashlib.sha256()
for symbol, trade_date, close in close_rows:
    if isinstance(trade_date, datetime): trade_date = trade_date.date()
    if not isinstance(trade_date, date): raise TypeError('trade_date is not a date')
    if symbol != '^GSPC' or close is None or not math.isfinite(float(close)) or float(close) <= 0:
        raise ValueError('unexpected symbol or invalid close')
    dates.append(trade_date)
    close_digest.update((symbol+'\t'+trade_date.isoformat()+'\t'+float(close).hex()+'\n').encode('utf-8'))
keys_payload = ''.join(d.isoformat()+'\n' for d in dates).encode('utf-8')
key_digest = hashlib.sha256(keys_payload).hexdigest()
source_groups = [dict(r._mapping) for r in connection.execute(text("SELECT source, provider_symbol, source_interval, source_exchange, count(*) AS rows FROM public.market_prices WHERE symbol=:symbol GROUP BY source, provider_symbol, source_interval, source_exchange ORDER BY source, provider_symbol, source_interval, source_exchange"), {'symbol':'^GSPC'}).all()]
quality = dict(connection.execute(text("""
SELECT count(*) AS rows,
 count(*) FILTER (WHERE open IS NULL OR high IS NULL OR low IS NULL OR close IS NULL) AS null_ohlc,
 count(*) FILTER (WHERE open::text IN ('NaN','Infinity','-Infinity') OR high::text IN ('NaN','Infinity','-Infinity') OR low::text IN ('NaN','Infinity','-Infinity') OR close::text IN ('NaN','Infinity','-Infinity')) AS nonfinite_ohlc,
 count(*) FILTER (WHERE open<=0 OR high<=0 OR low<=0 OR close<=0) AS nonpositive_ohlc,
 count(*) FILTER (WHERE low>LEAST(open,close) OR high<GREATEST(open,close)) AS incoherent_ohlc,
 count(*) FILTER (WHERE ohlc_valid IS DISTINCT FROM TRUE) AS invalid_flag
FROM public.market_prices WHERE symbol=:symbol
"""), {'symbol':'^GSPC'}).one()._mapping)
checks = {
 'database_quant_warehouse': snapshot_row[0] == 'quant_warehouse',
 'repeatable_read_read_only': snapshot_row[1].lower() == 'repeatable read' and snapshot_row[2].lower() == 'on',
 'schema_exact_match': actual_schema == expected_schema,
 'row_count_matches': len(close_rows) == protocol['source']['expected_rows'],
 'dates_unique_and_increasing': len(set(dates)) == len(dates) and all(a < b for a,b in zip(dates,dates[1:])),
 'date_key_digest_matches': key_digest == protocol['source']['date_key_sha256'],
 'close_finite_positive': len(dates) == len(close_rows),
 'ohlc_valid': all(int(quality[k]) == 0 for k in ('null_ohlc','nonfinite_ohlc','nonpositive_ohlc','incoherent_ohlc','invalid_flag')),
}
expected_provenance = contract.get('source', {}).get('provenance_group')
meta = {
 'protocol_sha256': protocol['protocol_sha256'],
 'database': snapshot_row[0], 'transaction_isolation': snapshot_row[1], 'transaction_read_only': snapshot_row[2],
 'snapshot_id': snapshot_row[3], 'transaction_time': snapshot_row[4],
 'symbol': '^GSPC', 'row_count': len(close_rows), 'first_date': dates[0].isoformat() if dates else None, 'last_date': dates[-1].isoformat() if dates else None,
 'date_key_sha256': key_digest, 'ordered_close_sha256': close_digest.hexdigest(), 'schema_columns': actual_schema,
 'schema_sha256_claimed': False, 'provenance_groups': source_groups, 'ohlc_quality_aggregate': {k:int(v) if isinstance(v,int) else v for k,v in quality.items()},
 'checks': checks, 'provisional_gate_status': 'GATE_B_PENDING_INDEPENDENT_REVIEW' if all(checks.values()) else 'GATE_B_BLOCKED',
 'limitations': ['ordered close digest is newly frozen for this execution, not a Phase28.1 expected value', 'provider identity and historical PIT remain unverified', 'market values are retained only in process memory and not serialized'],
 'raw_rows_persisted': False, 'target_values_constructed_or_read': False, 'model_fits': 0, 'qlike_computations': 0,
}
(run/'source_verification.json').write_text(json.dumps(meta, indent=2, sort_keys=True)+'\n')
print(json.dumps({k:v for k,v in meta.items() if k not in ('schema_columns','ohlc_quality_aggregate')}, indent=2, sort_keys=True), flush=True)
print('GATE_B_SOURCE_SNAPSHOT_HELD_IN_MEMORY; do not construct features or targets until independent approval.', flush=True)
