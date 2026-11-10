"""Phase33 Gate B: read-only source identity and key/close fingerprint check."""
from __future__ import annotations
import hashlib, json, math, sys
from datetime import date, datetime, timezone
from pathlib import Path
import pandas as pd
from sqlalchemy import text

ROOT=Path(__file__).resolve().parents[3]
PHASE32=ROOT/'reports/figures/2026-11-09_15-36-00_phase32_dxy_offline_readiness'
sys.path.insert(0,str(PHASE32))
from fingerprint_verify import canonical_fingerprints
from quant.data.warehouse import get_engine

OUT=Path(__file__).with_name('gate_b_source_fingerprint.json')
SCHEMA_SQL="""SELECT table_schema,table_name,column_name,ordinal_position,data_type,udt_name,is_nullable FROM information_schema.columns WHERE table_schema='public' AND table_name='market_prices' ORDER BY ordinal_position"""
PK_SQL="""SELECT kcu.column_name,kcu.ordinal_position FROM information_schema.table_constraints tc JOIN information_schema.key_column_usage kcu ON tc.constraint_name=kcu.constraint_name AND tc.table_schema=kcu.table_schema WHERE tc.table_schema='public' AND tc.table_name='market_prices' AND tc.constraint_type='PRIMARY KEY' ORDER BY kcu.ordinal_position"""
START_SQL="""SELECT current_database() database_name,current_setting('transaction_isolation') isolation,current_setting('transaction_read_only') read_only,txid_current_snapshot()::text snapshot_id,transaction_timestamp() transaction_started_at,clock_timestamp() wall_clock_at_start"""
END_SQL="""SELECT current_setting('transaction_isolation') isolation,current_setting('transaction_read_only') read_only,txid_current_snapshot()::text snapshot_id,clock_timestamp() wall_clock_at_end"""
ROWS_SQL="""SELECT trade_date,symbol,close,source,provider_symbol,source_exchange,source_interval FROM public.market_prices WHERE symbol=:symbol ORDER BY trade_date ASC,symbol ASC"""

def main():
    source=json.loads((PHASE32/'source_contract.json').read_text())
    expected=json.loads((PHASE32/'source_fingerprint.json').read_text())
    expected_fp=expected['fingerprint']
    expected_schema=source['ordered_schema']
    record={'schema_version':1,'classification':'GATE_B_READ_ONLY_SOURCE_FINGERPRINT','started_utc':datetime.now(timezone.utc).isoformat(),'expected':{'database':expected['database'],'symbol':source['symbol'],'table':'public.market_prices','row_count':expected_fp['row_count'],'first_date':expected_fp['first_date'],'last_date':expected_fp['last_date'],'schema_sha256':expected['schema_sha256'],'date_key_sha256':expected_fp['date_key_sha256'],'ordered_close_sha256':expected_fp['ordered_close_sha256'],'primary_key':source['primary_key'],'labels':source['observed_labels']},'actual':{},'checks':{},'raw_rows_persisted':False,'target_or_label_values_constructed_or_read':False,'postgresql_writes':0}
    engine=get_engine(); connection=engine.connect(); tx=connection.begin()
    try:
        connection.execute(text('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY'))
        before=dict(connection.execute(text(START_SQL)).mappings().one())
        schema=pd.read_sql(text(SCHEMA_SQL),connection).to_dict('records')
        schema_sha=hashlib.sha256(json.dumps(schema,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        pk=pd.read_sql(text(PK_SQL),connection).column_name.tolist()
        rows=pd.read_sql(text(ROWS_SQL),connection,params={'symbol':source['symbol']}).to_dict('records')
        dates=[(x['trade_date'].date() if isinstance(x['trade_date'],datetime) else x['trade_date']).isoformat() if isinstance(x['trade_date'],(date,datetime)) else str(pd.Timestamp(x['trade_date']).date()) for x in rows]
        dups=int(pd.DataFrame(rows).duplicated(['symbol','trade_date']).sum()) if rows else 0
        null_close=sum(x.get('close') is None or pd.isna(x.get('close')) for x in rows)
        nonfinite_close=sum(not math.isfinite(float(x['close'])) for x in rows if x.get('close') is not None and not pd.isna(x.get('close')))
        nonpositive_close=sum(float(x['close'])<=0 for x in rows if x.get('close') is not None and not pd.isna(x.get('close')) and math.isfinite(float(x['close'])))
        actual_fp=canonical_fingerprints(rows)
        label_checks={}
        for field,want in source['observed_labels'].items():
            vals=sorted({str(x[field]) for x in rows})
            label_checks[field]={'expected':want,'actual_unique_values':vals,'match':vals==[want]}
        end=dict(connection.execute(text(END_SQL)).mappings().one())
        tx.commit()
        actual_fp.update({'snapshot_id':before['snapshot_id'],'transaction_started_at':str(before['transaction_started_at']),'wall_clock_at_start':str(before['wall_clock_at_start']),'wall_clock_at_end':str(end['wall_clock_at_end']),'isolation':end['isolation'],'read_only':end['read_only'],'database':before['database_name'],'schema_sha256':schema_sha})
        record['actual']=actual_fp
        comparisons={k:{'expected':expected_fp[k],'actual':actual_fp[k],'match':expected_fp[k]==actual_fp[k]} for k in ('row_count','first_date','last_date','date_key_sha256','ordered_close_sha256')}
        checks={'database':{'expected':expected['database'],'actual':before['database_name'],'match':before['database_name']==expected['database']},'schema_exact':{'expected_sha256':expected['schema_sha256'],'actual_sha256':schema_sha,'ordered_schema_equal':schema==expected_schema,'match':schema==expected_schema and schema_sha==expected['schema_sha256']},'primary_key':{'expected':source['primary_key'],'actual':pk,'match':pk==source['primary_key']},'fingerprints':comparisons,'row_quality':{'duplicate_key_rows':dups,'null_close_rows':null_close,'nonfinite_close_rows':nonfinite_close,'nonpositive_close_rows':nonpositive_close,'strictly_increasing_date_order':all(a<b for a,b in zip(dates,dates[1:])),'match':dups==null_close==nonfinite_close==nonpositive_close==0 and all(a<b for a,b in zip(dates,dates[1:]))},'labels':label_checks,'transaction':{'repeatable_read':end['isolation']=='repeatable read','read_only':end['read_only']=='on','same_snapshot':before['snapshot_id']==end['snapshot_id']}}
        record['checks']=checks
        record['status']='GATE_B_PASS' if checks['database']['match'] and checks['schema_exact']['match'] and checks['primary_key']['match'] and checks['row_quality']['match'] and all(v['match'] for v in comparisons.values()) and all(v['match'] for v in label_checks.values()) and all(checks['transaction'].values()) else 'GATE_B_FAIL'
    except Exception as exc:
        try: tx.rollback()
        except Exception: pass
        record['status']='GATE_B_FAIL'
        record['error']={'type':type(exc).__name__,'message':str(exc)}
    finally:
        connection.close(); engine.dispose()
    record['finished_utc']=datetime.now(timezone.utc).isoformat()
    OUT.write_text(json.dumps(record,indent=2,default=str)+'\n')
    print(json.dumps(record,indent=2,default=str))
    if record['status']!='GATE_B_PASS': raise SystemExit(2)
if __name__=='__main__': main()
