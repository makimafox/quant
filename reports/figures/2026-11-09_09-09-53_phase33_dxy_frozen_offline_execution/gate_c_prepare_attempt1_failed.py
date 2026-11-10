"""Prepare and validate the frozen Phase32 DXY panel/targets/folds; never fits or scores."""
from __future__ import annotations
import hashlib,json,math,sys
from datetime import date,datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
from sqlalchemy import text

ROOT=Path(__file__).resolve().parents[3]
RUN=Path(__file__).resolve().parent
P32=ROOT/'reports/figures/2026-11-09_15-36-00_phase32_dxy_offline_readiness'
sys.path.insert(0,str(P32))
from fingerprint_verify import canonical_fingerprints
from quant.data.warehouse import get_engine

SCHEMA_SQL="""SELECT table_schema,table_name,column_name,ordinal_position,data_type,udt_name,is_nullable FROM information_schema.columns WHERE table_schema='public' AND table_name='market_prices' ORDER BY ordinal_position"""
PK_SQL="""SELECT kcu.column_name,kcu.ordinal_position FROM information_schema.table_constraints tc JOIN information_schema.key_column_usage kcu ON tc.constraint_name=kcu.constraint_name AND tc.table_schema=kcu.table_schema WHERE tc.table_schema='public' AND tc.table_name='market_prices' AND tc.constraint_type='PRIMARY KEY' ORDER BY kcu.ordinal_position"""
START_SQL="""SELECT current_database() database_name,current_setting('transaction_isolation') isolation,current_setting('transaction_read_only') read_only,txid_current_snapshot()::text snapshot_id,transaction_timestamp() transaction_started_at,clock_timestamp() wall_clock_at_start"""
END_SQL="""SELECT current_setting('transaction_isolation') isolation,current_setting('transaction_read_only') read_only,txid_current_snapshot()::text snapshot_id,clock_timestamp() wall_clock_at_end"""
ROWS_SQL="""SELECT trade_date,symbol,close,source,provider_symbol,source_exchange,source_interval FROM public.market_prices WHERE symbol=:symbol ORDER BY trade_date ASC,symbol ASC"""

def datestring(x):
    if isinstance(x,datetime): x=x.date()
    return x.isoformat() if isinstance(x,date) else str(pd.Timestamp(x).date())

def digest_lines(rows):
    h=hashlib.sha256()
    for line in rows: h.update(line.encode('utf-8'))
    return h.hexdigest()

def read_verified_source():
    contract=json.loads((P32/'source_contract.json').read_text())
    frozen=json.loads((P32/'source_fingerprint.json').read_text())
    expected=frozen['fingerprint']; engine=get_engine(); conn=engine.connect(); tx=conn.begin()
    try:
        conn.execute(text('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY'))
        before=dict(conn.execute(text(START_SQL)).mappings().one())
        schema=pd.read_sql(text(SCHEMA_SQL),conn).to_dict('records')
        schema_sha=hashlib.sha256(json.dumps(schema,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        pk=pd.read_sql(text(PK_SQL),conn).column_name.tolist()
        rows=pd.read_sql(text(ROWS_SQL),conn,params={'symbol':contract['symbol']}).to_dict('records')
        fp=canonical_fingerprints(rows)
        labels={field:sorted({str(x[field]) for x in rows}) for field in contract['observed_labels']}
        end=dict(conn.execute(text(END_SQL)).mappings().one())
        checks={'database':before['database_name']==frozen['database'],'schema':schema==contract['ordered_schema'] and schema_sha==frozen['schema_sha256'],'primary_key':pk==contract['primary_key'],'row_count':fp['row_count']==expected['row_count'],'first_date':fp['first_date']==expected['first_date'],'last_date':fp['last_date']==expected['last_date'],'date_key_sha256':fp['date_key_sha256']==expected['date_key_sha256'],'ordered_close_sha256':fp['ordered_close_sha256']==expected['ordered_close_sha256'],'labels':all(labels[k]==[v] for k,v in contract['observed_labels'].items()),'repeatable_read':end['isolation']=='repeatable read','read_only':end['read_only']=='on','same_snapshot':before['snapshot_id']==end['snapshot_id']}
        if not all(checks.values()): raise RuntimeError('Gate C source revalidation failed: '+json.dumps(checks,sort_keys=True))
        if before['database_name']!=frozen['database']: raise RuntimeError('wrong database')
        tx.commit()
    except Exception:
        tx.rollback(); conn.close(); engine.dispose(); raise
    conn.close(); engine.dispose()
    dates=[datestring(x['trade_date']) for x in rows]
    closes=np.asarray([float(x['close']) for x in rows],dtype=np.float64)
    return contract,frozen,rows,dates,closes,{'database':before['database_name'],'snapshot_id':before['snapshot_id'],'transaction_started_at':str(before['transaction_started_at']),'wall_clock_start':str(before['wall_clock_at_start']),'wall_clock_end':str(end['wall_clock_at_end']),'schema_sha256':schema_sha,'primary_key':pk,'fingerprint':fp,'labels':labels,'checks':checks}

def make_features_and_targets(dates,close,horizons):
    n=len(close); r=np.full(n,np.nan,dtype=np.float64); r[1:]=np.log(close[1:]/close[:-1]); sq=r*r
    # Exactly the four Phase32 feature identities, and no other feature columns.
    idx=np.arange(21,n,dtype=int)
    x=np.column_stack((sq[idx-1],np.asarray([np.mean(sq[t-5:t]) for t in idx]),np.asarray([np.mean(sq[t-20:t]) for t in idx]),np.asarray([np.std(sq[t-20:t],ddof=0) for t in idx])))
    if x.shape!=(n-21,4) or not np.isfinite(x).all(): raise ValueError('fixed feature panel shape/completeness failure')
    target_by_h={}; origin_dates_by_h={}; endpoint_dates_by_h={}
    for h in horizons:
        nh=n-21-h; origins=np.arange(21,21+nh,dtype=int)
        y=np.asarray([float(np.sum(sq[t+1:t+h+1])) for t in origins],dtype=np.float64)
        od=[dates[t] for t in origins]; ed=[dates[t+h] for t in origins]
        if len(y)!=nh or not np.isfinite(y).all() or (y<0).any() or len(set(od))!=len(od): raise ValueError(f'h={h} target support/key failure')
        target_by_h[h]=y; origin_dates_by_h[h]=od; endpoint_dates_by_h[h]=ed
    return r,sq,x,target_by_h,origin_dates_by_h,endpoint_dates_by_h

def segment(offsets,h,dates):
    offsets=np.asarray(offsets,dtype=int)
    source_idx=21+offsets
    end_idx=source_idx+h
    return {'n':int(len(offsets)),'source_row_indices':[int(source_idx[0]),int(source_idx[-1])] if len(source_idx) else [],'origin_dates':[dates[int(source_idx[0])],dates[int(source_idx[-1])]] if len(source_idx) else [],'target_end_dates':[dates[int(end_idx[0])],dates[int(end_idx[-1])]] if len(end_idx) else []}

def build_actual_folds(dates,fold_contract):
    result={}; failures=[]
    for hs,contract_h in fold_contract['horizons'].items():
        h=int(hs); nh=contract_h['eligible_origins']; bounds=contract_h['boundary_offsets']; actual_outer=[]
        if nh != len(dates)-21-h: failures.append(f'h{h} eligible-origin arithmetic mismatch')
        for j in range(3):
            b0=bounds[j]; b1=bounds[j+1]; train=np.arange(0,b0-h); purge=np.arange(b0-h,b0); val=np.arange(b0,b1); M=b0-h; c1=int(np.floor(.60*M)); c2=int(np.floor(.80*M))
            outer={'fold':j+1,'train':segment(train,h,dates),'purge':segment(purge,h,dates),'validation':segment(val,h,dates),'inner_folds':[],'offsets':{'train':[int(train[0]),int(train[-1])],'purge':[int(purge[0]),int(purge[-1])],'validation':[int(val[0]),int(val[-1])]}}
            inner_specs=[(np.arange(0,c1-h),np.arange(c1-h,c1),np.arange(c1,c2)),(np.arange(0,c2-h),np.arange(c2-h,c2),np.arange(c2,M))]
            for k,(it,ip,iv) in enumerate(inner_specs,1): outer['inner_folds'].append({'inner_fold':k,'train':segment(it,h,dates),'purge':segment(ip,h,dates),'validation':segment(iv,h,dates),'offsets':{'train':[int(it[0]),int(it[-1])],'purge':[int(ip[0]),int(ip[-1])],'validation':[int(iv[0]),int(iv[-1])]}})
            expected=contract_h['outer_folds'][j]
            for split in ('train','purge','validation'):
                if outer[split]!=expected[split]: failures.append(f'h{h} outer{j+1} {split} membership mismatch')
            for k in range(2):
                for split in ('train','purge','validation'):
                    if outer['inner_folds'][k][split]!=expected['inner_folds'][k][split]: failures.append(f'h{h} outer{j+1} inner{k+1} {split} membership mismatch')
            if len(train)<max(100,10*h) or len(val)<max(100,10*h): failures.append(f'h{h} outer{j+1} minimum support')
            if any(len(s['train'])<max(100,10*h) or len(s['validation'])<max(100,10*h) for s in outer['inner_folds']): failures.append(f'h{h} outer{j+1} inner minimum support')
            # Every training target ends strictly before the corresponding validation origin.
            first_val_source=21+int(val[0]);
            if (21+int(train[-1])+h)>=first_val_source: failures.append(f'h{h} outer{j+1} training label crosses validation')
            for inn in outer['inner_folds']:
                first_inner_val_source=21+int(inn['offsets']['validation'][0]); last_inner_train_source=21+int(inn['offsets']['train'][1])
                if last_inner_train_source+h>=first_inner_val_source: failures.append(f'h{h} outer{j+1} inner{inn["inner_fold"]} training label crosses validation')
            actual_outer.append(outer)
        result[hs]={'eligible_origins':nh,'boundary_offsets':bounds,'outer_folds':actual_outer}
    return result,failures

def main():
    run32=Path('reports/figures/2026-11-09_15-36-00_phase32_dxy_offline_readiness')
    gatea=json.loads((RUN/'gate_a_protocol_review.json').read_text()); gateb=json.loads((RUN/'gate_b_source_fingerprint.json').read_text()); gatebr=json.loads((RUN/'gate_b_independent_review.json').read_text())
    if gatea['status']!='GATE_A_PASS' or gateb.get('status')!='GATE_B_PASS' or gatebr.get('status')!='GATE_B_PASS': raise SystemExit('independent Gate A/B pass required')
    contract,frozen,rows,dates,close,source_tx=read_verified_source()
    target_contract=json.loads((run32/'target_contract.json').read_text()); feature_contract=json.loads((run32/'feature_panel_contract.json').read_text()); fold_contract=json.loads((run32/'fold_contract.json').read_text())
    horizons=target_contract['horizons']; r,sq,x,ys,ods,eds=make_features_and_targets(dates,close,horizons)
    actual_folds,failures=build_actual_folds(dates,fold_contract)
    # Hash only keyed derived values; no price observations or target row values are written.
    feat_lines=[]
    for j,source_idx in enumerate(range(21,len(dates))): feat_lines.append(dates[source_idx]+'\t'+'\t'.join(format(float(v),'.17g') for v in x[j])+'\n')
    target_hashes={}
    target_meta={}
    for h in horizons:
        target_hashes[str(h)]=digest_lines([od+'\t'+ed+'\t'+format(float(y),'.17g')+'\n' for od,ed,y in zip(ods[h],eds[h],ys[h])])
        y=ys[h];target_meta[str(h)]={'eligible_origins':len(y),'first_origin':ods[h][0],'last_origin':ods[h][-1],'first_target_end':eds[h][0],'last_target_end':eds[h][-1],'minimum':float(y.min()),'maximum':float(y.max()),'zero_count':int(np.sum(y==0)),'negative_count':int(np.sum(y<0)),'nonfinite_count':int(np.sum(~np.isfinite(y))),'target_sha256':target_hashes[str(h)]}
    feature_meta={'rows':int(len(x)),'columns':list(f['feature_id'] for f in feature_contract['features']),'nonfinite_count':int(np.sum(~np.isfinite(x))),'minimum_by_feature':[float(x[:,j].min()) for j in range(x.shape[1])],'maximum_by_feature':[float(x[:,j].max()) for j in range(x.shape[1])],'keyed_feature_panel_sha256':digest_lines(feat_lines),'values_persisted':False}
    if feature_meta['columns']!=[f['feature_id'] for f in feature_contract['features']]: failures.append('feature ID order mismatch')
    for h in horizons:
        if len(ys[h])!=target_contract['targets'][list(horizons).index(h)]['eligible_origins_arithmetic_count']: failures.append(f'h{h} target row count mismatch')
    membership={'schema_version':1,'classification':'GATE_C_REBUILT_FOLD_MEMBERSHIP','source_snapshot':source_tx,'source_key_sha256':source_tx['fingerprint']['date_key_sha256'],'horizons':actual_folds,'matches_phase32_exact_ranges':not failures,'failures':failures}
    (RUN/'gate_c_fold_membership.json').write_text(json.dumps(membership,indent=2)+'\n')
    audit={'schema_version':1,'gate_status':'GATE_C_PASS' if not failures else 'GATE_C_FAIL','classification':'UNVERIFIED_EXPLORATORY_REAL_DEVELOPMENT_SAMPLE','source_snapshot':source_tx,'phase32_source_fingerprint_match':True,'feature_panel':feature_meta,'target_summaries':target_meta,'target_end_keys_match_source_indices':True,'fold_contract_matches_phase32':not failures,'fold_membership_artifact':'gate_c_fold_membership.json','fold_failures':failures,'transform_fitting_performed_in_gate_c':False,'frozen_transform_policy':'fit imputer/scaler within the respective training fold only during Gate D; no global transform','no_model_fit_or_qlike_scored':True,'protected_holdout_labels_accessed':False,'sample_status':'previously_inspected development history; not untouched prospective or independent holdout','phase32_expected_feature_or_target_value_hashes':'none specified; Phase33 keyed digests are new integrity identifiers, not historical comparisons','feature_formulas':feature_contract['features'],'target_formulas':target_contract['targets'],'source_code_hashes':json.loads((RUN/'gate_a_dependency_hashes.json').read_text())['files']}
    (RUN/'gate_c_causal_contract.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps({'gate_c_status':audit['gate_status'],'source_snapshot':source_tx['snapshot_id'],'feature_rows':len(x),'feature_sha256':feature_meta['keyed_feature_panel_sha256'],'targets':target_meta,'fold_failures':failures},indent=2))
    if failures: raise SystemExit(3)
if __name__=='__main__': main()
