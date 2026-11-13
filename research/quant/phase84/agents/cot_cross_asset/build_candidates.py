"""Build Phase84 within-family COT and XAU/XAG descriptive features."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import pandas as pd
from sqlalchemy import text
from quant.data.warehouse import get_engine
from quant.eda.features.contracts import _frame_digest
from research.quant.phase84.agents.cot_cross_asset.candidates import build_cot_candidates, build_cross_asset_candidates

ROOT=Path(__file__).resolve().parents[5]
OUT=Path(__file__).resolve().parent
INV=ROOT/'research/quant/phase84/warehouse_inventory.json'
SNAP=ROOT/'research/quant/phase84/snapshot_manifest.json'
TABLES={"cot_positioning":("commodity, market_name, report_date","public.cot_positioning"),"market_prices":("symbol, trade_date","public.market_prices")}

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def load():
    inventory=json.loads(INV.read_text()); expected=json.loads(SNAP.read_text())['relation_hashes_sha256']
    frames={}; engine=get_engine()
    with engine.connect() as conn:
        conn.exec_driver_sql('BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY')
        state=conn.execute(text("SELECT current_database() AS database, current_setting('transaction_read_only') AS read_only, txid_current_snapshot()::text AS snapshot_id, transaction_timestamp() AS started_at")).mappings().one()
        if state['read_only']!='on': raise RuntimeError('source query transaction is not read-only')
        for table,(order,relation) in TABLES.items():
            frame=pd.read_sql(text(f'SELECT * FROM {relation} ORDER BY {order}'),conn)
            digest=_frame_digest(frame)
            if digest!=expected[relation]: raise RuntimeError(f'{relation} source hash mismatch: {digest}')
            meta=next(x for x in inventory['relations'] if x['dataset_id']==relation)
            if len(frame)!=meta['row_count']: raise RuntimeError(f'{relation} row-count mismatch')
            frames[table]=frame
        conn.rollback()
    return frames,dict(state),expected

def quality(frame):
    result={}
    for col in frame.columns:
        if col in {'commodity','market_name','report_date','source','trade_date','availability_status'}: continue
        x=pd.to_numeric(frame[col],errors='coerce')
        result[col]={'nonmissing':int(x.notna().sum()),'missing':int(x.isna().sum()),'min':float(x.min()) if x.notna().any() else None,'max':float(x.max()) if x.notna().any() else None}
    return result

def main():
    frames,state,hashes=load()
    cot=build_cot_candidates(frames['cot_positioning'])
    cross=build_cross_asset_candidates(frames['market_prices'])
    cotp=OUT/'cot_feature_matrix.csv'; crossp=OUT/'cross_asset_feature_matrix.csv'
    cot.to_csv(cotp,index=False,float_format='%.12g'); cross.to_csv(crossp,index=False,float_format='%.12g')
    candidates=[]
    formulas={
      'cot_commercial_net_share':'(commercial_long-commercial_short)/open_interest',
      'cot_noncommercial_net_share':'(noncommercial_long-noncommercial_short)/open_interest',
      'cot_nonreportable_net_share':'(nonreportable_long-nonreportable_short)/open_interest',
      'cot_noncommercial_spread_share':'noncommercial_spread/open_interest',
      'cot_spec_minus_commercial_share':'cot_noncommercial_net_share-cot_commercial_net_share',
      'cot_commercial_net_share_change_4reports':'share_t-share_(t-4)',
      'cot_noncommercial_net_share_change_4reports':'share_t-share_(t-4)',
      'cot_noncommercial_share_acceleration_4reports':'delta4_t-delta4_(t-4)',
      'cot_nonreportable_net_share_change_4reports':'share_t-share_(t-4)',
      'cot_noncommercial_share_robust_z_prior52':'(share_t-median(share_(t-52:t-1)))/(1.4826*MAD_prior52)',
      'cot_commercial_share_robust_z_prior52':'(share_t-median(share_(t-52:t-1)))/(1.4826*MAD_prior52)',
      'cot_stored_vs_recomputed_spec_share':'stored_net_speculative_position/OI - (noncommercial_long-noncommercial_short)/OI',
      'xau_minus_xag_log_return':'log_return_XAUUSD_t-log_return_XAGUSD_t',
      'xau_minus_xag_cumulative_log_return_5':'log(XAU_t/XAU_(t-5))-log(XAG_t/XAG_(t-5))',
      'xau_minus_xag_cumulative_log_return_20':'log(XAU_t/XAU_(t-20))-log(XAG_t/XAG_(t-20))',
      'xau_xag_return_correlation_20':'rolling_corr(log_return_XAU,log_return_XAG,20 common returns)',
      'xau_xag_return_correlation_60':'rolling_corr(log_return_XAU,log_return_XAG,60 common returns)',
      'xau_minus_xag_volatility_20':'rolling_std(log_return_XAU,20)-rolling_std(log_return_XAG,20)',
      'xau_xag_relative_price_log_ratio':'log(XAUUSD_close/XAGUSD_close)',
    }
    for family,frame in [('cot',cot),('cross_asset',cross)]:
      for c in frame.columns:
        if c in {'commodity','market_name','report_date','source','trade_date','availability_status'}: continue
        candidates.append({'feature_id':c,'family':family,'formula':formulas[c],'predictive_eligible':False,'availability_status':'DESCRIPTIVE_ONLY_TIMING_UNVERIFIED','snapshot_id':'787:787:'})
    manifest={'phase':84,'agent':'C_COT_AND_CROSS_ASSET_FEATURES','status':'DESCRIPTIVE_FEATURES_BUILT; NO_TARGETS_OR_MODELS','snapshot_id':'787:787:','generated_at_utc':pd.Timestamp.now(tz='UTC').isoformat(),'transaction':{'read_only':state['read_only']=='on','query_snapshot_id':state['snapshot_id'],'started_at_utc':state['started_at'].isoformat(),'snapshot_id_match':'Source relation content SHA-256 and row counts match the frozen Phase84 inventory; query transaction identifier is recorded separately.'},'source_relation_hashes':{'public.cot_positioning':hashes['public.cot_positioning'],'public.market_prices':hashes['public.market_prices']},'source_inventory_sha256':sha(INV),'snapshot_manifest_sha256':sha(SNAP),'raw_rows_exported':False,'candidate_count':len(candidates),'candidates':candidates,'timing_assumptions':{'cot':'Feature calculations use report_date ordering only. Publication/release/receipt and revision clocks are unknown; no decision-time availability is claimed.','cross_asset':'Features use exact common trade_date rows and trailing observations. Exchange synchronization, bar close/completion, and first availability are unverified.','decision_time':'After each market source bar closes only as an explicit hypothetical convention; not verified historically.'},'quality':{'cot':quality(cot),'cross_asset':quality(cross)},'outputs':{cotp.name:{'rows':len(cot),'sha256':sha(cotp)},crossp.name:{'rows':len(cross),'sha256':sha(crossp)}},'code_sha256':{p.name:sha(p) for p in (OUT/'candidates.py',OUT/'build_candidates.py',OUT/'test_candidates.py')},'excluded_features':['No COT-market merged vector because COT release time is unknown.','No data from derived feature table/view because they lack independent model-use authorization and duplicate source-derived features.'],'limitations':['Feature engineering and descriptive quality only; owner attestation does not authorize model fitting or scoring.','COT availability unknown; report_date is not release/publication/first-availability time.','Market decision times and synchronized cross-asset availability unknown.','No targets, model scores, predictions, feature importance, or winner were generated.']}
    (OUT/'candidate_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'snapshot_id':manifest['snapshot_id'],'candidates':len(candidates),'outputs':manifest['outputs']},indent=2))
if __name__=='__main__': main()
