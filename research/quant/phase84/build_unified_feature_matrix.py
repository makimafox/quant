"""As-of align Phase84 descriptive features under explicit lag scenarios; never build labels."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'research/quant/phase84'
FEATURES=BASE/'feature_matrices'
FEATURES.mkdir(exist_ok=True)
SNAPSHOT='787:787:'
SCENARIOS={
 'primary_assumption': {'market_days':1,'macro_daily_days':1,'cpi_days':45,'cot_days':6},
 'sensitivity_lag_plus': {'market_days':2,'macro_daily_days':2,'cpi_days':60,'cot_days':8},
}

def digest(path:Path)->str: return hashlib.sha256(path.read_bytes()).hexdigest()
def read_csv(rel): return pd.read_csv(ROOT/rel)
def align(left,right,left_key,right_key,columns):
    l=left.sort_values(left_key).copy(); r=right.sort_values(right_key).copy()
    return pd.merge_asof(l,r[[right_key,*columns]],left_on=left_key,right_on=right_key,direction='backward',allow_exact_matches=True).drop(columns=[right_key])
def build(lags):
    m=read_csv('research/quant/phase84/agents/market/market_feature_matrix.csv')
    xau=m[m.symbol=='XAUUSD'].drop(columns=['symbol']).copy()
    xau['trade_date']=pd.to_datetime(xau.trade_date)
    xau=xau.rename(columns={c:f'xau__{c}' for c in xau if c!='trade_date'})
    left=xau.sort_values('trade_date')
    family={"market":[c for c in left if c!='trade_date']}
    # Other markets are joined only after a date lag, so same-date bar completion is not assumed.
    for sym in sorted(m.symbol.unique()):
        if sym=='XAUUSD': continue
        r=m[m.symbol==sym].drop(columns=['symbol']).copy(); r['trade_date']=pd.to_datetime(r.trade_date)
        r['assumed_available_date']=r.trade_date+pd.to_timedelta(lags['market_days'],unit='D')
        cols=[c for c in r if c not in ('trade_date','assumed_available_date')]
        r=r.rename(columns={c:f'{sym.replace("^","idx_")}__{c}' for c in cols})
        pref=[f'{sym.replace("^","idx_")}__{c}' for c in cols]
        left=align(left,r,'trade_date','assumed_available_date',pref)
        family[f'market:{sym}']=pref
    # Synchronized XAU/XAG features are made available only after the assumed lag.
    x=read_csv('research/quant/phase84/agents/cot_cross_asset/cross_asset_feature_matrix.csv')
    x['trade_date']=pd.to_datetime(x.trade_date); x['assumed_available_date']=x.trade_date+pd.to_timedelta(lags['market_days'],unit='D')
    xcols=[c for c in x if c not in ('trade_date','assumed_available_date','availability_status')]
    x=x.rename(columns={c:f'cross_asset__{c}' for c in xcols}); xcols=[f'cross_asset__{c}' for c in xcols]
    left=align(left,x,'trade_date','assumed_available_date',xcols); family['cross_asset']=xcols
    # Each macro series receives its own explicit assumed lag; observation dates are not release timestamps.
    macro=read_csv('research/quant/phase84/agents/macro/macro_feature_matrix_snapshot_787.csv')
    macro['observation_timestamp']=pd.to_datetime(macro.observation_timestamp)
    mcols=[c for c in macro if c not in ('dataset_id','series_id','observation_timestamp','source_snapshot_id','availability_status')]
    for series in sorted(macro.series_id.unique()):
        r=macro[macro.series_id==series].copy()
        days=lags['cpi_days'] if series=='CPIAUCSL' else lags['macro_daily_days']
        r['assumed_available_date']=r.observation_timestamp+pd.to_timedelta(days,unit='D')
        r=r.rename(columns={c:f'macro_{series}__{c}' for c in mcols})
        cols=[f'macro_{series}__{c}' for c in mcols]
        left=align(left,r,'trade_date','assumed_available_date',cols); family[f'macro:{series}']=cols
    # Reuse three prior descriptive macro transforms only after verifying their source hash and exact snapshot.
    prior_path=ROOT/'research/quant/phase83/agents/macro/macro_candidate_matrix_787.csv'
    prior_manifest=json.loads((ROOT/'research/quant/phase83/agents/macro/candidate_manifest.json').read_text())
    current_hash=json.loads((BASE/'snapshot_manifest.json').read_text())['relation_hashes_sha256']['public.macro_indicators']
    if prior_manifest['source']['snapshot_id']!=SNAPSHOT or prior_manifest['source']['content_sha256']!=current_hash:
        raise RuntimeError('Prior macro transform source does not match the Phase84 snapshot; refusing cross-snapshot join.')
    prior=pd.read_csv(prior_path); prior=prior[prior.source_snapshot_id.eq(SNAPSHOT)].copy(); prior['obs_date']=pd.to_datetime(prior.obs_date)
    for series,feature,days_key in [('CPIAUCSL','macro_cpi_yoy_12','cpi_days'),('DFF','macro_level_zscore_prior_60','macro_daily_days'),('DFII10','macro_level_zscore_prior_60','macro_daily_days'),('DFF','macro_real_yield_minus_fed_funds','macro_daily_days')]:
        r=prior[prior.series_id.eq(series)][['obs_date',feature]].dropna(subset=[feature]).copy()
        r['assumed_available_date']=r.obs_date+pd.to_timedelta(lags[days_key],unit='D')
        cname=f'macro_{series}__{feature}'
        r=r.rename(columns={feature:cname})
        left=align(left,r,'trade_date','assumed_available_date',[cname]); family[f'macro_extra:{series}:{feature}']=[cname]
    cot=read_csv('research/quant/phase84/agents/cot_cross_asset/cot_feature_matrix.csv')
    cot['report_date']=pd.to_datetime(cot.report_date); cot['assumed_available_date']=cot.report_date+pd.to_timedelta(lags['cot_days'],unit='D')
    ccols=[c for c in cot if c not in ('commodity','market_name','report_date','source','availability_status','assumed_available_date')]
    cot=cot.rename(columns={c:f'cot__{c}' for c in ccols}); ccols=[f'cot__{c}' for c in ccols]
    left=align(left,cot,'trade_date','assumed_available_date',ccols); family['cot']=ccols
    left.insert(0,'snapshot_id',SNAPSHOT)
    left['predictive_eligible']=False
    return left,family

def summarize(frame,family):
    feats=[c for cols in family.values() for c in cols]
    counts={name:{'features':len(cols),'non_null_feature_values':int(frame[cols].notna().sum().sum()),'feature_value_slots':int(len(frame)*len(cols)),'features_with_any_values':sum(bool(frame[c].notna().any()) for c in cols),'complete_rows':int(frame[cols].notna().all(axis=1).sum())} for name,cols in family.items()}
    return {'rows':len(frame),'feature_count':len(feats),'feature_families':counts,'complete_rows_all_features':int(frame[feats].notna().all(axis=1).sum())}

def main():
    out={}; manifests={}
    for family,scenario in SCENARIOS.items():
        frame,groups=build(scenario); rel=f'research/quant/phase84/feature_matrices/xauusd_features_{family}.csv'; path=ROOT/rel
        frame.to_csv(path,index=False,float_format='%.12g')
        out[family]={'path':rel,'sha256':digest(path),'bytes':path.stat().st_size,'lags':scenario,**summarize(frame,groups)}
    for rel in [
      'research/quant/phase84/agents/market/market_feature_matrix.csv',
      'research/quant/phase84/agents/macro/macro_feature_matrix_snapshot_787.csv',
      'research/quant/phase84/agents/cot_cross_asset/cot_feature_matrix.csv',
      'research/quant/phase84/agents/cot_cross_asset/cross_asset_feature_matrix.csv',
      'research/quant/phase83/agents/macro/macro_candidate_matrix_787.csv',
      'research/quant/phase83/agents/macro/candidate_manifest.json',
      'research/quant/phase84/timing_assumptions.json']:
      manifests[rel]=digest(ROOT/rel)
    manifest={'phase':84,'status':'DESCRIPTIVE_ASOF_FEATURE_MATRICES_ONLY_NO_TARGETS','snapshot_id':SNAPSHOT,'relation_hashes':json.loads((BASE/'snapshot_manifest.json').read_text())['relation_hashes_sha256'],'assumption_scenarios':out,'input_sha256':manifests,'alignment_rule':'Backward as-of join on assumed availability date <= XAUUSD trade date. No future observations; cross-asset rows are lagged at least 1 calendar day.','cross_phase_reuse':'Three descriptive Phase83 macro transforms were reused only after Phase83 snapshot ID and raw relation SHA-256 matched the fresh Phase84 macro source hash. No prior prediction/target/result matrix was joined.','target_column_created':False,'empirical_training_performed':False,'predictive_eligible':False,'lag_choice_note':'Both named scenarios are preserved; coverage is reported for each. No scenario is selected based on predictive outcomes or a full-cohort performance screen.'}
    (BASE/'feature_matrix_alignment_diagnostics.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({k:{x:v[x] for x in ('rows','feature_count','complete_rows_all_features')} for k,v in out.items()},indent=2))
if __name__=='__main__': main()
