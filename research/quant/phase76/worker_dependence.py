"""Dependence-aware descriptive validation for Phase 76 (no prediction)."""
from __future__ import annotations
import csv, hashlib, json, math, random
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path('.')
BASE = ROOT / 'research/features/matrices/2026-11-13_snapshot_783'
OUT = ROOT / 'research/quant/phase76/dependence_validation.json'
PH75 = json.loads((ROOT/'research/quant/phase75/reproducibility_manifest.json').read_text())
FILES = {'market_prices':'market_prices.csv','macro_indicators':'macro_indicators.csv','cot_positioning':'cot_positioning.csv'}

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def load(name):
    with (BASE/FILES[name]).open(newline='') as f:
        rows=list(csv.DictReader(f))
    for row in rows:
        for k,v in list(row.items()):
            if k.endswith('@1.0.0'):
                try: row[k]=float(v) if v not in ('',None) else math.nan
                except: row[k]=math.nan
    return rows

def corr(x,y):
    n=len(x)
    if n<3:return None
    mx=sum(x)/n; my=sum(y)/n
    vx=sum((v-mx)**2 for v in x); vy=sum((v-my)**2 for v in y)
    if vx<=0 or vy<=0:return None
    return sum((a-mx)*(b-my) for a,b in zip(x,y))/math.sqrt(vx*vy)

def acf_at(vals, lag):
    x=vals[:-lag] if lag else vals; y=vals[lag:] if lag else vals
    pairs=[(a,b) for a,b in zip(x,y) if math.isfinite(a) and math.isfinite(b)]
    return corr([p[0] for p in pairs],[p[1] for p in pairs]),len(pairs)

def clean_group(rows,col):
    return [r[col] if isinstance(r[col],float) else math.nan for r in rows]

def q(v,p):
    v=sorted(v)
    if not v:return None
    i=(len(v)-1)*p; lo=int(i); hi=min(lo+1,len(v)-1)
    return v[lo]+(v[hi]-v[lo])*(i-lo)

def moving_block_ci(vals, lag=1, block=20, B=300, seed=71276):
    # Preserve original missing values via contiguous block resampling. Bootstrap is
    # conditional on this observed sequence and is not a model for regime shifts.
    rng=random.Random(seed+block); n=len(vals); k=math.ceil(n/block); stats=[]
    starts=list(range(n))
    for _ in range(B):
        samp=[]
        for __ in range(k):
            s=rng.choice(starts)
            samp.extend(vals[(s+j)%n] for j in range(block))
        samp=samp[:n]
        r,_=acf_at(samp,lag)
        if r is not None:stats.append(r)
    return {'replicates':B,'valid_replicates':len(stats),'block_length_rows':block,'lower_2_5':q(stats,.025),'median':q(stats,.5),'upper_97_5':q(stats,.975)}

def row_stats(rows, col):
    vals=clean_group(rows,col); finite=[v for v in vals if math.isfinite(v)]
    n=len(vals); out={'rows':n,'observed':len(finite),'missing':n-len(finite),'acf':{}}
    for lag in (1,5,20):
        r,c=acf_at(vals,lag); out['acf'][str(lag)]={'estimate':r,'pairwise_n':c}
    # Chronological segments are split by source row index, preserving missing slots.
    mid=n//2; seg=[]
    for label,part in [('first_half',vals[:mid]),('second_half',vals[mid:])]:
        r,c=acf_at(part,1); seg.append({'segment':label,'rows':len(part),'observed':sum(math.isfinite(v) for v in part),'lag1_acf':r,'pairwise_n':c})
    out['chronological_halves']=seg
    # Sensitivity to tail observations: raw estimate compared to winsorized 1/99;
    # this changes estimand and is only a sensitivity check.
    if len(finite)>10:
        lo,hi=q(finite,.01),q(finite,.99)
        w=[min(max(v,lo),hi) if math.isfinite(v) else math.nan for v in vals]
        rw,cw=acf_at(w,1); rr,cr=acf_at(vals,1)
        out['tail_sensitivity_winsor_1_99']={'raw_lag1_acf':rr,'winsorized_lag1_acf':rw,'raw_pairwise_n':cr,'winsorized_pairwise_n':cw,'cutoffs':[lo,hi], 'interpretation':'Sensitivity to marginal extremes; winsorization changes the descriptive estimand and is not a correction.'}
    # Bartlett-style ESS heuristic over 100 source-row lags, valid only as rough summary
    # with stationary finite-variance process assumptions and contiguous data.
    acfs=[]
    for lag in range(1,min(100,n-1)+1):
        r,_=acf_at(vals,lag)
        if r is None: break
        acfs.append(r)
    ess=n/(1+2*sum(acfs)) if acfs and (1+2*sum(acfs))>0 else None
    out['effective_sample_size_heuristic']={'estimate':max(1,min(n,ess)) if ess is not None else None,'acf_lags_used':len(acfs),'method':'n / (1 + 2*sum(rho_k), k=1..100 or first undefined lag)','limitations':'Truncated Bartlett heuristic, not a confidence interval; highly sensitive to nonstationarity, missingness, and truncation, and is not inferential ESS.'}
    return vals,out

# Verify Phase75-referenced matrix inputs against current hashes and snapshot manifest.
expected=PH75['inputs_sha256']
checks={}
for key,fn in FILES.items():
    rel=f'research/features/matrices/2026-11-13_snapshot_783/{fn}'
    actual=sha(BASE/fn); prior=expected.get(rel)
    checks[rel]={'phase75_sha256':prior,'current_sha256':actual,'match':actual==prior}
manifest=json.loads((BASE/'manifest.json').read_text())
assert all(v['match'] for v in checks.values()), 'Source hash mismatch; halt analysis'
assert all(m.get('source_snapshot_id')=='783:783:' for m in manifest['matrices'].values())

all_results={}; selected=[]
for ds in FILES:
    rows=load(ds); rows.sort(key=lambda r:(r['instrument_id'],r['observation_timestamp']))
    features=[k for k in rows[0] if k.endswith('@1.0.0')]
    all_results[ds]={}
    groups={}
    for r in rows: groups.setdefault(r['instrument_id'],[]).append(r)
    for instrument, gr in groups.items():
        all_results[ds][instrument]={}
        for f in features:
            vals,stats=row_stats(gr,f)
            all_results[ds][instrument][f]=stats
            if (ds=='market_prices' and f in ('realized_volatility_20@1.0.0','parkinson_volatility_20@1.0.0','garman_klass_volatility_20@1.0.0')) or (ds=='macro_indicators' and f in ('macro_change_volatility_20@1.0.0','macro_change_directional_balance_20@1.0.0')) or (ds=='cot_positioning' and f=='cot_net_position_share@1.0.0'):
                # Three block scales show uncertainty sensitivity; report selected main rolling measures
                if f in ('realized_volatility_20@1.0.0','macro_change_volatility_20@1.0.0','cot_net_position_share@1.0.0'):
                    bs=[moving_block_ci(vals,1,b) for b in (20,40,80)]
                    selected.append({'dataset':ds,'instrument_id':instrument,'feature':f,'source_rows':len(vals),'observed':sum(math.isfinite(v) for v in vals),'raw_lag1_acf':stats['acf']['1']['estimate'],'block_bootstrap_lag1_acf':bs,'interpretation':'Exploratory percentile moving-block bootstrap over source-row order; intervals describe resampling uncertainty conditional on observed sequence, with block length sensitivity. Not IID intervals and not evidence of stationarity.'})

result={
 'phase':76,'generated_at_utc':datetime.now(timezone.utc).isoformat(),
 'scope':'Independent dependence-aware descriptive validation of authorized Phase75 feature matrices; no warehouse access, writes, external data, targets, models, or predictive operation.',
 'provenance':{'phase75_reproducibility_manifest':'research/quant/phase75/reproducibility_manifest.json','phase75_manifest_sha256':sha(ROOT/'research/quant/phase75/reproducibility_manifest.json'),'source_hash_checks':checks,'snapshot_id':manifest.get('database_snapshot_id'),'authorization_status':'OWNER_ATTESTED internal descriptive research; vendor/provider terms not independently verified','availability_status':'HISTORICAL_DESCRIPTIVE_ONLY; first availability unverified'},
 'protocol':{'primary_lags_stored_rows':[1,5,20],'segment_split':'chronological source-row halves within each instrument/series, missing positions retained','tail_sensitivity':'winsorize at empirical 1st and 99th percentile, compare lag1 only','uncertainty':'moving-block bootstrap percentile intervals for selected lag1 ACFs; 300 circular block resamples at lengths 20,40,80; fixed deterministic seeds','multiple_comparisons':'descriptive estimates only; no p-values or significance claims; broad family of features/lags makes retrospective thresholding inappropriate','pooling':'none across instruments, datasets, or series'},
 'aggregate_scope':{'dataset_row_counts':{name:len(load(name)) for name in FILES},'instrument_counts':{name:len(set(r['instrument_id'] for r in load(name))) for name in FILES},'feature_count':sum(len([k for k in load(n)[0] if k.endswith('@1.0.0')]) for n in FILES)},
 'instrument_level_diagnostics':all_results,
 'block_bootstrap_selected':selected,
 'scientific_assessment':{'observed':'Rolling 20-row market volatility and macro dispersion features show strong adjacent-row persistence in the Phase75 descriptive results; persistence varies by feature and series. These are feature-level estimates, not estimates of underlying return persistence.','uncertainty':'Naive IID ACF intervals would be invalid for overlapping rolling features and serially dependent observations. Moving-block bootstrap sensitivity is provided, but block bootstrap validity depends on approximate local stationarity/mixing and block length; it does not isolate mechanical overlap from underlying process persistence.','effective_sample_size':'Reported per instrument/feature as rough truncated Bartlett heuristic only; do not interpret as an exact independent sample count.','extremes':'Winsorization diagnostics show sensitivity to tail observations but change the estimand. They cannot establish whether tails are errors or genuine events.','heterogeneity':'All features retained separately by instrument/series; no pooled cross-instrument statistic is used. Chronological halves are descriptive and may contain unequal regimes/coverage.','multiple_testing':'No tests or selected significance claims. Large exploratory feature-by-lag family creates multiplicity concerns; Phase76 results remain descriptive.','limitations':['Observation timestamp is not verified source publication/availability time.','Market bars use irregular trading dates; lag counts source observations, not calendar duration.','Macro series have different native cadence and source rows.','COT reports are sparse; block bootstrap intervals may be unstable and depend strongly on block length.','Moving block bootstrap is only sensitivity analysis, not a formal guarantee for nonstationary series.','Underlying source inputs needed to isolate rolling-feature overlap are outside this worker analysis.']},
 'reproducibility':{'script':'research/quant/phase76/worker_dependence.py','command':'.venv/bin/python research/quant/phase76/worker_dependence.py','runtime_seconds_note':'Not instrumented','deterministic_seed_base':71276,'bootstrap_replicates':300}
}
OUT.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
print(json.dumps({'output':str(OUT),'selected_bootstrap_series':len(selected),'source_hashes_match':all(x['match'] for x in checks.values())}))
