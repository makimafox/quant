import csv, json, math, hashlib, subprocess, sys
from pathlib import Path
from datetime import datetime, timezone
root=Path('/Users/taechin_kittikraisak/Documents/GitHub/quant')
source=root/'research/features/matrices/2026-11-13_snapshot_783/market_prices.csv'
out=Path(sys.argv[1]) if len(sys.argv)>1 else root/'research/quant/phase75/market_temporal_analysis.json'
out.parent.mkdir(parents=True,exist_ok=True)
sha=lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
with source.open(newline='') as f:
    rows=list(csv.DictReader(f))
features=[k for k in rows[0] if k.endswith('@1.0.0')]

def num(v):
    try:
        x=float(v)
        return x if math.isfinite(x) else None
    except (TypeError,ValueError): return None

def quantile(xs,q):
    if not xs:return None
    xs=sorted(xs); pos=(len(xs)-1)*q; lo=int(pos); hi=min(lo+1,len(xs)-1); return xs[lo]+(xs[hi]-xs[lo])*(pos-lo)

def acf(vals,lag):
    pairs=[(vals[i],vals[i-lag]) for i in range(lag,len(vals)) if vals[i] is not None and vals[i-lag] is not None]
    if len(pairs)<3:return None,len(pairs)
    a=[x for x,y in pairs]; b=[y for x,y in pairs]
    ma=sum(a)/len(a); mb=sum(b)/len(b)
    va=sum((x-ma)**2 for x in a); vb=sum((y-mb)**2 for y in b)
    if va==0 or vb==0:return None,len(pairs)
    return sum((x-ma)*(y-mb) for x,y in pairs)/math.sqrt(va*vb),len(pairs)
by={}
for r in rows: by.setdefault(r['instrument_id'],[]).append(r)
for sym in by: by[sym].sort(key=lambda r:r['observation_timestamp'])
summary={}
for feat in features:
    xs=[num(r[feat]) for r in rows]; valid=[x for x in xs if x is not None]
    summary[feat]={'rows':len(rows),'observed':len(valid),'missing':len(rows)-len(valid),'missing_fraction':(len(rows)-len(valid))/len(rows),'mean':sum(valid)/len(valid) if valid else None,'sd_sample':(sum((x-sum(valid)/len(valid))**2 for x in valid)/(len(valid)-1))**.5 if len(valid)>1 else None,'quantiles':{str(q):quantile(valid,q) for q in [0,.01,.25,.5,.75,.99,1]}}
acf_results={}
for feat in features:
    for lag in (1,5,20):
        vals=[]
        ns=[]
        for sym,rs in by.items():
            seq=[num(r[feat]) for r in rs]
            c,n=acf(seq,lag)
            if c is not None: vals.append(c); ns.append(n)
        acf_results.setdefault(feat,{})[str(lag)]={'instrument_count':len(vals),'pairwise_n_total':sum(ns),'instrument_acf_mean':sum(vals)/len(vals) if vals else None,'instrument_acf_median':quantile(vals,.5),'instrument_acf_q25':quantile(vals,.25),'instrument_acf_q75':quantile(vals,.75)}
# Volatility proxy dependence and same-row descriptive association with market features.
vol='realized_volatility_20@1.0.0'
cond={}
for feature in features:
    pairs=[]
    for r in rows:
        a,b=num(r.get(vol)),num(r.get(feature))
        if a is not None and b is not None:pairs.append((a,b))
    if len(pairs)>2:
        a=[x for x,y in pairs]; b=[y for x,y in pairs]; ma=sum(a)/len(a);mb=sum(b)/len(b); va=sum((x-ma)**2 for x in a);vb=sum((y-mb)**2 for y in b)
        corr=sum((x-ma)*(y-mb) for x,y in pairs)/math.sqrt(va*vb) if va and vb else None
    else:corr=None
    cond[feature]={'paired_n':len(pairs),'pearson_with_realized_volatility_same_row':corr}
# Snapshot and provenance details.
try: revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
except Exception: revision=None
result={
 'phase':'75','track':'A_DESCRIPTIVE_QUANT_RESEARCH','dataset':'market feature matrix only; no warehouse query','dataset_id':'public.market_prices','instrument_count':len(by),'row_count':len(rows),'date_range':{'start':min(r['observation_timestamp'] for r in rows),'end':max(r['observation_timestamp'] for r in rows)},
 'source':{'path':str(source.relative_to(root)),'sha256':sha(source),'snapshot_id':rows[0].get('source_snapshot_id'),'availability_statuses':sorted({r['availability_status'] for r in rows}),'authorization_basis':'snapshot manifest says OWNER_ATTESTED internal research; terms not independently verified','historical_first_availability':'UNVERIFIED'},
 'hypotheses':[
  {'id':'MKT-TEMP-PERSIST-01','mechanism':'Overlapping rolling volatility and path metrics may exhibit persistence; observed autocorrelation may be partly mechanical due to shared input windows.','null':'No cross-instrument temporal persistence at the specified row lags.','alternative':'Positive persistence across adjacent stored rows.','scope':'descriptive only; no target or prediction.'},
  {'id':'MKT-VOL-ASSOC-02','mechanism':'Same-row OHLC summaries may co-vary with the realized-volatility proxy.','null':'No linear contemporaneous association in the stored feature rows.','alternative':'Nonzero cross-sectional pooled contemporaneous association.','scope':'descriptive association only; no causal/predictive interpretation.'}],
 'methods':{'ordering':'sort by instrument_id and observation_timestamp; no cross-instrument joining','acf':'For each instrument and lag k in [1,5,20] stored rows, compute Pearson correlation over pairwise finite feature observations at t and t-k; summarize across instruments, unweighted.','same_row_association':'Pooled Pearson correlation with realized_volatility_20; purely contemporaneous descriptive comparison.','summary_statistics':'Observed values only; missing values excluded; linear-interpolated empirical quantiles.','multiple_testing':'Exploratory; no inferential p-values; 9 features x 3 lags plus associations.'},
 'feature_distributions':summary,'temporal_dependence':acf_results,'same_row_volatility_association':cond,
 'interpretation_limitations':['Rows are date-indexed but source bar completion/availability is not verified.','Rolling features with 20-row dependency have overlapping windows, so autocorrelation is not evidence of an independent persistent process.','Rows are irregular trading dates; lags count stored rows, not calendar days.','Pooled correlations can mix instruments and regimes; no causal or predictive inference.','Unbalanced instrument coverage and feature missingness affect cross-instrument summaries.','Provider rights are owner-attested only; no claim of provider-term clearance.'],
 'reproducibility':{'command':f'.venv/bin/python research/quant/phase75/analyze_market.py /tmp/phase75_market_temporal_analysis_replay.json','code_path':'research/quant/phase75/analyze_market.py','python_version':subprocess.check_output(['python','--version'],text=True).strip(),'dependencies':'Python standard library only','code_revision':revision,'generated_at_utc':datetime.now(timezone.utc).isoformat(),'source_sha256':sha(source)}
}
if out.exists(): raise SystemExit('Refusing to overwrite existing result: '+str(out))
out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
print(json.dumps({'output':str(out),'rows':len(rows),'instruments':len(by),'features':features,'sha256':sha(out),'acf':acf_results},indent=2))
