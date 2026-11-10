"""Second-person review replay, independent of producer and Track A modules."""
import csv, hashlib, json, math, platform, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
P=ROOT/'reports/figures/2026-11-09_10-36-00_phase28_2_gspc_variance_execution'
CSV=P/'paired_forecasts.csv'; FOLD=P/'fold_metrics.csv'; RESULT=P/'model_results.json'
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def q(y,f):
    y=float(y); f=float(f)
    if not math.isfinite(y) or y<0 or not math.isfinite(f) or f<=0: raise ValueError('invalid QLIKE support')
    z=max(f,1e-12)
    return math.log(z)+y/z
with CSV.open(newline='',encoding='utf-8') as handle:
    rd=csv.DictReader(handle); cols=rd.fieldnames; rows=list(rd)
assert cols==['horizon','outer_fold','origin_date','target_end_date','actual_rv','ridge_forecast','ewma_forecast','ridge_qlike','ewma_qlike','delta_ridge_minus_ewma']
by_h=defaultdict(list); by_hf=defaultdict(list); keyset=set(); errors={k:[] for k in ['ridge','ewma','delta']}
for r in rows:
    key=(int(r['horizon']),int(r['outer_fold']),r['origin_date'],r['target_end_date'])
    assert key not in keyset; keyset.add(key)
    y=float(r['actual_rv']); rf=float(r['ridge_forecast']); ef=float(r['ewma_forecast'])
    a=q(y,rf); b=q(y,ef); d=a-b
    saved={'ridge':float(r['ridge_qlike']),'ewma':float(r['ewma_qlike']),'delta':float(r['delta_ridge_minus_ewma'])}
    for name,actual in [('ridge',a),('ewma',b),('delta',d)]:
        err=abs(actual-saved[name]); errors[name].append((err,key,saved[name],actual))
    record={'ridge':a,'ewma':b,'delta':d}; h=key[0]; f=key[1]
    by_h[h].append(record); by_hf[(h,f)].append(record)
assert len(rows)==3727 and len(keyset)==3727
score_report={}
for name,vals in errors.items():
    worst=max(vals,key=lambda x:x[0]); score_report[name]={'rows':len(vals),'mismatches_over_1e-12':sum(x[0]>1e-12 for x in vals),'max_abs_error':worst[0],'first_or_worst_key':worst[1] if worst[0]>1e-12 else None}
fold_summary=[]; pooled={}
for h in [1,5,20]:
    vec=by_h[h]
    pooled[h]={m:math.fsum(x[m] for x in vec)/len(vec) for m in ['ridge','ewma','delta']}
    pooled[h]['n']=len(vec)
    for f in [1,2,3]:
        fv=by_hf[(h,f)]
        fold_summary.append({'horizon':h,'fold':f,'n':len(fv),'ridge':math.fsum(x['ridge'] for x in fv)/len(fv),'ewma':math.fsum(x['ewma'] for x in fv)/len(fv),'delta':math.fsum(x['delta'] for x in fv)/len(fv)})
with FOLD.open(newline='',encoding='utf-8') as handle: saved_folds={(int(x['horizon']),int(x['outer_fold'])):x for x in csv.DictReader(handle)}
fold_errors=[]
for x in fold_summary:
    s=saved_folds[(x['horizon'],x['fold'])]
    for m,col in [('ridge','ridge_qlike'),('ewma','ewma_qlike'),('delta','mean_paired_delta_ridge_minus_ewma')]: fold_errors.append(abs(x[m]-float(s[col])))
saved=json.loads(RESULT.read_text()); pooled_errors={}
for h in [1,5,20]:
    s=saved['horizons'][str(h)]
    pooled_errors[h]={m:abs(pooled[h][m]-float(s[f'pooled_{m}_qlike' if m!='delta' else 'mean_paired_delta'])) for m in ['ridge','ewma','delta']}
# Bootstrap stream copied from the hash-verified producer source contract: default_rng(2701), h-major/fold-major draws.
rng=np.random.default_rng(2701); bootstrap={}
for h in [1,5,20]:
    foldmeans=[]; weights=[]; blocks=[]
    for f in [1,2,3]:
        ds=np.array([x['delta'] for x in by_hf[(h,f)]],dtype=float); n=len(ds)
        block=min(n,max(h,math.ceil(n**(1/3)))); blocks.append(block); weights.append(n)
        nblocks=math.ceil(n/block)
        starts=rng.integers(0,n,size=(10000,nblocks),dtype=np.int32)
        idx=(starts[:,:,None]+np.arange(block,dtype=np.int32)[None,None,:])%n
        foldmeans.append(ds[idx.reshape(10000,-1)[:,:n]].mean(axis=1))
    samples=np.average(np.vstack(foldmeans),axis=0,weights=np.array(weights))
    saved_boot=saved['horizons'][str(h)]['bootstrap']
    bootstrap[h]={'blocks':blocks,'mean':float(samples.mean()),'upper':float(np.quantile(samples,1-.05/3)),'saved_mean':saved_boot['bootstrap_mean'],'saved_upper':saved_boot['one_sided_bonferroni_98_333333_percent_upper'],'mean_abs_error':abs(float(samples.mean())-saved_boot['bootstrap_mean']),'upper_abs_error':abs(float(np.quantile(samples,1-.05/3))-saved_boot['one_sided_bonferroni_98_333333_percent_upper'])}
print(json.dumps({'rows':len(rows),'unique_keys':len(keyset),'score_replay':score_report,'fold_summary_max_abs_error':max(fold_errors),'pooled':pooled,'pooled_summary_errors':pooled_errors,'bootstrap':bootstrap,'input_sha256':{p.name:sha(p) for p in [CSV,FOLD,RESULT,P/'frozen_protocol.json',P/'model_execution.py']},'runtime':{'python':sys.version,'numpy':np.__version__,'platform':platform.platform()}},sort_keys=True,indent=2))
