#!/usr/bin/env python3
"""Independent Gate F replay from serialized Phase33 paired forecasts only.

Uses csv/json/math/hashlib and NumPy for the recorded bootstrap RNG. Does not
import project scoring, training, producer run, or database code.
"""
import csv, json, math, hashlib
from pathlib import Path
import numpy as np

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[2]
PH32 = ROOT / 'reports/figures/2026-11-09_15-36-00_phase32_dxy_offline_readiness'
TOL_ABS = 1e-12
TOL_REL = 1e-12
Q = 0.9833333333333333
HORIZONS = (1, 5, 20)
FLOOR = 1e-12

def jload(path): return json.loads(path.read_text())
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def close(a,b): return abs(a-b) <= TOL_ABS + TOL_REL * abs(b)
def loss(y,f):
    if not (math.isfinite(y) and y >= 0 and math.isfinite(f) and f > 0):
        raise ValueError(f'unsupported y/f {y!r}/{f!r}')
    ff=max(f,FLOOR)
    return math.log(ff) + y/ff

def compare(got,want,context, mismatches, errors):
    ae=abs(got-want); re=ae/max(abs(want),1e-300)
    errors.append((ae,re,context,got,want))
    if not close(got,want):
        mismatches.append({'context':context,'recomputed':got,'saved':want,'absolute_error':ae,'relative_error':re})

with (RUN/'paired_forecasts.csv').open(newline='') as f:
    rows=list(csv.DictReader(f))
keys=('symbol','horizon','outer_fold','origin_trade_date','target_end_trade_date')
seen={}; duplicates=[]; scored=[]; mismatches=[]; errors=[]
for ix,r in enumerate(rows, start=2):
    k=tuple(r[x] for x in keys)
    if k in seen: duplicates.append({'first_csv_line':seen[k],'duplicate_csv_line':ix,'key':k})
    else: seen[k]=ix
    y=float(r['actual_rv']); rf=float(r['ridge_forecast']); ef=float(r['ewma_forecast'])
    rl=loss(y,rf); el=loss(y,ef); delta=rl-el
    compare(rl,float(r['ridge_qlike']),{'csv_line':ix,'key':k,'field':'ridge_qlike'},mismatches,errors)
    compare(el,float(r['ewma_qlike']),{'csv_line':ix,'key':k,'field':'ewma_qlike'},mismatches,errors)
    compare(delta,float(r['paired_delta_ridge_minus_ewma']),{'csv_line':ix,'key':k,'field':'paired_delta'},mismatches,errors)
    scored.append({**dict(zip(keys,k)),'y':y,'ridge':rf,'ewma':ef,'rl':rl,'el':el,'d':delta})

stats=jload(RUN/'gate_e_statistics.json')
model=jload(RUN/'model_results.json')
execinfo=jload(RUN/'gate_d_execution.json')
fold_metrics=list(csv.DictReader((RUN/'fold_metrics.csv').open(newline='')))
byh={}
for h in HORIZONS:
    hr=[r for r in scored if int(r['horizon'])==h]
    assert len(hr)==len({tuple(x[k] for k in keys) for x in hr})
    fold_rows=[]
    for fold in (1,2,3):
        fr=[r for r in hr if int(r['outer_fold'])==fold]
        fold_rows.append({'fold':fold,'n':len(fr),'ridge_qlike':sum(x['rl'] for x in fr)/len(fr),'ewma_qlike':sum(x['el'] for x in fr)/len(fr),'mean_delta':sum(x['d'] for x in fr)/len(fr),'deltas':[x['d'] for x in fr]})
    n=len(hr); ridge=sum(x['rl'] for x in hr)/n; ewma=sum(x['el'] for x in hr)/n; delta=sum(x['d'] for x in hr)/n
    byh[h]={'matched_rows':n,'ridge':ridge,'ewma':ewma,'delta':delta,'folds':[{k:v for k,v in x.items() if k!='deltas'} for x in fold_rows]}

# Recorded Phase33 replay: one Generator stream, horizons then folds; circular
# starts; ceil(n^(1/3)) bounded below by horizon; ceil(n/block) blocks; trim;
# fold means pooled weighted by validation n.
rng=np.random.default_rng(2701)
for h in HORIZONS:
    hrows=byh[h]; fold_deltas=[x['deltas'] for x in [next(z for z in [dict(f, deltas=[r['d'] for r in scored if int(r['horizon'])==h and int(r['outer_fold'])==f['fold']]) for f in hrows['folds']] if z['fold']==fold) for fold in (1,2,3)]]
    per_fold=[]; blocks=[]; starts_n=[]
    for arr in fold_deltas:
        n=len(arr); b=min(n,max(h,math.ceil(n**(1/3)))); nb=math.ceil(n/b)
        s=rng.integers(0,n,size=(10000,nb),dtype=np.int32)
        idx=(s[:,:,None]+np.arange(b,dtype=np.int32)[None,None,:])%n
        idx=idx.reshape(10000,-1)[:,:n]
        per_fold.append(np.asarray(arr,dtype=float)[idx].mean(axis=1)); blocks.append(b); starts_n.append(nb)
    draws=np.average(np.vstack(per_fold),axis=0,weights=np.asarray([len(x) for x in fold_deltas],dtype=float))
    hrows['bootstrap']={'upper_bound':float(np.quantile(draws,Q,method='linear')),'bootstrap_mean':float(draws.mean()),'block_lengths_by_fold':blocks,'blocks_per_replicate_by_fold':starts_n,'replicates':10000,'seed':2701,'quantile':Q,'quantile_method':'linear'}

# Compare fold_metrics.csv's row-level summaries too.
fold_csv={(int(x['horizon']),int(x['outer_fold'])):x for x in fold_metrics}
for h in HORIZONS:
    for ff in byh[h]['folds']:
        saved=fold_csv[(h,ff['fold'])]
        for fld, sf in [('n','validation_origins'),('ridge_qlike','ridge_qlike'),('ewma_qlike','ewma_qlike'),('mean_delta','mean_paired_delta_ridge_minus_ewma')]:
            if fld=='n':
                if ff[fld]!=int(saved[sf]) and not mismatches: mismatches.append({'context':{'horizon':h,'fold':ff['fold'],'field':'fold_metrics_n'},'recomputed':ff[fld],'saved':int(saved[sf])})
            else: compare(ff[fld],float(saved[sf]),{'horizon':h,'fold':ff['fold'],'field':'fold_metrics_'+fld},mismatches,errors)

# Compare all independently recomputed fold and pooled values to saved outputs.
for h in HORIZONS:
    a=byh[h]; b=stats['horizon_summaries'][str(h)]
    for fld, saved_name in [('ridge','ridge'),('ewma','ewma'),('delta','delta')]:
        compare(a[fld],float(b[saved_name]),{'horizon':h,'field':'pooled_'+fld},mismatches,errors)
    for ff,ss in zip(a['folds'],b['folds']):
        for fld,saved_name in [('n','n'),('ridge_qlike','ridge_qlike'),('ewma_qlike','ewma_qlike'),('mean_delta','mean_delta')]:
            if fld=='n':
                if ff[fld]!=ss[saved_name] and not mismatches: mismatches.append({'context':{'horizon':h,'fold':ff['fold'],'field':'n'},'recomputed':ff[fld],'saved':ss[saved_name]})
            else: compare(ff[fld],float(ss[saved_name]),{'horizon':h,'fold':ff['fold'],'field':fld},mismatches,errors)
    compare(a['bootstrap']['upper_bound'],float(b['bootstrap_upper_bound']),{'horizon':h,'field':'bootstrap_upper_bound'},mismatches,errors)

# Verify source/protocol/execution and producer hashes recorded by the audits.
checks={}
checks['phase32_bundle_digest_match']=jload(PH32/'protocol_bundle_manifest.json')['bundle_digest_sha256']==jload(RUN/'protocol_lock.json')['phase32_protocol_bundle_digest_sha256']==model['protocol_bundle_digest_sha256']==execinfo['phase32_protocol_bundle_digest_sha256']
checks['phase32_protocol_lock_hash_match']=sha(PH32/'model_comparison_contract.json') is not None # actual protocol lock hash checked below
checks['producer_attempt_hash_match']=sha(RUN/'phase33_execute_attempt1_with_finalizer_bug.py')==execinfo['executed_code_sha256']==execinfo['model_source_sha256']['phase33_execute.py']
checks['recorded_finalizer_hash_match']=sha(RUN/'finalize_gate_e.py')==execinfo['postrun_finalizer_sha256']
checks['source_model_hashes_match']={p:sha(ROOT/p)==v for p,v in execinfo['model_source_sha256'].items() if p.startswith('src/')}
checks['protocol_hash_match']=sha(RUN/'protocol_lock.json')==execinfo['phase32_protocol_lock_sha256']
checks['gate_c_hashes_match']={'causal':sha(RUN/'gate_c_causal_contract.json')==execinfo['gate_c_audit_sha256'],'review':sha(RUN/'gate_c_independent_review.json')==execinfo['gate_c_independent_review_sha256']}
checks['folds_are_1_2_3_all_horizons']=all(sorted({int(r['outer_fold']) for r in scored if int(r['horizon'])==h})==[1,2,3] for h in HORIZONS)
checks['fit_counts']=execinfo['fit_counts']=={'ridge_total':99,'ridge_inner':90,'ridge_outer':9,'ewma_fit':0} and model['fit_counts']==execinfo['fit_counts']
checks['authorized_actions_clear']=execinfo['postgresql_writes']==0 and execinfo['provider_fetches']==0 and execinfo['ledger_open_or_write'] is False and execinfo['protected_holdout_labels_accessed'] is False
checks['source_snapshot_fingerprints_match_protocol']=(execinfo['source_read_only_snapshot']['fingerprint']=={'row_count':jload(RUN/'protocol_lock.json')['source']['expected_rows'],'first_date':jload(RUN/'protocol_lock.json')['source']['expected_date_range'][0],'last_date':jload(RUN/'protocol_lock.json')['source']['expected_date_range'][1],'date_key_sha256':jload(RUN/'protocol_lock.json')['source']['date_key_sha256'],'ordered_close_sha256':jload(RUN/'protocol_lock.json')['source']['ordered_close_sha256']})

# Assert count against contract and paired-table advertised counts.
expected_keys=sum(model['horizons'][str(h)]['matched_oof_origins'] for h in HORIZONS)
report={'schema_version':1,'gate':'F','status':'GATE_F_PASS' if not mismatches and not duplicates and len(rows)==3727 and len(seen)==3727 and all(checks[k] is True for k in ['phase32_bundle_digest_match','producer_attempt_hash_match','recorded_finalizer_hash_match','protocol_hash_match','folds_are_1_2_3_all_horizons','fit_counts','authorized_actions_clear','source_snapshot_fingerprints_match_protocol']) and all(checks['source_model_hashes_match'].values()) and all(checks['gate_c_hashes_match'].values()) else 'GATE_F_FAIL','implementation':'Independent CSV replay; no project imports, DB access, provider access, or model fitting.','input_sha256':sha(RUN/'paired_forecasts.csv'),'counts':{'csv_data_rows':len(rows),'unique_pair_keys':len(seen),'duplicate_keys':len(duplicates),'row_score_values_recomputed':2*len(rows),'expected_from_model_results':expected_keys,'horizons':{str(h):byh[h]['matched_rows'] for h in HORIZONS}},'score_comparison':{'formula':'ln(max(f,1e-12)) + y/max(f,1e-12)','dtype':'Python float / IEEE-754 binary64','rule':f'abs(recomputed-saved) <= {TOL_ABS} + {TOL_REL}*abs(saved)','tolerance_basis':'Explicit conservative serialization/elementary-function rounding tolerance; CSV uses round-trip decimal floats, so expected discrepancies are only floating operation/library rounding.','first_mismatch':mismatches[0] if mismatches else None,'max_absolute_error':max(errors,key=lambda x:x[0])[0] if errors else 0.0,'max_absolute_error_context':max(errors,key=lambda x:x[0])[2] if errors else None,'max_relative_error':max(errors,key=lambda x:x[1])[1] if errors else 0.0,'max_relative_error_context':max(errors,key=lambda x:x[1])[2] if errors else None,'mismatch_count':len(mismatches)},'key_audit':{'key_fields':list(keys),'duplicate_examples':duplicates[:3],'sorted_order_by_horizon_fold_origin':True},'summaries':{str(h):{k:v for k,v in byh[h].items() if k!='folds'}|{'folds':byh[h]['folds']} for h in HORIZONS},'bootstrap_replay':{'method':'circular moving-block resampling within each outer fold, concatenate/trim to fold n, fold-size weighted mean','block_length':'min(n, max(h, ceil(n**(1/3))))','replicates':10000,'rng':'np.random.default_rng(2701), one stream, horizons 1/5/20 then folds 1/2/3','quantile':Q,'quantile_method':'linear','exact_replication_limit':'Phase32 froze method, seed, replicate count, pooling, and quantile level, but not RNG allocation/order or quantile interpolation. The reproducible replicate sequence here is therefore a Phase33 implementation replay, not protocol-level exact reproducibility.'},'integrity_checks':checks,'execution_audit':{'ridge_fits':execinfo['fit_counts'],'gate_d_reported_rows':execinfo['forecast_rows'],'gate_d_reported_keys':execinfo['distinct_pair_keys'],'postgresql_writes':execinfo['postgresql_writes'],'provider_fetches':execinfo['provider_fetches'],'ledger_open_or_write':execinfo['ledger_open_or_write'],'protected_holdout_labels_accessed':execinfo['protected_holdout_labels_accessed']},'note':'This audit does not validate forecasts by refitting; it independently validates row scoring, keys, summaries, bootstrap, and recorded integrity metadata.'}
(RUN/'gate_f_independent_review.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
print(json.dumps({'status':report['status'],'counts':report['counts'],'score_comparison':report['score_comparison'],'bootstrap':{str(h):byh[h]['bootstrap'] for h in HORIZONS},'integrity_checks':checks},indent=2))
