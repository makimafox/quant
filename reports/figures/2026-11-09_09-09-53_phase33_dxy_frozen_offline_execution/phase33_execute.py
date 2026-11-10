"""One-shot Phase33 execution under independently approved Phase32 contracts."""
from __future__ import annotations
import hashlib,json,math,sys,time,warnings
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
RUN=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from gate_c_prepare import read_verified_source,make_features_and_targets,digest_lines
from quant.models.offline_volatility_training import select_and_fit_outer_fold,qlike
from quant.models.volatility_baseline import variance_baseline_forecasts

HORIZONS=(1,5,20); ALPHAS=(0.01,0.1,1.0,10.0,100.0); FLOOR=1e-12; LAMBDA=0.94
REPS=10000; SEED=2701; QUANTILE=0.9833333333333333

def json_sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    gatec=json.loads((RUN/'gate_c_causal_contract.json').read_text())
    gatecr=json.loads((RUN/'gate_c_independent_review.json').read_text())
    if gatec.get('gate_status')!='GATE_C_PASS' or gatecr.get('status')!='GATE_C_PASS': raise SystemExit('independent Gate C approval required')
    if gatec.get('fold_failures'): raise SystemExit('Gate C fold failures present')
    started=datetime.now(timezone.utc).isoformat(); tick=time.perf_counter()
    contract,frozen,rows,dates,close,source_tx=read_verified_source()
    if source_tx['fingerprint']['ordered_close_sha256']!=gatec['source_snapshot']['fingerprint']['ordered_close_sha256'] or source_tx['fingerprint']['date_key_sha256']!=gatec['source_snapshot']['fingerprint']['date_key_sha256']:
        raise SystemExit('Phase33 source changed since approved Gate C; stop before fit')
    target_contract=json.loads((ROOT/'reports/figures/2026-11-09_15-36-00_phase32_dxy_offline_readiness/target_contract.json').read_text())
    _,sq,x,ys,ods,eds=make_features_and_targets(dates,close,HORIZONS)
    # The execution inputs are re-derived only after the new same-transaction Gate B check.
    feat_digest=digest_lines([dates[t]+'\t'+'\t'.join(format(float(v),'.17g') for v in x[t-21])+'\n' for t in range(21,len(dates))])
    if feat_digest!=gatec['feature_panel']['keyed_feature_panel_sha256']: raise SystemExit('feature digest differs from independent Gate C')
    for h in HORIZONS:
        got=digest_lines([od+'\t'+ed+'\t'+format(float(y),'.17g')+'\n' for od,ed,y in zip(ods[h],eds[h],ys[h])])
        if got!=gatec['target_summaries'][str(h)]['target_sha256']: raise SystemExit(f'h={h} target digest differs from independent Gate C')
    # All data are derived in-memory from the source snapshot whose exact fingerprints were just revalidated.
    rng=np.random.default_rng(SEED)
    all_paired=[]; all_fold_metrics=[]; horizon_results={}; fit_count=0; inner_fit_count=0; outer_fit_count=0
    for h in HORIZONS:
        y=ys[h]; od=ods[h]; ed=eds[h]; nh=len(y)
        bounds=[int(math.floor(.50*nh)),int(math.floor(.67*nh)),int(math.floor(.84*nh)),nh]
        fold_deltas=[]; fold_sizes=[]; fold_rows=[]; fold_boot=[]
        for j in range(3):
            start,end=bounds[j],bounds[j+1]
            train=np.arange(0,start-h,dtype=int); val=np.arange(start,end,dtype=int)
            M=start-h; c1=int(math.floor(.60*M)); c2=int(math.floor(.80*M))
            inner=[(np.arange(0,c1-h,dtype=int),np.arange(c1,c2,dtype=int)),(np.arange(0,c2-h,dtype=int),np.arange(c2,M,dtype=int))]
            if not len(train) or not len(val) or any(not len(a) or not len(b) for a,b in inner): raise ValueError('empty frozen fold')
            if len(train)<max(100,10*h) or len(val)<max(100,10*h): raise ValueError('frozen outer support floor violated')
            if not np.isfinite(x[:nh]).all() or not np.isfinite(y).all() or (y<0).any(): raise ValueError('nonfinite feature/target or negative target')
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                fitted=select_and_fit_outer_fold(x[:nh],y,inner,train,val,family='ridge')
            fit_count+=1+5*2; outer_fit_count+=1; inner_fit_count+=10
            selected=fitted['selected']; ridge_pred=np.asarray(fitted['predictions'],dtype=np.float64)
            if len(ridge_pred)!=len(val) or not np.isfinite(ridge_pred).all() or (ridge_pred<=0).any(): raise ValueError('invalid Ridge forecasts')
            # The baseline helper receives each full prior-return history only through origin t-1.
            source_origins=21+val
            histories=[sq[1:int(t)] for t in source_origins]
            baseline=variance_baseline_forecasts(y[train],histories,horizon=h,ewma_decay=LAMBDA,variance_floor=FLOOR)
            ewma_pred=np.asarray(baseline['ewma_daily_variance'],dtype=np.float64)
            if len(ewma_pred)!=len(val) or not np.isfinite(ewma_pred).all() or (ewma_pred<=0).any(): raise ValueError('invalid EWMA forecasts')
            actual=y[val]; ridge_loss=qlike(actual,ridge_pred); ewma_loss=qlike(actual,ewma_pred); delta=ridge_loss-ewma_loss
            chosen=float(selected['alpha']); selected_mean=float(selected['mean_qlike'])
            fitted_pipe=fitted['model']; imputer=fitted_pipe.named_steps['simpleimputer']; scaler=fitted_pipe.named_steps['standardscaler']; ridge=fitted_pipe.named_steps['ridge']
            # Ensure the helper used exactly the frozen Ridge alpha grid and two inner folds.
            trial_map={str(float(z['alpha'])):float(z['mean_qlike']) for z in fitted['inner_trials'] if z['family']=='ridge' and z['status']=='OK'}
            if sorted(float(k) for k in trial_map)!=list(ALPHAS): raise ValueError('Ridge alpha grid differs from frozen contract')
            fold_record={'horizon':h,'outer_fold':j+1,'train_origins':len(train),'validation_origins':len(val),'chosen_alpha':chosen,'chosen_inner_pooled_qlike':selected_mean,'inner_qlike_by_alpha':trial_map,'transform_fit_rows':int(len(train)),'imputer_statistics_train_only':imputer.statistics_.astype(float).tolist(),'scaler_mean_train_only':scaler.mean_.astype(float).tolist(),'scaler_scale_train_only':scaler.scale_.astype(float).tolist(),'ridge_coefficients_standardized':ridge.coef_.astype(float).tolist(),'ridge_intercept':float(ridge.intercept_),'ridge_qlike':float(ridge_loss.mean()),'ewma_qlike':float(ewma_loss.mean()),'mean_paired_delta_ridge_minus_ewma':float(delta.mean()),'ridge_forecast_min':float(ridge_pred.min()),'ridge_forecast_max':float(ridge_pred.max()),'ewma_forecast_min':float(ewma_pred.min()),'ewma_forecast_max':float(ewma_pred.max()),'origin_first':od[int(val[0])],'origin_last':od[int(val[-1])],'target_end_first':ed[int(val[0])],'target_end_last':ed[int(val[-1])],'warnings':[{'category':w.category.__name__,'message':str(w.message)} for w in caught]}
            fold_rows.append(fold_record); fold_deltas.append(delta); fold_sizes.append(len(delta))
            for k,relative in enumerate(val):
                all_paired.append({'symbol':'DX-Y.NYB','horizon':h,'outer_fold':j+1,'origin_trade_date':od[int(relative)],'target_end_trade_date':ed[int(relative)],'actual_rv':float(actual[k]),'ridge_forecast':float(ridge_pred[k]),'ewma_forecast':float(ewma_pred[k]),'ridge_qlike':float(ridge_loss[k]),'ewma_qlike':float(ewma_loss[k]),'paired_delta_ridge_minus_ewma':float(delta[k])})
        pooled_delta=np.concatenate(fold_deltas)
        # Frozen circular moving-block bootstrap, instantiated with one shared Generator in h then fold order.
        fold_draws=[]; block_lengths=[]; draws_per_fold=[]
        for dlt in fold_deltas:
            n=len(dlt); block=min(n,max(h,int(math.ceil(n**(1/3))))); nblocks=int(math.ceil(n/block)); block_lengths.append(block); draws_per_fold.append(nblocks)
            starts=rng.integers(0,n,size=(REPS,nblocks),dtype=np.int32)
            indices=(starts[:,:,None]+np.arange(block,dtype=np.int32)[None,None,:])%n
            indices=indices.reshape(REPS,-1)[:,:n]
            fold_draws.append(dlt[indices].mean(axis=1))
        pooled_draws=np.average(np.vstack(fold_draws),axis=0,weights=np.asarray(fold_sizes,dtype=float))
        upper=float(np.quantile(pooled_draws,QUANTILE,method='linear'))
        ridge_losses=np.asarray([r['ridge_qlike'] for r in all_paired if r['horizon']==h],dtype=float)
        ewma_losses=np.asarray([r['ewma_qlike'] for r in all_paired if r['horizon']==h],dtype=float)
        fold_boot.append({'block_lengths_by_fold':block_lengths,'fold_sizes':fold_sizes,'blocks_per_replicate_by_fold':draws_per_fold})
        horizon_results[str(h)]={'horizon':h,'matched_oof_origins':int(len(pooled_delta)),'folds':fold_rows,'pooled_ridge_qlike':float(ridge_losses.mean()),'pooled_ewma_qlike':float(ewma_losses.mean()),'mean_paired_delta':float(pooled_delta.mean()),'median_paired_delta':float(np.median(pooled_delta)),'sd_paired_delta':float(np.std(pooled_delta,ddof=1)),'bootstrap':{'replicates':REPS,'seed':SEED,'generator':'numpy.random.default_rng','rng_stream':'one generator shared across horizons in [1,5,20] order and folds [1,2,3] order','block_lengths_by_fold':block_lengths,'fold_sizes':fold_sizes,'blocks_per_replicate_by_fold':draws_per_fold,'circular_wrap':True,'trim_to_fold_n':True,'fold_weighted':True,'upper_quantile':QUANTILE,'quantile_method':'linear','upper_bound':upper,'bootstrap_mean':float(pooled_draws.mean())},'gate_horizon_pass':bool(pooled_delta.mean()<0 and upper<0)}
        all_fold_metrics.extend(fold_rows)
    df=pd.DataFrame(all_paired)
    key=['symbol','horizon','outer_fold','origin_trade_date','target_end_trade_date']
    if df.duplicated(key).any() or len(df)!=3727 or df['ridge_qlike'].isna().any() or df['ewma_qlike'].isna().any(): raise ValueError('paired row key/count/score integrity failure')
    if (df['actual_rv']<0).any() or not np.isfinite(df[['actual_rv','ridge_forecast','ewma_forecast','ridge_qlike','ewma_qlike','paired_delta_ridge_minus_ewma']].to_numpy()).all(): raise ValueError('nonfinite or negative target/result')
    df.to_csv(RUN/'paired_forecasts.csv',index=False,float_format='%.17g',lineterminator='\n')
    pd.DataFrame(all_fold_metrics).to_csv(RUN/'fold_metrics.csv',index=False,float_format='%.17g',lineterminator='\n')
    gate_pass=all(horizon_results[str(h)]['gate_horizon_pass'] for h in HORIZONS)
    model_results={'schema_version':1,'classification':'UNVERIFIED_EXPLORATORY_REAL_DEVELOPMENT_SAMPLE','source_symbol':'DX-Y.NYB','source_row_count':len(close),'source_date_range':[dates[0],dates[-1]],'source_fingerprint':source_tx['fingerprint'],'protocol_bundle_digest_sha256':json.loads((RUN/'protocol_lock.json').read_text())['phase32_protocol_bundle_digest_sha256'],'feature_panel_sha256':feat_digest,'target_sha256_by_horizon':{str(h):gatec['target_summaries'][str(h)]['target_sha256'] for h in HORIZONS},'horizons':horizon_results,'fit_counts':{'ridge_total':fit_count,'ridge_inner':inner_fit_count,'ridge_outer':outer_fit_count,'ewma_fit':0},'paired_rows':len(df),'row_qlike_values':2*len(df),'models':['ridge','ewma_0.94'],'no_adaptive_changes':True,'gate_pass_all_horizons':gate_pass,'gate_decision':'PENDING_INDEPENDENT_GATE_F','interpretation_limits':['Date labels are not authenticated availability clocks.','DXY history is previously inspected development data, not an untouched holdout.','Provider instrument/product identity remains unverified.','Bootstrap stream order and quantile implementation are concrete Phase33 realization details; exact protocol-level replicate equality was not frozen in Phase32.']}
    (RUN/'model_results.json').write_text(json.dumps(model_results,indent=2)+'\n')
    execution={'schema_version':1,'gate':'D','status':'GATE_D_PASS','started_utc':started,'finished_utc':datetime.now(timezone.utc).isoformat(),'duration_seconds':time.perf_counter()-tick,'source_read_only_snapshot':source_tx,'phase32_protocol_bundle_digest_sha256':model_results['protocol_bundle_digest_sha256'],'phase32_protocol_lock_sha256':json_sha(RUN/'protocol_lock.json'),'gate_c_audit_sha256':json_sha(RUN/'gate_c_causal_contract.json'),'gate_c_independent_review_sha256':json_sha(RUN/'gate_c_independent_review.json'),'model_source_sha256':{'src/quant/models/offline_volatility_training.py':hashlib.sha256((ROOT/'src/quant/models/offline_volatility_training.py').read_bytes()).hexdigest(),'src/quant/models/volatility_baseline.py':hashlib.sha256((ROOT/'src/quant/models/volatility_baseline.py').read_bytes()).hexdigest(),'phase33_execute.py':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},'runtime':{'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'scikit_learn':__import__('sklearn').__version__},'config':{'candidate':'Ridge','alpha_grid':ALPHAS,'baseline':'EWMA 0.94','horizons':HORIZONS,'floor':FLOOR,'ridge_log_forecast_clip':[math.log(FLOOR),10.0],'target_transform':'log(max(y,1e-12))','fold_transform':'SimpleImputer(median) then StandardScaler, each fit through select_and_fit_outer_fold on fold training rows only','bootstrap_rng_order':'one shared default_rng(2701), horizons 1/5/20 then folds 1/2/3','quantile_method':'linear'},'fit_counts':model_results['fit_counts'],'forecast_rows':len(df),'distinct_pair_keys':int(df[key].drop_duplicates().shape[0]),'failed_attempts':['Gate C contract validator attempt 1 failed due a validator bug; preserved as gate_c_attempt_log.json; no model was fit; corrected validator produced identical feature/target hashes and exact frozen fold match.'],'postgresql_writes':0,'provider_fetches':0,'ledger_open_or_write':False,'protected_holdout_labels_accessed':False,'source_rows_persisted':False,'training_or_validation_targets_in_paired_table':True}
    (RUN/'gate_d_execution.json').write_text(json.dumps(execution,indent=2)+'\n')
    stats={'schema_version':1,'gate':'E','status':'GATE_E_PASS_PROVISIONAL_PENDING_INDEPENDENT_REVIEW','formula':'ln(max(f,1e-12))+y/max(f,1e-12)','floor':FLOOR,'pair_key':key,'paired_delta':'ridge_qlike-ewma_qlike','horizon_summaries':{h:{'matched_rows':v['matched_oof_origins'],'pooled_ridge_qlike':v['pooled_ridge_qlike'],'pooled_ewma_qlike':v['pooled_ewma_qlike'],'mean_paired_delta':v['mean_paired_delta'],'bootstrap_upper_bound':v['bootstrap']['upper_bound'],'bootstrap_quantile':v['bootstrap']['upper_quantile'],'gate_horizon_pass':v['gate_horizon_pass'],'folds':[{'fold':f['outer_fold'],'n':f['validation_origins'],'ridge_qlike':f['ridge_qlike'],'ewma_qlike':f['ewma_qlike'],'mean_delta':f['mean_paired_delta_ridge_minus_ewma']} for f in v['folds']]} for h,v in horizon_results.items()},'joint_frozen_gate_pass':gate_pass,'decision_pending_independent_gate_f':True,'uncertainty_reproducibility':'Phase32 freezes block bootstrap method, seed, replication count, pooling and quantile level; Phase33 records one concrete RNG stream order and NumPy linear quantile realization. Independent Gate F must replay and report limits; no exact replicate certification unless verified.'}
    (RUN/'gate_e_statistics.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(json.dumps({'status':'GATE_D_E_PRODUCED_PENDING_INDEPENDENT_REVIEW','fit_counts':model_results['fit_counts'],'paired_rows':len(df),'horizon_results':{h:{'mean_delta':v['mean_paired_delta'],'upper':v['bootstrap']['upper_bound'],'gate':v['gate_horizon_pass']} for h,v in horizon_results.items()}},indent=2))
if __name__=='__main__': main()
