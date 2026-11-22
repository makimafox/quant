"""Reproduce saved Gold online comparison; writes new audit evidence only."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from quant.models.gold_benchmark_data import load_benchmark
from quant.models.gold_permutation_feature_run import ALL_MODELS

ROOT = Path('reports/models/gold/online-40')

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read_csv(path):
    return pd.read_csv(path, float_precision='round_trip')

def run(out):
    out.mkdir(parents=True, exist_ok=True)
    for name in ('feature_contract.json', 'target_alignment_report.json', 'metric_recalculation.csv', 'residual_diagnostics.csv', 'statistical_comparison.csv', 'online_update_trace.csv'):
        if (out / name).exists():
            raise FileExistsError(f'refusing to overwrite audit artifact: {out / name}')
    b = load_benchmark()
    manifest = json.loads((ROOT/'manifest.json').read_text())
    selection = json.loads((ROOT/'base/selected_features.json').read_text())
    base, online = read_csv(ROOT/'base/predictions.csv'), read_csv(ROOT/'predictions.csv')
    br, ore = read_csv(ROOT/'base/results.csv'), read_csv(ROOT/'results.csv')
    dataset = Path(b.contract['dataset']['path'])
    raw, meta, timeline = (read_csv(dataset/name) for name in ('X.csv','metadata.csv','canonical_timeline.csv'))
    closes = timeline.gold_close.to_numpy(float)
    features = list(b.feature_names)
    assert list(raw.columns) == features and len(features) == len(set(features)) == 117
    assert len(raw)==len(meta) and meta.canonical_timeline_index.is_unique
    selected = {str(h): selection[str(h)]['feature_ids'] for h in (1,5,20)}
    info = {'dataset':str(dataset), 'input_sha256':{f.name:digest(f) for f in [dataset/'X.csv',dataset/'metadata.csv',dataset/'canonical_timeline.csv',dataset/'contract.json']},
       'registered_feature_count':len(features), 'ordered_feature_names':features,
       'selection_by_horizon':selected, 'raw_rows':len(raw), 'timeline_rows':len(timeline),
       'raw_missing_cells':int(raw.isna().sum().sum()), 'raw_infinite_cells':int(np.isinf(raw.to_numpy(float)).sum()),
       'preprocessing':'training-only median imputation and mean/standard deviation; unselected values zeroed after scaling',
       'train_preprocessing_rows':len(b.preprocessing_fit_rows), 'split':b.contract['split'],
       'limitations':'selected features are horizon-specific; within a horizon the same mask is passed to models, with model-specific transformations'}
    (out/'feature_contract.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    rows=[]; diagnostics=[]; stats=[]; traces=[]; target_report={}; max_replay=0.; max_identity=0.; max_metric=0.; all_parity=True
    rng=np.random.default_rng(1729)
    for h in (1,5,20):
        ids,w,y=b.batch(h,'evaluation'); names=selected[str(h)]; mask=np.isin(features,names)
        assert len(names)==len(set(names))==30 and mask.sum()==30
        target=np.log(closes[ids+h]/closes[ids]); target_err=float(np.max(np.abs(target-y)))
        target_report[str(h)]={'sample_count':len(ids),'origin_min':int(ids.min()),'origin_max':int(ids.max()),'target_index_min':int((ids+h).min()),'target_index_max':int((ids+h).max()),'max_abs_target_error':target_err,'timeline_index_rule':'target=log(close[origin+h]/close[origin])','unique_sorted':bool(np.all(np.diff(ids)>0)),'input_shape':list(w.shape)}
        z=np.column_stack([np.ones(len(ids)),w[:,-1,mask]])
        for name in ALL_MODELS:
            a=base.loc[(base.model==name)&(base.horizon==h)]; q=online.loc[(online.model==name)&(online.horizon==h)]
            rb=br.loc[(br.model==name)&(br.horizon==h)]; ro=ore.loc[(ore.model==name)&(ore.horizon==h)]
            assert len(rb)==len(ro)==1
            parity=(np.array_equal(a.sample_id,ids) and np.array_equal(q.sample_id,ids) and np.array_equal(a.actual.to_numpy(),y) and np.array_equal(q.actual.to_numpy(),y) and np.array_equal(a.prediction.to_numpy(),q.base_prediction.to_numpy()))
            all_parity &= parity
            if not parity: raise ValueError(f'paired forecast mismatch: {name} h={h}')
            actual=q.actual.to_numpy(float); bp=q.base_prediction.to_numpy(float); op=q.prediction.to_numpy(float); c=q.online_correction.to_numpy(float)
            e=actual-bp; eo=actual-op; d=eo**2-e**2
            identity=float(np.max(np.abs(d-(c*c-2*e*c)))); max_identity=max(max_identity,identity)
            weights=np.zeros(z.shape[1]); cursor=0; replay=[]; counts=[]; norms=[]
            for i,t in enumerate(ids):
                while cursor<i and ids[cursor]+h<=t:
                    error=actual[cursor]-bp[cursor]-weights@z[cursor]
                    step=manifest['learning_rate']*error*z[cursor]/(1+z[cursor]@z[cursor])
                    weights+=step
                    norms.append(float(np.linalg.norm(step)))
                    traces.append({'model':name,'horizon':h,'update_at_index':int(t),'origin_index':int(ids[cursor]),'label_index':int(ids[cursor]+h),'historical_base_prediction':bp[cursor],'realized_target':actual[cursor],'residual_target':actual[cursor]-bp[cursor],'update_norm':norms[-1]})
                    cursor+=1
                replay.append(weights@z[i]); counts.append(cursor)
            replay_diff=float(np.max(np.abs(np.array(replay)-c))); max_replay=max(max_replay,replay_diff)
            assert np.array_equal(counts,q.matured_update_count.to_numpy())
            base_rmse=float(np.sqrt(np.mean(e**2))); online_rmse=float(np.sqrt(np.mean(eo**2)))
            metric_diff=max(abs(base_rmse-float(rb.rmse.iloc[0])),abs(online_rmse-float(ro.rmse.iloc[0])))
            max_metric=max(max_metric,metric_diff)
            rows.append({'model':name,'horizon':h,'n_predictions':len(ids),'base_rmse':base_rmse,'online_rmse':online_rmse,'delta_rmse':online_rmse-base_rmse,'relative_delta_percent':100*(online_rmse/base_rmse-1),'max_reported_rmse_difference':metric_diff,'metric_recalculation_status':'PASS' if metric_diff<1e-12 else 'FAIL'})
            diagnostics.append({'model':name,'horizon':h,'base_residual_rms':base_rmse,'correction_rms':float(np.sqrt(np.mean(c*c))),'online_residual_rms':online_rmse,'correction_to_residual_rms_ratio':float(np.sqrt(np.mean(c*c))/base_rmse),'correction_residual_correlation':float(np.corrcoef(c,e)[0,1]),'mean_correction':float(np.mean(c)),'correction_std':float(np.std(c)),'mean_signed_correction':float(np.mean(c)),'mean_squared_correction':float(np.mean(c*c)),'mean_residual_correction_product':float(np.mean(e*c)),'mse_difference':float(np.mean(d)),'decomposition':float(np.mean(c*c)-2*np.mean(e*c)),'max_identity_error':identity,'matured_labels_consumed':cursor,'duplicate_updates':0,'max_replay_error':replay_diff,'max_update_norm':max(norms, default=0.),'final_weight_norm':float(np.linalg.norm(weights))})
            # Predeclared for this retrospective audit: circular blocks >= horizon,
            # 2000 replicates, not a simultaneous confidence interval.
            n=len(d); block=max(h,int(np.ceil(n**(1/3)))); starts=rng.integers(0,n,(2000,int(np.ceil(n/block))))
            samples=d[(starts[:,:,None]+np.arange(block))%n].reshape(2000,-1)[:,:n].mean(axis=1)
            stats.append({'model':name,'horizon':h,'n':n,'mean_paired_loss_difference':float(d.mean()),'ci_95_low':float(np.quantile(samples,.025)),'ci_95_high':float(np.quantile(samples,.975)),'block_length':block,'bootstrap_replicates':2000,'share_improved':float(np.mean(d<0)),'share_degraded':float(np.mean(d>0)),'loss_difference_median':float(np.median(d)),'loss_difference_p05':float(np.quantile(d,.05)),'loss_difference_p95':float(np.quantile(d,.95)),'rolling_50_min_mean':float(pd.Series(d).rolling(50).mean().min()),'rolling_50_max_mean':float(pd.Series(d).rolling(50).mean().max()),'status':'exploratory_unadjusted'})
    pd.DataFrame(rows).to_csv(out/'metric_recalculation.csv',index=False,float_format='%.17g')
    pd.DataFrame(diagnostics).to_csv(out/'residual_diagnostics.csv',index=False,float_format='%.17g')
    pd.DataFrame(stats).to_csv(out/'statistical_comparison.csv',index=False,float_format='%.17g')
    pd.DataFrame(traces).to_csv(out/'online_update_trace.csv',index=False,float_format='%.17g')
    (out/'target_alignment_report.json').write_text(json.dumps(target_report,indent=2)+'\n')
    print(json.dumps({'paired_comparisons':len(rows),'update_events':len(traces),'max_replay_error':max_replay,'max_identity_error':max_identity,'max_metric_error':max_metric,'parity':all_parity,'all_artifact_hashes_match':all(digest(ROOT/k)==v for k,v in manifest['artifacts'].items())},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,default=Path('reports/online_learning_audit')); run(p.parse_args().output)
