"""Instrument the observed residual learner without changing its algorithm."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from quant.models.gold_benchmark_data import load_benchmark
from quant.models.gold_permutation_feature_run import ALL_MODELS

ROOT=Path('reports/models/gold/online-40')

def run(output):
    output.mkdir(parents=True,exist_ok=True)
    paths=[output/'residual_state_trace.csv',output/'residual_stability_summary.csv']
    if any(p.exists() for p in paths):
        raise FileExistsError('refusing to overwrite an existing residual stability artifact')
    benchmark=load_benchmark()
    selection=json.loads((ROOT/'base/selected_features.json').read_text())
    settings=json.loads((ROOT/'manifest.json').read_text())
    saved=pd.read_csv(ROOT/'predictions.csv',float_precision='round_trip')
    eta=settings['learning_rate']; traces=[]; summary=[]
    for h in (1,5,20):
        ids,windows,targets=benchmark.batch(h,'evaluation')
        mask=np.isin(benchmark.feature_names,selection[str(h)]['feature_ids'])
        design=np.column_stack((np.ones(len(ids)),windows[:,-1,mask]))
        for name in ALL_MODELS:
            p=saved[(saved.model==name)&(saved.horizon==h)]
            assert np.array_equal(p.sample_id,ids)
            base=p.base_prediction.to_numpy(); correction=p.online_correction.to_numpy()
            weights=np.zeros(design.shape[1]); cursor=0; changes=[]; norms=[]; ratios=[]
            for i,current in enumerate(ids):
                while cursor < i and ids[cursor]+h <= current:
                    v=design[cursor]; residual=targets[cursor]-base[cursor]
                    error_before=residual-weights@v
                    step=eta*error_before*v/(1+v@v)
                    old_norm=float(np.linalg.norm(weights))
                    weights+=step
                    error_after=residual-weights@v
                    new_norm=float(np.linalg.norm(weights)); step_norm=float(np.linalg.norm(step))
                    if not np.isfinite(weights).all(): raise ValueError('non-finite online state')
                    if abs(error_after)>abs(error_before)+1e-14: raise ValueError('one-step normalized LMS loss increased')
                    changes.append(step_norm); norms.append(new_norm)
                    ratios.append(abs(error_after)/abs(error_before) if error_before else 0.)
                    traces.append({'model':name,'horizon':h,'update_at_index':int(current),
                        'origin_index':int(ids[cursor]),'target_index':int(ids[cursor]+h),
                        'weight_norm_before':old_norm,'weight_norm_after':new_norm,'step_norm':step_norm,
                        'error_before':error_before,'error_after':error_after})
                    cursor+=1
                if not np.isclose(weights@design[i],correction[i],rtol=1e-12,atol=1e-15):
                    raise ValueError(f'residual state replay mismatch: {name} {h} {current}')
            n=len(norms); cut=max(1,n//4)
            summary.append({'model':name,'horizon':h,'updates':n,
                'max_weight_norm':max(norms,default=0),'final_weight_norm':float(np.linalg.norm(weights)),
                'median_first_quarter_weight_norm':float(np.median(norms[:cut])),
                'median_last_quarter_weight_norm':float(np.median(norms[-cut:])),
                'max_update_norm':max(changes,default=0),'mean_update_norm':float(np.mean(changes)),
                'max_one_step_error_ratio':max(ratios,default=0),
                'finite':bool(np.isfinite(weights).all())})
    pd.DataFrame(traces).to_csv(paths[0],index=False,float_format='%.17g')
    pd.DataFrame(summary).to_csv(paths[1],index=False,float_format='%.17g')
    print(f'{len(summary)} model-horizon states and {len(traces)} updates validated')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args().output)
