"""Inspect HMM convergence candidates on training windows only."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from quant.models.gold_benchmark_data import load_benchmark
from quant.models.gold_hmm import HMMReturnForecaster
from quant.models.gold_permutation_feature_run import apply_mask,SEED
ROOT=Path('reports/models/gold/online-40/base')

def run(output):
    output.mkdir(parents=True,exist_ok=True);path=output/'hmm_seed_diagnostics.csv'
    if path.exists():raise FileExistsError(f'refusing to overwrite {path}')
    b=load_benchmark(); selected=json.loads((ROOT/'selected_features.json').read_text())
    mask=np.isin(b.feature_names,selected['20']['feature_ids'])
    _,windows,targets=apply_mask(b.batch(20,'train'),mask)
    compact=windows[:,:,mask];flat=compact.reshape(-1,compact.shape[-1]);lengths=[compact.shape[1]]*len(compact)
    rows=[]
    with threadpool_limits(limits=1):
        for seed in range(SEED,SEED+10):
            model=HMMReturnForecaster(n_states=2,seed=seed).fit(compact,targets)
            history=np.asarray(model.hmm.monitor_.history,float); delta=float(history[-1]-history[-2])
            actual=float(model.hmm.score(flat,lengths)); new_delta=actual-float(history[-1]); tol=model.hmm.tol
            rows.append({'horizon':20,'states':2,'seed':seed,'training_windows':len(compact),
                'iterations':len(history),'penultimate_monitored_likelihood':history[-2],
                'last_monitored_likelihood':history[-1],'monitored_likelihood_change':delta,
                'returned_model_training_likelihood':actual,'returned_minus_last_monitored':new_delta,
                'tolerance':tol,'selected_runner_accepts':bool(abs(delta)<tol),
                'other_runner_accepts':bool(0<=delta<tol),'strict_final_state_likelihood_check':bool(0<=new_delta<tol),
                'reported_monitor_converged':bool(model.hmm.monitor_.converged),
                'finite':bool(np.isfinite(actual) and np.isfinite(history).all())})
    frame=pd.DataFrame(rows);frame.to_csv(path,index=False,float_format='%.17g');print(frame.to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
