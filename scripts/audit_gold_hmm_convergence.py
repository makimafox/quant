"""Inspect selected HMM fits using the saved real-data feature masks."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from quant.models.gold_benchmark_data import load_benchmark
from quant.models.gold_permutation_feature_run import apply_mask,selected_hmm
ROOT=Path('reports/models/gold/online-40/base')

def run(output):
    output.mkdir(parents=True,exist_ok=True);path=output/'hmm_convergence_validation.csv'
    if path.exists():raise FileExistsError(f'refusing to overwrite {path}')
    benchmark=load_benchmark(); selection=json.loads((ROOT/'selected_features.json').read_text())
    results=pd.read_csv(ROOT/'results.csv');rows=[];cache={'feature_names':benchmark.feature_names}
    with threadpool_limits(limits=1):
        for h in (1,5,20):
            mask=np.isin(benchmark.feature_names,selection[str(h)]['feature_ids'])
            train=apply_mask(benchmark.batch(h,'train'),mask)
            # HMM-conditioned neural paths use 2 states; HMM-only may tune count.
            hmm_rows=results[(results.model=='hmm')&(results.horizon==h)]
            states={2,int(json.loads(hmm_rows.configuration_reused.iloc[0]).get('states',2))}
            for count in sorted(states):
                model=selected_hmm(h,count,train,mask,cache);hist=np.asarray(model.hmm.monitor_.history,dtype=float)
                diffs=np.diff(hist);trans=model.hmm.transmat_;starts=model.hmm.startprob_
                probability=model.state_probabilities(train[1][:8,:,mask])
                flags={'finite_likelihood':bool(np.isfinite(hist).all()),'finite_parameters':bool(np.isfinite(trans).all() and np.isfinite(starts).all()),
                       'transition_rows_sum_one':bool(np.allclose(trans.sum(axis=1),1.0)),
                       'start_prob_sum_one':bool(np.isclose(starts.sum(),1.0)),
                       'nonnegative_probabilities':bool((trans>=0).all() and (starts>=0).all() and (probability>=0).all()),
                       'posterior_rows_sum_one':bool(np.allclose(probability.sum(axis=1),1.0))}
                rows.append({'horizon':h,'states':count,'selected_seed':model.selected_initialization_seed_,
                    'iterations':len(hist),'last_likelihood':float(hist[-1]),'last_likelihood_change':float(diffs[-1]),
                    'minimum_likelihood_change':float(np.min(diffs)),'negative_likelihood_steps':int(np.sum(diffs<0)),
                    'tolerance':float(model.hmm.tol),**flags,'status':'PASS' if all(flags.values()) and 0<=diffs[-1]<model.hmm.tol else 'INCONCLUSIVE'})
    frame=pd.DataFrame(rows);frame.to_csv(path,index=False,float_format='%.17g');print(frame.to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
