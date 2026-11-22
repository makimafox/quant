"""Inspect the h=20 selected HMM covariance state on real training windows."""
from __future__ import annotations
import argparse,copy,json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from quant.models.gold_benchmark_data import load_benchmark
from quant.models.gold_hmm import HMMReturnForecaster
from quant.models.gold_permutation_feature_run import apply_mask
ROOT=Path('reports/models/gold/online-40/base')

def run(output):
    output.mkdir(parents=True,exist_ok=True);path=output/'hmm_variance_diagnostic.csv'
    if path.exists():raise FileExistsError(f'refusing to overwrite {path}')
    b=load_benchmark();sel=json.loads((ROOT/'selected_features.json').read_text())
    mask=np.isin(b.feature_names,sel['20']['feature_ids']);features=np.asarray(b.feature_names)[mask]
    _,x,y=apply_mask(b.batch(20,'train'),mask);x=x[:,:,mask];flat=x.reshape(-1,x.shape[-1]);lengths=[x.shape[1]]*len(x)
    with threadpool_limits(limits=1):
        hmm=HMMReturnForecaster(n_states=2,seed=1733).fit(x,y).hmm
        stats,_=hmm._do_estep(flat,lengths)
        branches=[]
        for prior in (float(hmm.covars_prior),0.0):
            candidate=copy.deepcopy(hmm);candidate.covars_prior=prior;candidate._do_mstep(stats)
            branches.append(candidate._covars_.copy())
        rows=[{'state':state,'feature':feature,'training_observed_std':float(np.std(flat[:,index])),
               'returned_model_variance':float(hmm._covars_[state,index]),
               'next_step_prior_variance':float(branches[0][state,index]),
               'next_step_without_prior_variance':float(branches[1][state,index]),
               'state_expected_observation_count':float(stats['post'][state])}
              for state in range(hmm.n_components) for index,feature in enumerate(features)]
    result=pd.DataFrame(rows);result.to_csv(path,index=False,float_format='%.17g')
    print(result.nsmallest(5,'next_step_without_prior_variance').to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
