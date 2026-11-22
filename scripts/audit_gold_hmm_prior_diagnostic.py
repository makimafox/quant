"""Compare one HMM M-step with and without covariance prior, on training only."""
from __future__ import annotations
import argparse,copy,json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from quant.models.gold_benchmark_data import load_benchmark
from quant.models.gold_hmm import HMMReturnForecaster
from quant.models.gold_permutation_feature_run import apply_mask
ROOT=Path('reports/models/gold/online-40/base')

def run(output):
    output.mkdir(parents=True,exist_ok=True);path=output/'hmm_prior_diagnostic.json'
    if path.exists():raise FileExistsError(f'refusing to overwrite {path}')
    b=load_benchmark();sel=json.loads((ROOT/'selected_features.json').read_text())
    mask=np.isin(b.feature_names,sel['20']['feature_ids']);_,x,y=apply_mask(b.batch(20,'train'),mask)
    x=x[:,:,mask];flat=x.reshape(-1,x.shape[-1]);lengths=[x.shape[1]]*len(x)
    with threadpool_limits(limits=1):
        original=HMMReturnForecaster(n_states=2,seed=1733).fit(x,y).hmm
        stats,_=original._do_estep(flat,lengths)
        base=float(original.score(flat,lengths)); prior=float(original.covars_prior)
        branches=[]
        for value in (prior,0.0):
            candidate=copy.deepcopy(original);candidate.covars_prior=value;candidate._do_mstep(stats)
            score=float(candidate.score(flat,lengths));cov=np.asarray(candidate._covars_)
            branches.append({'covars_prior':value,'post_step_log_likelihood':score if np.isfinite(score) else None,
                'change_vs_pre_step':score-base if np.isfinite(score) else None,
                'min_diagonal_variance':float(cov.min()),'max_diagonal_variance':float(cov.max()),
                'nonpositive_variance_count':int(np.count_nonzero(cov<=0)),
                'valid_positive_variances':bool(np.isfinite(cov).all() and np.all(cov>0))})
        data={'purpose':'training-only mathematical diagnostic; one identical E-step, alternate covariance-prior value for one M-step; no validation or evaluation forecasts',
              'horizon':20,'seed':1733,'training_windows':len(x),'pre_step_likelihood':base,
              'means_weight':original.means_weight,'covars_weight':original.covars_weight,'branches':branches}
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');print(json.dumps(data,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
