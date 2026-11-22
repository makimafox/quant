"""Measure state-conditional membership of the selected binary feature."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from quant.models.gold_benchmark_data import load_benchmark
from quant.models.gold_permutation_feature_run import apply_mask, selected_hmm
ROOT=Path('reports/models/gold/online-40/base')

def run(output):
    output.mkdir(parents=True,exist_ok=True);path=output/'hmm_indicator_diagnostic.json'
    if path.exists():raise FileExistsError(f'refusing to overwrite {path}')
    b=load_benchmark();selected=json.loads((ROOT/'selected_features.json').read_text());mask=np.isin(b.feature_names,selected['20']['feature_ids'])
    train=apply_mask(b.batch(20,'train'),mask);idx=list(b.feature_names).index('gold_is_upside_tail_252')
    with threadpool_limits(limits=1):
        model=selected_hmm(20,2,train,mask,{'feature_names':b.feature_names})
        compact=train[1][:,:,mask];flat=compact.reshape(-1,compact.shape[-1]);lengths=[compact.shape[1]]*len(compact)
        _,posterior=model.hmm.score_samples(flat,lengths=lengths)
        standardized=train[1][:,:,idx].reshape(-1)
        reconstructed=standardized*b.scales[idx]+b.means[idx]
        iszero=np.isclose(reconstructed,0,atol=1e-10);isone=np.isclose(reconstructed,1,atol=1e-10)
        if not np.all(iszero|isone):raise ValueError('training input is not binary after inverse scaling')
        state_rows=[]
        for state in range(2):
            weights=posterior[:,state];weight_sum=float(weights.sum())
            state_rows.append({'state':state,'posterior_weight':weight_sum,'posterior_weighted_flag_one_share':float(weights[isone].sum()/weight_sum),
                'posterior_weighted_flag_one_count':float(weights[isone].sum()),'posterior_weighted_flag_zero_count':float(weights[iszero].sum())})
    result={'feature':'gold_is_upside_tail_252','source_definition':'return >= previous 252-observation 95th-percentile return',
            'horizon':20,'training_windows':len(train[0]),'token_count_in_overlapping_windows':len(flat),
            'window_tokens_are_not_independent_or_unique_dates':True,'binary_values_after_training_imputation_and_inverse_scaling':True,
            'flag_one_tokens':int(isone.sum()),'flag_zero_tokens':int(iszero.sum()),'states':state_rows,
            'posterior_note':'training-sequence smoothed state posteriors used by HMM fit; not live filtered probabilities',
            'caveat':'counts include repeated observations from overlapping windows and any values filled by training-fitted imputation'}
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
