"""Link observed HMM convergence findings to saved model/horizon results."""
import argparse
from pathlib import Path
import pandas as pd

def run(output, convergence):
    output.mkdir(parents=True,exist_ok=True);path=output/'hmm_affected_model_pairs.csv'
    if path.exists():raise FileExistsError(f'refusing to overwrite {path}')
    checks=pd.read_csv(convergence,float_precision='round_trip')
    results=pd.read_csv('reports/models/gold/online-40/base/results.csv',float_precision='round_trip')
    rows=[]
    for row in checks.itertuples():
        if row.last_likelihood_change < 0:
            affected=results[(results.horizon==row.horizon)&results.model.str.contains('hmm')]
            for model in affected.itertuples():
                rows.append({'model':model.model,'horizon':int(row.horizon),'rmse':model.rmse,
                    'selected_hmm_seed':int(row.selected_seed),'last_likelihood_change':row.last_likelihood_change,
                    'finding':'selected_feature_fit_accepted_small_negative_likelihood_change',
                    'causal_effect_on_residual_gap':'not_established'})
    pd.DataFrame(rows).to_csv(path,index=False,float_format='%.17g')
    print('affected model/horizon rows',len(rows))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--convergence',type=Path,default=Path('reports/online_learning_audit/hmm_convergence_validation.csv'))
    a=p.parse_args();run(a.output,a.convergence)
