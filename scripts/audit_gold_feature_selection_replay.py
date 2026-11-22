"""Replay the saved train-only permutation selector on real benchmark windows."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from quant.models.gold_benchmark_data import load_benchmark
from quant.models.gold_permutation_feature_run import permutation_ranking
ROOT=Path('reports/models/gold/online-40/base')

def run(output):
    output.mkdir(parents=True,exist_ok=True);destination=output/'feature_selection_replay.csv'
    if destination.exists():raise FileExistsError(f'refusing to overwrite {destination}')
    benchmark=load_benchmark(); selected=json.loads((ROOT/'selected_features.json').read_text())
    settings=json.loads((ROOT/'settings.json').read_text()); rows=[]
    with threadpool_limits(limits=1):
        for h in (1,5,20):
            table,names,mask,info=permutation_ranking(benchmark.batch(h,'train'),benchmark.feature_names,
                horizon=h,selected_count=settings['selected_count_per_horizon'],repeats=settings['permutation_repeats'])
            saved=pd.read_csv(ROOT/f'permutation_importance_h{h}.csv')
            exact_order=table.feature_id.tolist()==saved.feature_id.tolist()
            exact_selection=names==selected[str(h)]['feature_ids']
            diff=float(np.max(np.abs(table.permutation_rmse_increase-saved.permutation_rmse_increase)))
            score_close=np.allclose(table.permutation_rmse_increase,saved.permutation_rmse_increase,rtol=1e-9,atol=1e-12)
            pass_=exact_order and exact_selection and score_close and int(mask.sum())==len(names)
            rows.append({'horizon':h,'feature_count':len(table),'selected_count':len(names),
                         'ranking_order_matches':exact_order,'selection_matches':exact_selection,
                         'max_abs_importance_difference':diff,'train_rows':info['train_rows'],
                         'ranking_rows':info['ranking_rows'],'status':'PASS' if pass_ else 'FAIL'})
    result=pd.DataFrame(rows);result.to_csv(destination,index=False,float_format='%.17g');print(result.to_string(index=False))
    if not result.status.eq('PASS').all():raise SystemExit(1)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
