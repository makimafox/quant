"""Exploratory paired block-bootstrap statistics with Holm adjustment."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from quant.models.metrics import holm_adjust

ROOT=Path('reports/models/gold/online-40/predictions.csv')

def run(output):
    output.mkdir(parents=True,exist_ok=True)
    paths=[output/'statistical_adjusted_10000.csv', output/'rolling_paired_losses_10000.csv']
    if any(path.exists() for path in paths): raise FileExistsError('refusing to overwrite statistical artifacts')
    data=pd.read_csv(ROOT,float_precision='round_trip');rng=np.random.default_rng(1729);records=[];rolling=[]
    # This analysis is post-hoc on an exposed holdout. Holm controls familywise
    # error under arbitrary dependence if the individual bootstrap p-values are
    # valid; finite sample, stationarity and block-length validity remain open.
    for (name,h),d in data.groupby(['model','horizon'],sort=True):
        ids=d.sample_id.to_numpy()
        if np.any(np.diff(ids)<=0): raise ValueError('origin indices are not ordered')
        e=d.actual.to_numpy()-d.base_prediction.to_numpy(); eo=d.actual.to_numpy()-d.prediction.to_numpy()
        delta=eo**2-e**2; n=len(delta); block=max(int(h),int(np.ceil(n**(1/3))))
        repetitions=10000; samples=rng.integers(0,n,(repetitions,int(np.ceil(n/block))))
        boot=delta[(samples[:,:,None]+np.arange(block))%n].reshape(repetitions,-1)[:,:n].mean(axis=1)
        observed=float(delta.mean()); centered=boot-observed
        p=float((1+np.count_nonzero(np.abs(centered)>=abs(observed)))/(repetitions+1))
        bounds=np.quantile(boot,[0.025,0.975]);window=50
        for i,mean in enumerate(pd.Series(delta).rolling(window).mean().to_numpy()):
            if np.isfinite(mean): rolling.append({'model':name,'horizon':h,'sample_id':int(ids[i]),'rolling_window_observations':window,'rolling_mean_loss_difference':float(mean)})
        records.append({'model':name,'horizon':h,'n':n,'mean_paired_loss_difference':observed,
                        'bootstrap_ci_95_low':float(bounds[0]),'bootstrap_ci_95_high':float(bounds[1]),
                        'bootstrap_two_sided_p':p,'block_length':block,'bootstrap_replicates':repetitions,
                        'share_improved':float(np.mean(delta<0)),'share_degraded':float(np.mean(delta>0)),
                        'status':'EXPLORATORY_PREVIOUSLY_EXPOSED'})
    if len(records)!=120:raise ValueError('expected 120 comparisons')
    adjusted=holm_adjust([r['bootstrap_two_sided_p'] for r in records])
    for row,adj in zip(records,adjusted):row['holm_p_across_120']=adj
    out=pd.DataFrame(records);out.to_csv(paths[0],index=False,float_format='%.17g')
    pd.DataFrame(rolling).to_csv(paths[1],index=False,float_format='%.17g')
    print('pairs',len(out),'adjusted p < .05',int((out.holm_p_across_120<.05).sum()),'rolling rows',len(rolling))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
