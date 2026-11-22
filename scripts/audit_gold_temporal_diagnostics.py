"""Describe time variation in saved paired forecast losses; no fitting or tuning."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path('reports/models/gold/online-40/predictions.csv')

def run(output):
    output.mkdir(parents=True,exist_ok=True);path=output/'temporal_diagnostics.csv'
    if path.exists():raise FileExistsError(f'refusing to overwrite {path}')
    forecasts=pd.read_csv(ROOT,float_precision='round_trip');rows=[]
    for (name,h),data in forecasts.groupby(['model','horizon'],sort=True):
        if not data.sample_id.is_monotonic_increasing or data.sample_id.duplicated().any():raise ValueError('unordered or duplicate sample')
        for block,ix in enumerate(np.array_split(np.arange(len(data)),4),start=1):
            p=data.iloc[ix];e=p.actual.to_numpy()-p.base_prediction.to_numpy();c=p.online_correction.to_numpy()
            eo=p.actual.to_numpy()-p.prediction.to_numpy();delta=eo**2-e**2
            rows.append({'model':name,'horizon':h,'block':block,'n':len(p),'first_origin':int(p.sample_id.iloc[0]),
                'last_origin':int(p.sample_id.iloc[-1]),'first_date':p.observation_date.iloc[0],
                'last_date':p.observation_date.iloc[-1],'base_residual_mean':float(e.mean()),
                'base_residual_rms':float(np.sqrt(np.mean(e**2))),'base_residual_std':float(np.std(e)),
                'correction_mean':float(c.mean()),'correction_rms':float(np.sqrt(np.mean(c**2))),
                'correction_residual_correlation':float(np.corrcoef(c,e)[0,1]),
                'mean_squared_correction':float(np.mean(c**2)),
                'twice_mean_residual_correction_product':float(2*np.mean(e*c)),
                'mse_difference':float(delta.mean()),'online_rmse':float(np.sqrt(np.mean(eo**2))),
                'share_observations_improved':float(np.mean(delta<0))})
    frame=pd.DataFrame(rows)
    if len(frame)!=480 or not np.isfinite(frame.select_dtypes(include='number').to_numpy()).all():raise ValueError('incomplete or nonfinite temporal diagnostics')
    frame.to_csv(path,index=False,float_format='%.17g')
    print(frame.groupby(['horizon','block'])[['base_residual_rms','correction_rms','mse_difference']].median().to_string())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
