"""Perturb real future/immature labels in every saved residual-learning path."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from quant.models.gold_benchmark_data import load_benchmark
from quant.models.gold_online_pipeline import online_residual_forecast
from quant.models.gold_permutation_feature_run import ALL_MODELS
ROOT=Path('reports/models/gold/online-40')

def run(output):
    output.mkdir(parents=True,exist_ok=True);path=output/'residual_causality_validation.csv'
    if path.exists():raise FileExistsError(f'refusing to overwrite {path}')
    b=load_benchmark();selection=json.loads((ROOT/'base/selected_features.json').read_text())
    rate=json.loads((ROOT/'manifest.json').read_text())['learning_rate']
    saved=pd.read_csv(ROOT/'predictions.csv',float_precision='round_trip');rows=[];cut=40
    for h in (1,5,20):
        ids,windows,y=b.batch(h,'evaluation');ids=ids[:64];windows=windows[:64];y=y[:64]
        mask=np.isin(b.feature_names,selection[str(h)]['feature_ids']);x=windows[:,-1,mask]
        future_x=x.copy();future_x[cut:]=future_x[cut:][::-1]
        future_y=y.copy();future_y[cut:]=future_y[cut:][::-1]
        immature=np.flatnonzero((np.arange(len(ids))<=cut)&(ids+h>ids[cut]))
        immature_y=y.copy()
        if len(immature)>1:immature_y[immature]=np.roll(immature_y[immature],1)
        else:immature_y[immature[0]]=y[cut+1]
        if np.array_equal(immature_y,y) or np.array_equal(future_y,y) or np.array_equal(future_x,x):raise ValueError('real-data perturbation did not change inputs')
        matured=np.flatnonzero((np.arange(len(ids))<cut)&(ids+h<=ids[cut]));origin=int(matured[-1])
        replacement=int(np.argmax(np.abs(y-y[origin])));matured_y=y.copy();matured_y[origin]=y[replacement]
        if matured_y[origin]==y[origin]:raise ValueError('positive control did not change the label')
        for name in ALL_MODELS:
            part=saved[(saved.model==name)&(saved.horizon==h)].iloc[:len(ids)]
            if not np.array_equal(part.sample_id,ids):raise ValueError('saved origin mismatch')
            base=part.base_prediction.to_numpy();future_base=base.copy();future_base[cut:]=future_base[cut:][::-1]
            pred,_,_=online_residual_forecast(ids,x,y,base,h,rate)
            future_pred,_,_=online_residual_forecast(ids,future_x,future_y,future_base,h,rate)
            immature_pred,_,_=online_residual_forecast(ids,x,immature_y,base,h,rate)
            matured_pred,_,_=online_residual_forecast(ids,x,matured_y,base,h,rate)
            saved_diff=float(np.max(np.abs(pred-part.prediction.to_numpy())))
            future_diff=float(np.max(np.abs(pred[:cut]-future_pred[:cut])))
            immature_diff=float(np.max(np.abs(pred[:cut+1]-immature_pred[:cut+1])))
            maturity_time=ids[origin]+h;before=ids<maturity_time
            before_diff=float(np.max(np.abs(pred[before]-matured_pred[before])))
            after_diff=float(abs(pred[cut]-matured_pred[cut]))
            ok=saved_diff<1e-14 and future_diff<1e-14 and immature_diff<1e-14 and before_diff<1e-14 and after_diff>1e-14
            rows.append({'model':name,'horizon':h,'observations':len(ids),'probe_origin':int(ids[cut]),
                'immature_labels_changed':len(immature),'positive_control_origin':int(ids[origin]),
                'positive_control_maturity_index':int(maturity_time),'max_saved_prediction_difference':saved_diff,
                'max_future_prefix_difference':future_diff,'max_immature_prefix_difference':immature_diff,
                'max_before_maturity_difference':before_diff,'matured_positive_control_difference':after_diff,
                'status':'PASS' if ok else 'FAIL'})
    frame=pd.DataFrame(rows)
    if len(frame)!=120:raise ValueError('expected 120 paths')
    frame.to_csv(path,index=False,float_format='%.17g')
    print(frame.status.value_counts().to_dict(),'max_immature_difference',frame.max_immature_prefix_difference.max(),
          'min_matured_positive_control',frame.matured_positive_control_difference.min())
    if not frame.status.eq('PASS').all():print(frame[frame.status!='PASS'].to_string(index=False));raise SystemExit(1)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
