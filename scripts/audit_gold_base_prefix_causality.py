"""Check whether later real windows/labels affect earlier base forecasts."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from autogluon.tabular import TabularPredictor
from threadpoolctl import threadpool_limits
from quant.models.gold_benchmark_data import load_benchmark
from quant.models.gold_permutation_feature_run import ALL_MODELS,CLASSICAL,EARLY_MODELS,ATTENTION_MODELS,apply_mask,fit_one,predict_one
from quant.models.gold_optuna_early import make_neural
from quant.models.gold_full_attention_optuna import build_model
from quant.models.gold_attention_classical_optuna import build
ROOT=Path('reports/models/gold/online-40/base')

def run(output):
    output.mkdir(parents=True,exist_ok=True);path=output/'base_prefix_causality.csv'
    if path.exists():raise FileExistsError(f'refusing to overwrite {path}')
    b=load_benchmark();selected=json.loads((ROOT/'selected_features.json').read_text())
    saved=pd.read_csv(ROOT/'predictions.csv',float_precision='round_trip')
    results=pd.read_csv(ROOT/'results.csv');cache={'feature_names':b.feature_names};rows=[];torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for h in (1,5,20):
            mask=np.isin(b.feature_names,selected[str(h)]['feature_ids'])
            train=apply_mask(b.batch(h,'train'),mask);valid=apply_mask(b.batch(h,'validation'),mask)
            ids,x,y=tuple(a[:64] for a in apply_mask(b.batch(h,'evaluation'),mask));cut=32
            changed_x=x.copy();changed_y=y.copy()
            # Reorder existing later real windows and labels without changing early origins.
            changed_x[cut:]=changed_x[cut:][::-1];changed_y[cut:]=changed_y[cut:][::-1]
            if np.array_equal(changed_x,x) or np.array_equal(changed_y,y):raise ValueError('future perturbation did not change inputs')
            altered=(ids,changed_x,changed_y);original=(ids,x,y)
            for name in ALL_MODELS:
                params=json.loads(results[(results.model==name)&(results.horizon==h)].configuration_reused.iloc[0])
                if name=='autogluon':
                    model=TabularPredictor.load(str((ROOT/'autogluon_trials'/f'h{h}_trial{700000+h}').resolve()))
                    columns=[f'lag{lag}__{column}' for lag in range(7,-1,-1) for column in b.feature_names]
                    if model.features()!=columns:raise ValueError('AutoGluon feature order mismatch')
                    def forecast(batch):
                        values=batch[1];return model.predict(pd.DataFrame(values.reshape(len(values),-1),columns=columns)).to_numpy(float)
                elif name in CLASSICAL:
                    fitted=fit_one(name,params,h,train,valid,mask,cache,ROOT,epochs=50,patience=5,device='cpu')
                    def forecast(batch):return predict_one(name,fitted,h,train,valid,batch,mask,cache,'cpu')
                else:
                    checkpoint=torch.load(ROOT/f'{name}_h{h}.pt',map_location='cpu',weights_only=True)
                    if name in EARLY_MODELS:model=make_neural(name,params)
                    elif name in ATTENTION_MODELS:model=build_model(name,params,117,8)
                    else:model=build(name,params,117,8)
                    model.load_state_dict(checkpoint['state_dict'],strict=True)
                    fitted=(model,checkpoint['target_scale'],None,None)
                    def forecast(batch):return predict_one(name,fitted,h,train,valid,batch,mask,cache,'cpu')
                pred=forecast(original);modified=forecast(altered)
                expected=saved[(saved.model==name)&(saved.horizon==h)].prediction.to_numpy()[:len(ids)]
                saved_diff=float(np.max(np.abs(pred-expected)))
                prefix_diff=float(np.max(np.abs(pred[:cut]-modified[:cut])))
                ok=np.allclose(pred,expected,rtol=2e-5,atol=2e-8) and np.allclose(pred[:cut],modified[:cut],rtol=1e-12,atol=1e-14)
                rows.append({'model':name,'horizon':h,'window_count':len(ids),'untouched_prefix_count':cut,
                    'later_real_windows_and_labels_reordered':True,'max_saved_prediction_difference':saved_diff,
                    'max_earlier_prediction_difference':prefix_diff,'status':'PASS' if ok else 'FAIL'})
    frame=pd.DataFrame(rows)
    if len(frame)!=120:raise ValueError('expected 120 paired checks')
    frame.to_csv(path,index=False,float_format='%.17g');print(frame.status.value_counts().to_dict(), 'max_prefix_difference',frame.max_earlier_prediction_difference.max())
    if not frame.status.eq('PASS').all():print(frame[frame.status!='PASS'].to_string(index=False));raise SystemExit(1)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
