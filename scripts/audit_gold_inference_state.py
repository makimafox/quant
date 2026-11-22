"""Check neural inference repeatability, batch isolation, and immutable parameters."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from quant.models.gold_benchmark_data import load_benchmark
from quant.models.gold_permutation_feature_run import (ALL_MODELS, CLASSICAL, EARLY_MODELS, ATTENTION_MODELS,
                                                        apply_mask, predict_one)
from quant.models.gold_optuna_early import make_neural
from quant.models.gold_full_attention_optuna import build_model
from quant.models.gold_attention_classical_optuna import build
import json

ROOT=Path('reports/models/gold/online-40/base')

def run(output):
    output.mkdir(parents=True,exist_ok=True)
    path=output/'inference_state_validation.csv'
    if path.exists(): raise FileExistsError(f'refusing to overwrite {path}')
    b=load_benchmark(); selected=json.loads((ROOT/'selected_features.json').read_text())
    cache={'feature_names':b.feature_names}; rows=[]; torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for h in (1,5,20):
            mask=np.isin(b.feature_names,selected[str(h)]['feature_ids'])
            train=apply_mask(b.batch(h,'train'),mask); valid=apply_mask(b.batch(h,'validation'),mask)
            batch=tuple(a[:12] for a in apply_mask(b.batch(h,'evaluation'),mask))
            order=np.arange(len(batch[0]))[::-1].copy()
            for name in ALL_MODELS:
                if name in CLASSICAL: continue
                checkpoint=torch.load(ROOT/f'{name}_h{h}.pt',map_location='cpu',weights_only=True)
                params=checkpoint['configuration']
                if name in EARLY_MODELS: model=make_neural(name,params)
                elif name in ATTENTION_MODELS: model=build_model(name,params,117,8)
                else: model=build(name,params,117,8)
                model.load_state_dict(checkpoint['state_dict'],strict=True)
                before={k:v.detach().clone() for k,v in model.state_dict().items()}
                fitted=(model,checkpoint['target_scale'],None,None)
                a=predict_one(name,fitted,h,train,valid,batch,mask,cache,'cpu')
                repeat=predict_one(name,fitted,h,train,valid,batch,mask,cache,'cpu')
                reversed_batch=tuple(a[order] for a in batch)
                reordered=predict_one(name,fitted,h,train,valid,reversed_batch,mask,cache,'cpu')[order]
                state_unchanged=all(torch.equal(value,model.state_dict()[key]) for key,value in before.items())
                same=np.array_equal(a,repeat)
                batch_error=float(np.max(np.abs(a-reordered)))
                passed=state_unchanged and same and np.allclose(a,reordered,atol=2e-8,rtol=2e-5)
                rows.append({'model':name,'horizon':h,'input_count':len(a),'max_batch_order_difference':batch_error,
                             'repeat_exact':same,'state_unchanged':state_unchanged,'status':'PASS' if passed else 'FAIL'})
    result=pd.DataFrame(rows);result.to_csv(path,index=False,float_format='%.17g')
    print(result.status.value_counts().to_dict(), 'max_batch_order_difference',result.max_batch_order_difference.max())
    if not result.status.eq('PASS').all():
        print(result[result.status!='PASS'].to_string(index=False));raise SystemExit(1)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
