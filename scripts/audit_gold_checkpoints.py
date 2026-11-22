"""Replay saved neural checkpoint predictions on real evaluation slices."""
from pathlib import Path
import argparse
import json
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

ROOT = Path('reports/models/gold/online-40/base')

def run(output):
    output.mkdir(parents=True, exist_ok=True)
    destination = output / 'checkpoint_replay.csv'
    if destination.exists():
        raise FileExistsError(f'refusing to overwrite audit artifact: {destination}')
    b=load_benchmark(); selection=json.loads((ROOT/'selected_features.json').read_text())
    recorded=pd.read_csv(ROOT/'predictions.csv',float_precision='round_trip')
    torch.set_num_threads(1); records=[]; cache={'feature_names':b.feature_names}
    with threadpool_limits(limits=1):
        for h in (1,5,20):
            mask=np.isin(b.feature_names,selection[str(h)]['feature_ids'])
            train=apply_mask(b.batch(h,'train'),mask); valid=apply_mask(b.batch(h,'validation'),mask)
            ev=apply_mask(b.batch(h,'evaluation'),mask)
            for name in ALL_MODELS:
                if name in CLASSICAL: continue
                checkpoint=torch.load(ROOT/f'{name}_h{h}.pt',map_location='cpu',weights_only=True)
                params=checkpoint['configuration']
                if name in EARLY_MODELS: model=make_neural(name,params)
                elif name in ATTENTION_MODELS: model=build_model(name,params,117,8)
                else: model=build(name,params,117,8)
                model.load_state_dict(checkpoint['state_dict'],strict=True)
                pred=predict_one(name,(model,checkpoint['target_scale'],None,None),h,train,valid,ev,mask,cache,'cpu')
                expected=recorded[(recorded.model==name)&(recorded.horizon==h)].prediction.to_numpy()[:len(pred)]
                diff=float(np.max(np.abs(pred-expected)))
                records.append({'model':name,'horizon':h,'sample_count':len(pred),'max_abs_difference':diff,'status':'PASS' if np.allclose(pred,expected,rtol=2e-5,atol=2e-8) else 'FAIL'})
    result=pd.DataFrame(records)
    result.to_csv(destination,index=False,float_format='%.17g')
    print(result.status.value_counts().to_dict(),'max_diff',result.max_abs_difference.max(),'rows',len(result))
    if (result.status!='PASS').any(): print(result[result.status!='PASS'].to_string(index=False)); raise SystemExit(1)

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('reports/online_learning_audit'))
    run(parser.parse_args().output)
