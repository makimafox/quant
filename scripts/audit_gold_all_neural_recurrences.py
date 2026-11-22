"""Check every saved neural model's recurrent memory on real observations."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from quant.models.gold_benchmark_data import load_benchmark
from quant.models.gold_permutation_feature_run import ALL_MODELS,CLASSICAL,EARLY_MODELS,ATTENTION_MODELS,apply_mask,predict_one
from quant.models.gold_optuna_early import make_neural
from quant.models.gold_full_attention_optuna import build_model
from quant.models.gold_attention_classical_optuna import build
from quant.models.gated_deltanet2 import GatedDeltaNet2
from quant.models.delta_variants import DeltaVariant
ROOT=Path('reports/models/gold/online-40/base')

def run(output):
    output.mkdir(parents=True,exist_ok=True);path=output/'all_neural_recurrence_validation.csv'
    if path.exists():raise FileExistsError(f'refusing to overwrite {path}')
    b=load_benchmark();selected=json.loads((ROOT/'selected_features.json').read_text())
    cache={'feature_names':b.feature_names};rows=[];torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for horizon in (1,5,20):
            mask=np.isin(b.feature_names,selected[str(horizon)]['feature_ids'])
            train=apply_mask(b.batch(horizon,'train'),mask);valid=apply_mask(b.batch(horizon,'validation'),mask)
            evaluation=tuple(v[:8] for v in apply_mask(b.batch(horizon,'evaluation'),mask))
            for name in ALL_MODELS:
                if name in CLASSICAL:continue
                ckpt=torch.load(ROOT/f'{name}_h{horizon}.pt',map_location='cpu',weights_only=True);p=ckpt['configuration']
                if name in EARLY_MODELS:model=make_neural(name,p)
                elif name in ATTENTION_MODELS:model=build_model(name,p,117,8)
                else:model=build(name,p,117,8)
                model.load_state_dict(ckpt['state_dict'],strict=True);model.eval()
                mixers=[m for m in model.modules() if isinstance(m,GatedDeltaNet2)]
                if len(mixers)!=1:raise ValueError(f'{name} has {len(mixers)} recurrent mixers')
                mixer=mixers[0];captured=[]
                def record(module,args,result):
                    captured.append((args[0].detach().clone(),result[1][0].detach().clone()))
                hook=mixer.register_forward_hook(record)
                try: predict_one(name,(model,ckpt['target_scale'],None,None),horizon,train,valid,evaluation,mask,cache,'cpu')
                finally:hook.remove()
                if len(captured)!=1:raise ValueError('unexpected recurrent mixer call count')
                inputs,actual=captured[0]
                with torch.inference_mode():
                    hidden=mixer.input_proj(inputs);raw=(mixer.q_proj(hidden),mixer.k_proj(hidden),mixer.v_proj(hidden));projected=[]
                    for value,conv in zip(raw,(mixer.q_conv,mixer.k_conv,mixer.v_conv)):
                        zero=value.new_zeros((len(value),mixer.conv_size-1,value.shape[-1]))
                        projected.append(F.silu(conv(torch.cat((zero,value),dim=1).transpose(1,2)).transpose(1,2)))
                    _,k,v=projected;k=F.normalize(k,dim=-1,eps=1e-6).cpu().numpy().astype(float);v=v.cpu().numpy().astype(float)
                    variant=mixer.variant if isinstance(mixer,DeltaVariant) else 'deltanet2'
                    if variant=='deltanet2':
                        erase=mixer.erase(hidden).sigmoid().cpu().numpy().astype(float);write=mixer.write(hidden).sigmoid().cpu().numpy().astype(float)
                    else: beta=mixer.beta(hidden).sigmoid().cpu().numpy().astype(float)
                    if variant=='delta_rule':decay=np.ones((len(inputs),inputs.shape[1],1))
                    else:decay=torch.exp(-mixer.log_decay_rate.exp()*F.softplus(mixer.forget(hidden)+mixer.decay_bias)).cpu().numpy().astype(float)
                actual=actual.cpu().numpy();expected=np.zeros(actual.shape,dtype=np.float64)
                for i in range(len(inputs)):
                    for t in range(inputs.shape[1]):
                        key=k[i,t];value=v[i,t];decayed=expected[i]*decay[i,t,:,None]
                        e=erase[i,t]*key if variant=='deltanet2' else beta[i,t,0]*key
                        z=write[i,t]*value if variant=='deltanet2' else beta[i,t,0]*value
                        expected[i]=(np.eye(len(key))-np.outer(key,e))@decayed+np.outer(key,z)
                difference=float(np.max(np.abs(expected-actual)));ok=np.allclose(expected,actual,atol=2e-6,rtol=1e-5)
                rows.append({'model':name,'horizon':horizon,'variant':variant,'windows':len(inputs),
                             'max_state_error':difference,'status':'PASS' if ok else 'FAIL'})
    frame=pd.DataFrame(rows)
    if len(frame)!=96:raise ValueError('expected 96 neural/horizon checks')
    frame.to_csv(path,index=False,float_format='%.17g');print(frame.status.value_counts().to_dict(),'max_error',frame.max_state_error.max())
    if not frame.status.eq('PASS').all():print(frame[frame.status!='PASS'].to_string(index=False));raise SystemExit(1)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
