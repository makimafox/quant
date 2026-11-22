"""Compare saved delta-model states to independently expressed paper equations."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from quant.models.gold_benchmark_data import load_benchmark
from quant.models.gold_permutation_feature_run import apply_mask
from quant.models.gold_optuna_early import make_neural
ROOT=Path('reports/models/gold/online-40/base')

def run(output):
    output.mkdir(parents=True,exist_ok=True); path=output/'paper_recurrence_validation.csv'
    if path.exists(): raise FileExistsError(f'refusing to overwrite {path}')
    b=load_benchmark(); sel=json.loads((ROOT/'selected_features.json').read_text()); rows=[]
    torch.set_num_threads(1)
    for horizon in (1,5,20):
        mask=np.isin(b.feature_names,sel[str(horizon)]['feature_ids'])
        _, windows, _=apply_mask(b.batch(horizon,'evaluation'),mask)
        inputs=torch.tensor(windows[:8],dtype=torch.float32)
        for name in ('neural_deltanet2','delta_rule','gdn','kda'):
            ckpt=torch.load(ROOT/f'{name}_h{horizon}.pt',map_location='cpu',weights_only=True)
            model=make_neural(name,ckpt['configuration']);model.load_state_dict(ckpt['state_dict']);model.eval()
            with torch.inference_mode():
                hidden=model.input_proj(inputs)
                raw=(model.q_proj(hidden),model.k_proj(hidden),model.v_proj(hidden))
                projected=[]
                for value,conv in zip(raw,(model.q_conv,model.k_conv,model.v_conv)):
                    zeros=value.new_zeros((len(value),model.conv_size-1,value.shape[-1]))
                    projected.append(F.silu(conv(torch.cat((zeros,value),dim=1).transpose(1,2)).transpose(1,2)))
                _,key,value=projected
                key=F.normalize(key,dim=-1,eps=1e-6).cpu().numpy().astype(float)
                value=value.cpu().numpy().astype(float)
                if name=='neural_deltanet2':
                    erase=model.erase(hidden).sigmoid().cpu().numpy().astype(float)
                    write=model.write(hidden).sigmoid().cpu().numpy().astype(float)
                else:
                    beta=model.beta(hidden).sigmoid().cpu().numpy().astype(float)
                if name=='delta_rule':
                    decay=np.ones((len(inputs),inputs.shape[1],1))
                else:
                    decay=torch.exp(-model.log_decay_rate.exp()*F.softplus(model.forget(hidden)+model.decay_bias)).cpu().numpy().astype(float)
                _,(actual,_)=model(inputs); actual=actual.cpu().numpy()
            expected=np.zeros(actual.shape,dtype=np.float64)
            # Formulas use the paper's matrix orientation; separately express
            # the rank-one edit through an explicit identity/outer matrix product.
            for i in range(len(inputs)):
                for t in range(inputs.shape[1]):
                    k=key[i,t]; v=value[i,t]; decayed=expected[i]*decay[i,t,:,None]
                    e=erase[i,t]*k if name=='neural_deltanet2' else beta[i,t,0]*k
                    z=write[i,t]*v if name=='neural_deltanet2' else beta[i,t,0]*v
                    expected[i]=(np.eye(len(k))-np.outer(k,e))@decayed+np.outer(k,z)
            err=float(np.max(np.abs(expected-actual)))
            passed=np.allclose(expected,actual,atol=2e-6,rtol=1e-5)
            rows.append({'model':name,'horizon':horizon,'real_windows':len(inputs),'max_state_error':err,
                         'equations':'9-10' if name=='neural_deltanet2' else {'delta_rule':'5','gdn':'6','kda':'7'}[name],
                         'status':'PASS' if passed else 'FAIL'})
    result=pd.DataFrame(rows);result.to_csv(path,index=False,float_format='%.17g');print(result.to_string(index=False))
    if not result.status.eq('PASS').all(): raise SystemExit(1)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
