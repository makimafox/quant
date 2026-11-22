"""Independently check causal multihead attention on saved real-data models."""
from __future__ import annotations
import argparse,json,math
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from quant.models.gold_benchmark_data import load_benchmark
from quant.models.gold_permutation_feature_run import ATTENTION_MODELS,ATTENTION_HYBRIDS,apply_mask,predict_one
from quant.models.gold_full_attention_optuna import build_model
from quant.models.gold_attention_classical_optuna import build
ROOT=Path('reports/models/gold/online-40/base')

def run(output):
    output.mkdir(parents=True,exist_ok=True);path=output/'attention_equation_validation.csv'
    if path.exists():raise FileExistsError(f'refusing to overwrite {path}')
    b=load_benchmark();selected=json.loads((ROOT/'selected_features.json').read_text());rows=[];cache={'feature_names':b.feature_names}
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for h in (1,5,20):
            mask=np.isin(b.feature_names,selected[str(h)]['feature_ids'])
            train=apply_mask(b.batch(h,'train'),mask);valid=apply_mask(b.batch(h,'validation'),mask)
            evaluation=tuple(a[:8] for a in apply_mask(b.batch(h,'evaluation'),mask))
            for name in (*ATTENTION_MODELS,*ATTENTION_HYBRIDS):
                ckpt=torch.load(ROOT/f'{name}_h{h}.pt',map_location='cpu',weights_only=True);params=ckpt['configuration']
                model=build_model(name,params,117,8) if name in ATTENTION_MODELS else build(name,params,117,8)
                model.load_state_dict(ckpt['state_dict'],strict=True);model.eval();attention=model.encoder.attention;captured=[]
                def capture(module,args,kwargs,result):captured.append((args[0].detach().cpu().numpy(),kwargs['attn_mask'].cpu().numpy(),result[0].detach().cpu().numpy()))
                hook=attention.register_forward_hook(capture,with_kwargs=True)
                try:predict_one(name,(model,ckpt['target_scale'],None,None),h,train,valid,evaluation,mask,cache,'cpu')
                finally:hook.remove()
                if len(captured)!=1:raise ValueError('unexpected attention invocation count')
                x,mask_value,actual=captured[0];x=x.astype(float);batch_size,t,dim=x.shape;heads=attention.num_heads;head_dim=dim//heads
                expected_mask=np.triu(np.ones((t,t),dtype=bool),k=1)
                if not np.array_equal(mask_value,expected_mask):raise ValueError('causal attention mask mismatch')
                weights=attention.in_proj_weight.detach().cpu().numpy().astype(float)
                biases=attention.in_proj_bias.detach().cpu().numpy().astype(float)
                qkv=x@weights.T+biases;q,k,v=np.split(qkv,3,axis=-1)
                q=q.reshape(batch_size,t,heads,head_dim).transpose(0,2,1,3)
                k=k.reshape(batch_size,t,heads,head_dim).transpose(0,2,1,3)
                v=v.reshape(batch_size,t,heads,head_dim).transpose(0,2,1,3)
                score=(q@k.transpose(0,1,3,2))/math.sqrt(head_dim);score=np.where(expected_mask,-np.inf,score)
                score-=score.max(axis=-1,keepdims=True);probability=np.exp(score);probability/=probability.sum(axis=-1,keepdims=True)
                context=(probability@v).transpose(0,2,1,3).reshape(batch_size,t,dim)
                out_weight=attention.out_proj.weight.detach().cpu().numpy().astype(float)
                out_bias=attention.out_proj.bias.detach().cpu().numpy().astype(float)
                expected=context@out_weight.T+out_bias
                diff=float(np.max(np.abs(expected-actual)));ok=np.allclose(expected,actual,atol=2e-6,rtol=1e-5)
                rows.append({'model':name,'horizon':h,'windows':batch_size,'head_count':heads,'mask_correct':True,
                             'max_attention_output_difference':diff,'status':'PASS' if ok else 'FAIL'})
    result=pd.DataFrame(rows)
    if len(result)!=48:raise ValueError('expected 48 attention/horizon checks')
    result.to_csv(path,index=False,float_format='%.17g');print(result.status.value_counts().to_dict(),'max_error',result.max_attention_output_difference.max())
    if not result.status.eq('PASS').all():print(result[result.status!='PASS'].to_string(index=False));raise SystemExit(1)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
