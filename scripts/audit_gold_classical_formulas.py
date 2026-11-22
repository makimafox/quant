"""Independent real-data ridge, RLS, kernel-regression and HMM formula checks."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits
from quant.models.gold_benchmark_data import load_benchmark
from quant.models.gold_permutation_feature_run import apply_mask,selected_hmm
ROOT=Path('reports/models/gold/online-40/base')

def run(output):
    output.mkdir(parents=True,exist_ok=True);path=output/'classical_formula_validation.csv'
    if path.exists():raise FileExistsError(f'refusing to overwrite {path}')
    b=load_benchmark();selection=json.loads((ROOT/'selected_features.json').read_text())
    results=pd.read_csv(ROOT/'results.csv');saved=pd.read_csv(ROOT/'predictions.csv',float_precision='round_trip')
    cache={'feature_names':b.feature_names};rows=[]
    with threadpool_limits(limits=1):
        for h in (1,5,20):
            mask=np.isin(b.feature_names,selection[str(h)]['feature_ids'])
            train=apply_mask(b.batch(h,'train'),mask);batch=tuple(a[:22] for a in apply_mask(b.batch(h,'evaluation'),mask))
            ids,x,y=batch;tx=train[1].reshape(len(train[1]),-1);ex=x.reshape(len(x),-1)
            X=np.column_stack((np.ones(len(tx)),tx));Z=np.column_stack((np.ones(len(ex)),ex))
            for name in ('ridge','online_rls','nadaraya_watson','hmm'):
                params=json.loads(results[(results.model==name)&(results.horizon==h)].configuration_reused.iloc[0]);pred=[]
                if name in ('ridge','online_rls'):
                    gram=X.T@X;rhs=X.T@train[2];alpha=params['alpha'];penalty=np.eye(X.shape[1])*alpha
                    if name=='ridge':penalty[0,0]=0
                    for i,t in enumerate(ids):
                        eligible=np.flatnonzero(ids[:i]+h<=t) if name=='online_rls' else np.empty(0,dtype=int)
                        z=Z[eligible];A=gram+penalty+z.T@z;v=rhs+z.T@y[eligible]
                        pred.append(Z[i]@np.linalg.solve(A,v))
                elif name=='nadaraya_watson':
                    for query in ex:
                        squared=np.sum((tx-query)**2,axis=1);logw=-squared/(2*params['bandwidth']**2)
                        weights=np.exp(logw-logw.max());pred.append(float(weights@train[2]/weights.sum()))
                else:
                    model=selected_hmm(h,params.get('states',2),train,mask,cache);x_compact=x[:,:,mask]
                    hmm=model.hmm;var=hmm._covars_;means=hmm.means_
                    with np.errstate(divide='ignore'):
                        start=np.log(hmm.startprob_);trans=np.log(hmm.transmat_)
                    for window in x_compact:
                        emissions=-.5*(np.log(2*np.pi*var)[None,:,:]+((window[:,None,:]-means)**2)/var[None,:,:]).sum(axis=2)
                        a=start+emissions[0];a-=logsumexp(a)
                        for e in emissions[1:]:a=e+logsumexp(a[:,None]+trans,axis=0);a-=logsumexp(a)
                        pred.append(float(np.exp(a)@model.state_means_))
                expected=saved[(saved.model==name)&(saved.horizon==h)].prediction.to_numpy()[:len(ids)]
                diff=float(np.max(np.abs(np.array(pred)-expected)));ok=np.allclose(pred,expected,atol=1e-10,rtol=1e-8)
                rows.append({'model':name,'horizon':h,'n_real_windows':len(ids),'max_abs_prediction_error':diff,
                             'note':'independent formula; HMM fitted parameters reused' if name=='hmm' else 'independent formula',
                             'status':'PASS' if ok else 'FAIL'})
    frame=pd.DataFrame(rows);frame.to_csv(path,index=False,float_format='%.17g');print(frame.to_string(index=False))
    if not frame.status.eq('PASS').all():raise SystemExit(1)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
