"""Replay all classical base-model predictions on the frozen real data."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from autogluon.tabular import TabularPredictor
from quant.models.gold_benchmark_data import load_benchmark
from quant.models.gold_permutation_feature_run import CLASSICAL, apply_mask, fit_one

ROOT=Path('reports/models/gold/online-40/base')

def run(output):
    output.mkdir(parents=True, exist_ok=True)
    destination = output / 'classical_replay.csv'
    if destination.exists():
        raise FileExistsError(f'refusing to overwrite audit artifact: {destination}')
    b=load_benchmark(); selected=json.loads((ROOT/'selected_features.json').read_text())
    predictions=pd.read_csv(ROOT/'predictions.csv',float_precision='round_trip')
    results=pd.read_csv(ROOT/'results.csv'); rows=[]; cache={'feature_names':b.feature_names}
    with threadpool_limits(limits=1):
        for h in (1,5,20):
            mask=np.isin(b.feature_names,selected[str(h)]['feature_ids'])
            train=apply_mask(b.batch(h,'train'),mask); valid=apply_mask(b.batch(h,'validation'),mask)
            evaluation=apply_mask(b.batch(h,'evaluation'),mask)
            for name in CLASSICAL:
                params=json.loads(results[(results.model==name)&(results.horizon==h)].configuration_reused.iloc[0])
                if name=='autogluon':
                    model=TabularPredictor.load(str((ROOT/'autogluon_trials'/f'h{h}_trial{700000+h}').resolve()))
                    names=[f'lag{lag}__{column}' for lag in range(7,-1,-1) for column in b.feature_names]
                    assert model.features()==names
                    x=evaluation[1]; pred=model.predict(pd.DataFrame(x.reshape(len(x),-1),columns=names)).to_numpy(float)
                    origin='saved_autogluon_model'
                else:
                    fn,_,_,_=fit_one(name,params,h,train,valid,mask,cache,ROOT,epochs=50,patience=5,device='cpu')
                    pred=fn(evaluation); origin='refit_from_train'
                actual=predictions[(predictions.model==name)&(predictions.horizon==h)].prediction.to_numpy()
                diff=float(np.max(np.abs(pred-actual))); passed=np.allclose(pred,actual,rtol=2e-5,atol=2e-8)
                rows.append({'model':name,'horizon':h,'sample_count':len(pred),'replay_method':origin,'max_abs_difference':diff,'status':'PASS' if passed else 'FAIL'})
    output=pd.DataFrame(rows); output.to_csv(destination,index=False,float_format='%.17g')
    print(output.status.value_counts().to_dict(),'max_diff',output.max_abs_difference.max(),'rows',len(output))
    if (output.status!='PASS').any(): print(output[output.status!='PASS'].to_string(index=False)); raise SystemExit(1)

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('reports/online_learning_audit'))
    run(parser.parse_args().output)
