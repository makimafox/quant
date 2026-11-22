"""Verify saved selected configurations against fingerprinted validation trials."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from quant.models.gold_benchmark_data import load_benchmark
from quant.models.gold_permutation_feature_run import (ALL_MODELS, EARLY_MODELS, ATTENTION_MODELS,
                                                        EARLY_RUN, ATTENTION_RUN, HYBRID_RUN)
ROOT=Path('reports/models/gold/online-40/base')

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def run(output):
    output.mkdir(parents=True,exist_ok=True);path=output/'selection_provenance.csv'
    if path.exists():raise FileExistsError(f'refusing to overwrite {path}')
    benchmark=load_benchmark(); settings=json.loads((ROOT/'settings.json').read_text())
    selected=pd.read_csv(ROOT/'results.csv',float_precision='round_trip')
    trial_rows=pd.read_csv(ROOT/'source_trials.csv',float_precision='round_trip')
    sources={}
    for directory in (EARLY_RUN,ATTENTION_RUN,HYBRID_RUN):
        manifest=json.loads((directory/'manifest.json').read_text())
        if sha(directory/'manifest.json')!=settings['source_run_manifests'][str(directory)]:raise ValueError('source manifest hash mismatch')
        if sha(directory/'trials.csv')!=manifest['artifacts']['trials.csv']:raise ValueError('source exported trial hash mismatch')
        if manifest['settings']['benchmark_sha256']!=benchmark.contract_sha256:raise ValueError('source benchmark changed')
        sources[directory]=pd.read_csv(directory/'trials.csv',float_precision='round_trip')
    rows=[]
    for h in (1,5,20):
        for name in ALL_MODELS:
            directory=EARLY_RUN if name in EARLY_MODELS else ATTENTION_RUN if name in ATTENTION_MODELS else HYBRID_RUN
            pool=sources[directory]; pool=pool[(pool.model==name)&(pool.horizon==h)&(pool.state=='COMPLETE')].copy()
            if pool.empty or pool.validation_rmse.isna().any():raise ValueError(f'missing validation scores {name} {h}')
            best=pool.sort_values(['validation_rmse','trial']).iloc[0]
            result=selected[(selected.model==name)&(selected.horizon==h)]
            exported=trial_rows[(trial_rows.model==name)&(trial_rows.horizon==h)]
            if len(result)!=1 or len(exported)!=1:raise ValueError('duplicate or missing result')
            record=result.iloc[0];ref=exported.iloc[0]
            number_ok=int(record.source_tuned_trial)==int(best.trial)==int(ref.source_trial)
            params_ok=json.loads(record.configuration_reused)==json.loads(best.parameters)
            value_ok=np.isclose(float(ref.source_validation_rmse_full_features),float(best.validation_rmse),rtol=1e-13,atol=1e-15)
            rows.append({'model':name,'horizon':h,'source_run':str(directory),'complete_trials':len(pool),
                         'source_trial':int(best.trial),'validation_rmse':float(best.validation_rmse),
                         'trial_matches':number_ok,'parameters_match':params_ok,'validation_value_matches':bool(value_ok),
                         'status':'PASS' if number_ok and params_ok and value_ok else 'FAIL'})
    frame=pd.DataFrame(rows);frame.to_csv(path,index=False,float_format='%.17g')
    print(frame.status.value_counts().to_dict(),'rows',len(frame))
    if not frame.status.eq('PASS').all():print(frame[frame.status!='PASS'].to_string(index=False));raise SystemExit(1)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
