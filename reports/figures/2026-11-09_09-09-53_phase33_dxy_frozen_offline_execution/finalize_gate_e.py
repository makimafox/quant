"""Finalize descriptive summaries from saved Phase33 outputs; no training, scoring, or bootstrap rerun."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd

RUN=Path(__file__).resolve().parent
KEY=['symbol','horizon','outer_fold','origin_trade_date','target_end_trade_date']
def main():
    rows=pd.read_csv(RUN/'paired_forecasts.csv')
    result=json.loads((RUN/'model_results.json').read_text())
    if len(rows)!=3727 or rows.duplicated(KEY).any(): raise ValueError('paired row count/key mismatch')
    out={}
    for h in (1,5,20):
        d=rows[rows.horizon==h]
        saved=result['horizons'][str(h)]
        pooled={'ridge':float(d.ridge_qlike.to_numpy().mean()),'ewma':float(d.ewma_qlike.to_numpy().mean()),'delta':float(d.paired_delta_ridge_minus_ewma.to_numpy().mean())}
        if abs(pooled['ridge']-saved['pooled_ridge_qlike'])>1e-15 or abs(pooled['ewma']-saved['pooled_ewma_qlike'])>1e-15 or abs(pooled['delta']-saved['mean_paired_delta'])>1e-15: raise ValueError(f'pooled summary mismatch at h={h}')
        folds=[]
        for f in (1,2,3):
            q=d[d.outer_fold==f]
            folds.append({'fold':f,'n':len(q),'ridge_qlike':float(q.ridge_qlike.to_numpy().mean()),'ewma_qlike':float(q.ewma_qlike.to_numpy().mean()),'mean_delta':float(q.paired_delta_ridge_minus_ewma.to_numpy().mean())})
        out[str(h)]={'matched_rows':len(d),**pooled,'bootstrap_upper_bound':saved['bootstrap']['upper_bound'],'bootstrap_quantile':saved['bootstrap']['upper_quantile'],'gate_horizon_pass':saved['gate_horizon_pass'],'folds':folds}
    stats={'schema_version':1,'gate':'E','status':'GATE_E_PASS_PROVISIONAL_PENDING_GATE_F','formula':'ln(max(f,1e-12))+y/max(f,1e-12)','floor':1e-12,'pair_key':KEY,'delta_definition':'ridge_qlike-ewma_qlike','horizon_summaries':out,'joint_frozen_gate_pass':all(out[str(h)]['gate_horizon_pass'] for h in (1,5,20)),'pooled_summaries_recomputed_from_saved_roundtrip_rows':True,'bootstrap_recomputed_in_finalizer':False,'source_result_file_sha256':hashlib.sha256((RUN/'model_results.json').read_bytes()).hexdigest(),'paired_forecasts_sha256':hashlib.sha256((RUN/'paired_forecasts.csv').read_bytes()).hexdigest(),'fold_metrics_sha256':hashlib.sha256((RUN/'fold_metrics.csv').read_bytes()).hexdigest(),'decision_pending_independent_gate_f':True,'notes':['Finalizer performs only arithmetic means over already-saved row QLIKE/deltas. It does not invoke a scorer, refit models, regenerate forecasts, or rerun bootstrap.','Phase32 freezes bootstrap method/seed/count/pooling/quantile level; Phase33 records one concrete RNG stream order and NumPy linear quantile method. Independent Gate F must replay.']}
    (RUN/'gate_e_statistics.json').write_text(json.dumps(stats,indent=2)+'\n')
    print('Gate E summaries finalized from saved outputs; no model fit, score, or bootstrap rerun.')
if __name__=='__main__': main()
