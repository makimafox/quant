"""Audit-only queue checks using the frozen real Gold observations."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from quant.models.gold_benchmark_data import load_benchmark
from scripts.audit_gold_stateful_queue import ReplayState,ROOT


def test_replay_queue_rejects_early_missing_and_duplicate_labels_and_resumes():
    b=load_benchmark();h=5;ids,x,y=b.batch(h,'evaluation')
    selected=json.loads((ROOT/'base/selected_features.json').read_text())['5']['feature_ids']
    mask=np.isin(b.feature_names,selected);features=x[0,-1,mask]
    saved=pd.read_csv(ROOT/'predictions.csv',float_precision='round_trip')
    base=float(saved[(saved.model=='ridge')&(saved.horizon==h)].base_prediction.iloc[0])
    state=ReplayState(h,len(features),0.1);origin=int(ids[0])
    state.advance(origin,[]);state.forecast(origin,features,base)
    assert set(state.pending[0])=={'origin','features','base'}
    for t in range(origin+1,origin+h):
        with pytest.raises(ValueError):state.advance(t,[(origin,float(y[0]))])
        state.advance(t,[])
    restored=ReplayState.restore(json.loads(json.dumps(state.snapshot())))
    with pytest.raises(ValueError):state.advance(origin+h,[])
    with pytest.raises(ValueError):state.advance(origin+h,[(origin,float(y[0])),(origin,float(y[0]))])
    state.advance(origin+h,[(origin,float(y[0]))]);restored.advance(origin+h,[(origin,float(y[0]))])
    assert state.snapshot()==restored.snapshot()
    assert state.updates==1 and not state.pending
    with pytest.raises(ValueError):state.advance(origin+h,[])


def test_stateful_real_replay_covers_all_pairs_and_flushes_final_queue():
    result=pd.read_csv('reports/online_learning_audit/stateful_queue_replay.csv')
    assert len(result)==120 and result.status.eq('PASS').all()
    assert result.resume_state_identical.all() and result.forecast_update_counts_match.all()
    assert (result.updates_after_timeline_flush==result.prediction_count).all()
    assert result.pending_after_flush.eq(0).all()
    for h,part in result.groupby('horizon'):
        assert (part.updates_after_timeline_flush-part.updates_at_last_forecast).eq(h).all()
