"""Audit-only resumable residual replay; does not change or tune the benchmark."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from quant.models.gold_benchmark_data import load_benchmark
from quant.models.gold_permutation_feature_run import ALL_MODELS
ROOT=Path('reports/models/gold/online-40')


class ReplayState:
    """Sequential queue for replaying the fixed historical residual rule.

    Pending records contain origin features and the immutable base forecast,
    never unrealized targets. This audit helper is not a production feed or
    an authenticated point-in-time data source.
    """
    def __init__(self,horizon,width,rate):
        if horizon<1 or width<1 or not 0<rate<=1:raise ValueError('invalid replay settings')
        self.horizon=int(horizon);self.width=int(width);self.rate=float(rate)
        self.weights=np.zeros(width+1);self.pending=[];self.last_time=None;self.last_forecast=None;self.updates=0

    def due(self,t):
        return [r['origin'] for r in self.pending if r['origin']+self.horizon<=t]

    def advance(self,t,labels):
        t=int(t)
        if self.last_time is not None and t<=self.last_time:raise ValueError('events must be strictly chronological')
        due=self.due(t); label_items=list(labels)
        if [int(origin) for origin,_ in label_items]!=due:raise ValueError('matured labels must match queue in order')
        if not all(np.isfinite(float(target)) for _,target in label_items):raise ValueError('non-finite target')
        for record,(_,target) in zip(self.pending[:len(due)],label_items):
            vector=np.r_[1.,np.asarray(record['features'],dtype=float)]
            error=float(target)-record['base']-self.weights@vector
            self.weights+=self.rate*error*vector/(1.+vector@vector);self.updates+=1
        self.pending=self.pending[len(due):];self.last_time=t
        if not np.isfinite(self.weights).all():raise ValueError('non-finite replay state')

    def forecast(self,t,features,base):
        t=int(t);features=np.asarray(features,dtype=float);base=float(base)
        if t!=self.last_time or self.last_forecast==t:raise ValueError('advance exactly once before each forecast')
        if features.shape!=(self.width,) or not np.isfinite(features).all() or not np.isfinite(base):raise ValueError('invalid forecast data')
        correction=float(self.weights@np.r_[1.,features])
        self.pending.append({'origin':t,'features':features.tolist(),'base':base})
        self.last_forecast=t
        return base+correction,correction

    def snapshot(self):
        return {'horizon':self.horizon,'width':self.width,'rate':self.rate,'weights':self.weights.tolist(),
                'pending':self.pending,'last_time':self.last_time,'last_forecast':self.last_forecast,'updates':self.updates}

    @classmethod
    def restore(cls,snapshot):
        obj=cls(snapshot['horizon'],snapshot['width'],snapshot['rate'])
        obj.weights=np.asarray(snapshot['weights'],dtype=float);obj.pending=snapshot['pending']
        obj.last_time=snapshot['last_time'];obj.last_forecast=snapshot['last_forecast'];obj.updates=snapshot['updates']
        if obj.weights.shape!=(obj.width+1,) or not np.isfinite(obj.weights).all():raise ValueError('invalid checkpoint')
        return obj


def run(output):
    output.mkdir(parents=True,exist_ok=True);path=output/'stateful_queue_replay.csv'
    if path.exists():raise FileExistsError(f'refusing to overwrite {path}')
    b=load_benchmark();sel=json.loads((ROOT/'base/selected_features.json').read_text())
    rate=json.loads((ROOT/'manifest.json').read_text())['learning_rate']
    saved=pd.read_csv(ROOT/'predictions.csv',float_precision='round_trip');rows=[]
    for h in (1,5,20):
        ids,windows,targets=b.batch(h,'evaluation');mask=np.isin(b.feature_names,sel[str(h)]['feature_ids'])
        xs=windows[:,-1,mask];target_map=dict(zip(ids.tolist(),targets.tolist()));index_map={int(t):i for i,t in enumerate(ids)}
        for name in ALL_MODELS:
            data=saved[(saved.model==name)&(saved.horizon==h)]
            if not np.array_equal(data.sample_id,ids):raise ValueError('sample IDs differ')
            base=data.base_prediction.to_numpy();expected=data.prediction.to_numpy();expected_c=data.online_correction.to_numpy()
            expected_counts=data.matured_update_count.to_numpy();state=ReplayState(h,xs.shape[1],rate);resumed=None
            forecasts=[];corrections=[];counts=[];last_count=None
            for t in range(int(ids[0]),len(b.dates)):
                state.advance(t,[(o,target_map[o]) for o in state.due(t)])
                if resumed is not None:resumed.advance(t,[(o,target_map[o]) for o in resumed.due(t)])
                if t in index_map:
                    i=index_map[t];prediction,correction=state.forecast(t,xs[i],base[i])
                    forecasts.append(prediction);corrections.append(correction);counts.append(state.updates)
                    if resumed is not None:
                        p2,c2=resumed.forecast(t,xs[i],base[i])
                        if p2!=prediction or c2!=correction:raise ValueError('resume forecast diverged')
                    if i==len(ids)//2:
                        # JSON serialization is the checkpoint boundary; no future target is stored.
                        resumed=ReplayState.restore(json.loads(json.dumps(state.snapshot(),allow_nan=False)))
                    if i==len(ids)-1:last_count=state.updates
            pred_diff=float(np.max(np.abs(np.asarray(forecasts)-expected)))
            corr_diff=float(np.max(np.abs(np.asarray(corrections)-expected_c)))
            same_state=(resumed is not None and resumed.snapshot()==state.snapshot())
            counts_ok=np.array_equal(counts,expected_counts)
            pass_=(pred_diff<1e-14 and corr_diff<1e-14 and counts_ok and same_state and
                   not state.pending and state.updates==len(ids))
            rows.append({'model':name,'horizon':h,'prediction_count':len(ids),'max_forecast_difference':pred_diff,
                         'max_correction_difference':corr_diff,'forecast_update_counts_match':counts_ok,
                         'updates_at_last_forecast':last_count,'updates_after_timeline_flush':state.updates,
                         'pending_after_flush':len(state.pending),'resume_state_identical':same_state,
                         'status':'PASS' if pass_ else 'FAIL'})
    frame=pd.DataFrame(rows);frame.to_csv(path,index=False,float_format='%.17g')
    print(frame.status.value_counts().to_dict(),'pairs',len(frame),'max_prediction_difference',frame.max_forecast_difference.max())
    if len(frame)!=120 or not frame.status.eq('PASS').all():raise SystemExit(1)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
