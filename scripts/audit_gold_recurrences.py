"""Independently replay local classical delta equations on real benchmark data."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from quant.models.gold_benchmark_data import load_benchmark
from quant.models.gold_permutation_feature_run import apply_mask, selected_hmm

ROOT = Path('reports/models/gold/online-40/base')


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'classical_recurrence_validation.csv'
    if path.exists():
        raise FileExistsError(f'refusing to overwrite {path}')
    benchmark = load_benchmark()
    selection = json.loads((ROOT / 'selected_features.json').read_text())
    predictions = pd.read_csv(ROOT / 'predictions.csv', float_precision='round_trip')
    results = pd.read_csv(ROOT / 'results.csv')
    cache = {'feature_names': benchmark.feature_names}
    records = []
    with threadpool_limits(limits=1):
        for h in (1, 5, 20):
            mask = np.isin(benchmark.feature_names, selection[str(h)]['feature_ids'])
            train = apply_mask(benchmark.batch(h, 'train'), mask)
            evaluation = apply_mask(benchmark.batch(h, 'evaluation'), mask)
            ids, ex, ey = evaluation
            for name in ('linear_delta', 'kernel_delta', 'hmm_delta'):
                params = json.loads(results[(results.model == name) & (results.horizon == h)].configuration_reused.iloc[0])
                rate, l2 = params['learning_rate'], params['l2']
                if name == 'hmm_delta':
                    hmm = selected_hmm(h, params.get('states', 2), train, mask, cache)
                    tx = train[1][:, :, mask].reshape(len(train[1]), -1)
                    xx = ex[:, :, mask].reshape(len(ex), -1)
                    tp = hmm.state_probabilities(train[1][:, :, mask])
                    ep = hmm.state_probabilities(ex[:, :, mask])
                    tx = np.column_stack((np.ones(len(tx)), tx))
                    xx = np.column_stack((np.ones(len(xx)), xx))
                    w = np.zeros((tp.shape[1], tx.shape[1]))
                    def update(v, target, probability):
                        nonlocal w
                        error = target - probability @ (w @ v)
                        w[:, 1:] = w[:, 1:] * (1.0-rate*l2)
                        w += rate*error*probability[:, None]*v[None, :]/(1.0+np.dot(v,v))
                    for v, y, probability in zip(tx, train[2], tp):
                        update(v, y, probability)
                    def score(i): return ep[i] @ (w @ xx[i])
                    def consume(i): update(xx[i], ey[i], ep[i])
                else:
                    tx = train[1].reshape(len(train[1]), -1)
                    xx = ex.reshape(len(ex), -1)
                    if name == 'kernel_delta':
                        rng = np.random.default_rng(1729)
                        projection = rng.normal(0, 1/(np.sqrt(tx.shape[1])*params['bandwidth']),
                                                size=(tx.shape[1], params['features']))
                        phase = rng.uniform(0, 2*np.pi, params['features'])
                        tx = np.sqrt(2/params['features'])*np.cos(tx@projection+phase)
                        xx = np.sqrt(2/params['features'])*np.cos(xx@projection+phase)
                    tx = np.column_stack((np.ones(len(tx)), tx))
                    xx = np.column_stack((np.ones(len(xx)), xx))
                    w = np.zeros(tx.shape[1])
                    def update(v, target):
                        nonlocal w
                        w[1:] = w[1:]*(1.0-rate*l2)
                        norm = 1.0+np.dot(v,v) if name == 'linear_delta' else 1.0
                        w += rate*(target-np.dot(v,w))*v/norm
                    for v, y in zip(tx, train[2]):
                        update(v, y)
                    def score(i): return xx[i] @ w
                    def consume(i): update(xx[i], ey[i])
                replay = np.empty(len(ids)); cursor = 0
                for i, t in enumerate(ids):
                    while cursor < i and ids[cursor]+h <= t:
                        consume(cursor); cursor += 1
                    replay[i] = score(i)
                expected = predictions[(predictions.model==name)&(predictions.horizon==h)].prediction.to_numpy()
                diff = float(np.max(np.abs(replay-expected)))
                passed = np.allclose(replay, expected, rtol=1e-10, atol=1e-12)
                records.append({'model':name,'horizon':h,'count':len(ids),'matured_updates':cursor,
                                'max_abs_prediction_difference':diff,'final_parameter_norm':float(np.linalg.norm(w)),
                                'parameters_finite':bool(np.isfinite(w).all()),'status':'PASS' if passed else 'FAIL'})
    frame = pd.DataFrame(records)
    frame.to_csv(path,index=False,float_format='%.17g')
    print(frame.to_string(index=False))
    if not frame.status.eq('PASS').all() or not frame.parameters_finite.all():
        raise SystemExit(1)

if __name__ == '__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args().output)
