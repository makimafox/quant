import numpy as np, pandas as pd, hashlib, json, math, pathlib

source_dates = [r[1].isoformat() if hasattr(r[1], 'isoformat') else str(r[1]) for r in close_rows]
closes = np.asarray([float(r[2]) for r in close_rows], dtype=np.float64)
N = len(closes)
returns = np.full(N, np.nan, dtype=np.float64)
returns[1:] = np.log(closes[1:] / closes[:-1])
squared = returns ** 2
features = {
    'squared_return': squared.copy(),
    'realized_variance_5': pd.Series(squared).rolling(5, min_periods=5).mean().to_numpy(),
    'realized_variance_20': pd.Series(squared).rolling(20, min_periods=20).mean().to_numpy(),
    'volatility_of_variance_20': pd.Series(squared).rolling(20, min_periods=20).std(ddof=0).to_numpy(),
}
feature_ids = ['squared_return', 'realized_variance_5', 'realized_variance_20', 'volatility_of_variance_20']
X_all = np.column_stack([features[k] for k in feature_ids])
fold_contract = json.loads((base / 'fold_contract.json').read_text())
feature_matrix_sha256 = hashlib.sha256(np.asarray(X_all[20:], dtype='<f8').tobytes(order='C')).hexdigest()

def rec_range(v):
    if len(v) == 0:
        return None
    first, last = source_dates[int(v[0])+20], source_dates[int(v[-1])+20]
    return first if first == last else f'{first}..{last}'

def endpoint_range(v, h):
    return None if len(v) == 0 else f'{source_dates[int(v[0])+20+h]}..{source_dates[int(v[-1])+20+h]}'

fold_realizations, target_by_h, X_by_h, dates_by_h, endpoint_by_h = [], {}, {}, {}, {}
target_hashes, outer_oof_counts = {}, {}
for h in (1, 5, 20):
    n_h = N - 20 - h
    pos = np.arange(n_h, dtype=int)
    src = pos + 20
    y = np.asarray([np.sum(squared[t+1:t+h+1]) for t in src], dtype=np.float64)
    X = X_all[src, :]
    if not np.isfinite(X).all() or not np.isfinite(y).all() or (y < 0).any():
        raise ValueError('nonfinite common feature/target rows')
    if n_h != 2513 - 20 - h:
        raise ValueError('eligible origin count mismatch')
    target_by_h[h], X_by_h[h] = y, X
    dates_by_h[h] = [source_dates[t] for t in src]
    endpoint_by_h[h] = [source_dates[t+h] for t in src]
    digest = hashlib.sha256()
    for d, row in zip(dates_by_h[h], y):
        digest.update(d.encode() + b'\t' + float(row).hex().encode() + b'\n')
    target_hashes[str(h)] = digest.hexdigest()
    b = [int(math.floor(.50*n_h)), int(math.floor(.67*n_h)), int(math.floor(.84*n_h)), n_h]
    exp = fold_contract['outer_inner_folds'][(1, 5, 20).index(h)]
    if exp['eligible_origins'] != n_h:
        raise ValueError('frozen eligible origin mismatch')
    hfold, oof = [], []
    for j in range(3):
        start, end = b[j], b[j+1]
        train = np.arange(0, start-h, dtype=int)
        purge = np.arange(start-h, start, dtype=int)
        val = np.arange(start, end, dtype=int)
        if len(purge) != h or len(val) < 100 or set(train) & set(val):
            raise ValueError('outer fold size/disjointness failure')
        if max((int(i)+20+h for i in train), default=-1) >= min((int(i)+20+1 for i in val), default=10**9):
            raise ValueError('outer label interval overlap')
        e = exp['outer_folds'][j]
        actual = {
            'train_origins': len(train), 'validation_origins': len(val),
            'train_date_range': rec_range(train), 'purge_date_range': rec_range(purge),
            'validation_dates': rec_range(val), 'validation_target_endpoint_dates': endpoint_range(val, h),
        }
        for k, v in actual.items():
            if e.get(k) != v:
                raise ValueError(f'outer h={h} fold={j+1} {k} mismatch: {v} != {e.get(k)}')
        M = start-h
        c1, c2 = int(math.floor(.60*M)), int(math.floor(.80*M))
        inner_list = []
        for q, (lo, hi) in enumerate(((c1, c2), (c2, M)), 1):
            it = np.arange(0, lo-h, dtype=int)
            ip = np.arange(lo-h, lo, dtype=int)
            iv = np.arange(lo, hi, dtype=int)
            if len(iv) < 100 or not set(it).issubset(set(train)) or not set(iv).issubset(set(train)):
                raise ValueError('inner fold size/containment failure')
            if max((int(i)+20+h for i in it), default=-1) >= min((int(i)+20+1 for i in iv), default=10**9):
                raise ValueError('inner label interval overlap')
            ie = e['inner_folds'][q-1]
            iactual = {
                'train_origins': len(it), 'purge_origins': len(ip), 'validation_origins': len(iv),
                'train_date_range': rec_range(it), 'purge_date_range': rec_range(ip),
                'validation_date_range': rec_range(iv), 'validation_target_endpoint_dates': endpoint_range(iv, h),
            }
            for k, v in iactual.items():
                if ie.get(k) != v:
                    raise ValueError(f'inner h={h} outer={j+1} inner={q} {k} mismatch: {v} != {ie.get(k)}')
            inner_list.append(iactual)
        hfold.append({'fold': j+1, **actual,
                      'purge_origins': len(purge),
                      'label_interval_rule': f'closed [origin+1, origin+{h}] native rows',
                      'max_train_target_end_before_first_validation_target': True,
                      'inner_folds': inner_list})
        oof.extend(val.tolist())
    outer_oof_counts[str(h)] = len(oof)
    fold_realizations.append({
        'horizon': h, 'eligible_origins': n_h, 'feature_missingness_common_rows': 0,
        'target_missingness_eligible_rows': 0, 'nonfinite_rows_dropped': 0,
        'warmup_rows_dropped': 20, 'unmatured_tail_rows_excluded': h,
        'outer_oof_origins': len(oof), 'outer_folds': hfold,
    })

run_dir = pathlib.Path('reports/figures/2026-11-09_10-36-00_phase28_2_gspc_variance_execution')
sv = json.loads((run_dir/'source_verification.json').read_text())
ce = {
    'gate_status': 'GATE_C_PENDING_INDEPENDENT_REVIEW',
    'gate_b_source_sha256': hashlib.sha256((run_dir/'source_verification.json').read_bytes()).hexdigest(),
    'protocol_sha256': protocol['protocol_sha256'], 'source_sha256': sv['ordered_close_sha256'],
    'row_count': N, 'feature_ids': feature_ids,
    'feature_definitions': {
        'squared_return': 'r[t]^2',
        'realized_variance_5': 'mean(r[i]^2,i=t-4..t)',
        'realized_variance_20': 'mean(r[i]^2,i=t-19..t)',
        'volatility_of_variance_20': 'population_std(r[i]^2,i=t-19..t), ddof=0',
    },
    'target_formula': 'sum(r[t+j]^2,j=1..h), h=1,5,20', 'warmup_native_returns': 20,
    'first_complete_origin': source_dates[20], 'feature_values_last_origin': source_dates[-1],
    'feature_checksum_method': 'SHA-256 row-major little-endian float64 matrix for source rows 20..N-1, ordered by frozen feature IDs; raw closes not serialized',
    'feature_matrix_sha256': feature_matrix_sha256, 'target_checksums_by_horizon': target_hashes,
    'horizon_oof_origin_counts': outer_oof_counts, 'folds': fold_realizations,
    'raw_market_rows_persisted': False, 'row_level_targets_or_predictions_persisted': False,
    'target_construction_after_gate_b_pass': True, 'model_fits': 0, 'qlike_computations': 0,
}
(run_dir/'dataset_fold_audit.json').write_text(json.dumps(ce, indent=2, sort_keys=True)+'\n')
print(json.dumps({k:v for k,v in ce.items() if k != 'folds'}, indent=2, sort_keys=True))
print('FOLD_COUNTS', json.dumps([{'h':f['horizon'],'eligible':f['eligible_origins'],'outer':[x['validation_origins'] for x in f['outer_folds']],'oof':f['outer_oof_origins']} for f in fold_realizations]))
