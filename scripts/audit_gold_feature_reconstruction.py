"""Independently reconstruct frozen preprocessing, windows, and panel contracts."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from quant.models.gold_benchmark_data import load_benchmark

ROOT=Path('reports/models/gold/online-40/base')

def run(output):
    output.mkdir(parents=True,exist_ok=True);path=output/'feature_reconstruction.json'
    if path.exists():raise FileExistsError(f'refusing to overwrite {path}')
    b=load_benchmark(); dataset=Path(b.contract['dataset']['path'])
    raw=pd.read_csv(dataset/'X.csv');meta=pd.read_csv(dataset/'metadata.csv')
    timeline=pd.read_csv(dataset/'canonical_timeline.csv')
    feature_ids=np.asarray(meta.canonical_timeline_index,dtype=int)
    dates=pd.to_datetime(timeline.observation_date,errors='raise')
    if len(raw)!=len(meta) or list(raw.columns)!=list(b.feature_names):raise ValueError('raw alignment mismatch')
    if not np.array_equal(np.asarray(timeline.canonical_timeline_index),np.arange(len(timeline))):raise ValueError('timeline IDs mismatch')
    if len(np.unique(feature_ids))!=len(feature_ids) or np.any(np.diff(feature_ids)<=0):raise ValueError('feature IDs duplicate or unordered')
    if dates.duplicated().any() or not dates.is_monotonic_increasing:raise ValueError('timeline dates duplicate or unordered')
    if not np.array_equal(pd.to_datetime(meta.observation_date).to_numpy(),dates.iloc[feature_ids].to_numpy()):raise ValueError('metadata dates mismatch')
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in raw.dtypes):raise ValueError('raw non-numeric feature')
    raw_array=raw.to_numpy(float); train_end=b.contract['split']['validation_start']
    train_idx=feature_ids < train_end;train=raw_array[train_idx]
    if np.isinf(raw_array).any() or np.any(np.isfinite(train).sum(axis=0)==0):raise ValueError('invalid raw features')
    median=np.nanmedian(train,axis=0);filled_train=np.where(np.isfinite(train),train,median)
    mean=filled_train.mean(axis=0);scale=filled_train.std(axis=0);scale[scale==0]=1
    assert np.allclose(median,b.medians,rtol=1e-14,atol=1e-14)
    assert np.allclose(mean,b.means,rtol=1e-14,atol=1e-14)
    assert np.allclose(scale,b.scales,rtol=1e-14,atol=1e-14)
    full=np.full((len(timeline),len(b.feature_names)),np.nan);full[feature_ids]=raw_array
    normalized=(np.where(np.isfinite(full),full,median)-mean)/scale
    selection=json.loads((ROOT/'selected_features.json').read_text())
    result=pd.read_csv(ROOT/'results.csv');parts={}
    for h in (1,5,20):
        names=selection[str(h)]['feature_ids']; expected=set(names)
        if len(names)!=30 or len(expected)!=30 or not expected.issubset(b.feature_names):raise ValueError('invalid selected features')
        per_horizon=result[result.horizon==h]
        if len(per_horizon)!=40 or not all(json.loads(v)==names for v in per_horizon.selected_feature_ids):raise ValueError('model-specific panel changed')
        for partition in ('train','validation','evaluation'):
            ids,windows,targets=b.batch(h,partition)
            reconstructed=normalized[ids[:,None]-np.arange(7,-1,-1)[None,:]]
            diff=float(np.max(np.abs(windows-reconstructed)))
            if not np.allclose(windows,reconstructed,rtol=1e-13,atol=1e-13):raise ValueError('window reconstruction mismatch')
            if not np.isfinite(windows).all() or not np.isfinite(targets).all():raise ValueError('nonfinite model input')
            boundary= b.contract['split']['validation_start'] if partition=='train' else b.contract['split']['evaluation_start'] if partition=='validation' else None
            if boundary is not None and not np.all(ids+h<boundary):raise ValueError('purge boundary failure')
            parts[f'{h}_{partition}']={'n':len(ids),'min_origin':int(ids.min()),'max_origin':int(ids.max()),'max_target_index':int((ids+h).max()),'window_shape':list(windows.shape),'max_abs_window_difference':diff}
    result={'dataset':str(dataset),'feature_rows':len(raw),'timeline_rows':len(timeline),
            'unique_feature_indices':True,'unique_chronological_timeline_dates':True,
            'raw_null_cells':int(np.isnan(raw_array).sum()),'raw_infinite_cells':int(np.isinf(raw_array).sum()),
            'all_raw_columns_numeric':True,'training_fit_rows':int(train_idx.sum()),
            'max_median_difference':float(np.max(np.abs(median-b.medians))),
            'max_mean_difference':float(np.max(np.abs(mean-b.means))),
            'max_scale_difference':float(np.max(np.abs(scale-b.scales))),
            'same_selected_feature_ids_for_all_models_within_horizon':True,
            'selection_by_horizon':{str(h):selection[str(h)]['feature_ids'] for h in (1,5,20)},
            'all_training_and_validation_targets_end_before_next_partition':True,'partitions':parts}
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('verified',len(parts),'partitions and 120 model feature selections; raw-null cells',result['raw_null_cells'])

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);run(parser.parse_args().output)
