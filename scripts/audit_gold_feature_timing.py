"""Audit frozen metadata labels and feature imputation without asserting PIT."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from quant.models.gold_benchmark_data import load_benchmark
ROOT=Path('reports/models/gold/online-40/base')

def run(output):
    output.mkdir(parents=True,exist_ok=True);csv_path=output/'feature_timing_evidence.csv';json_path=output/'feature_timing_summary.json'
    if csv_path.exists() or json_path.exists():raise FileExistsError('refusing to overwrite timing evidence')
    b=load_benchmark();dataset=Path(b.contract['dataset']['path'])
    raw=pd.read_csv(dataset/'X.csv');meta=pd.read_csv(dataset/'metadata.csv');timeline=pd.read_csv(dataset/'canonical_timeline.csv')
    registry=json.loads(Path(b.contract['feature_registry']['path']).read_text())['features']
    selected=json.loads((ROOT/'selected_features.json').read_text());indices=meta.canonical_timeline_index.to_numpy(int)
    if len(raw)!=len(meta) or np.any(indices<1):raise ValueError('metadata row alignment mismatch')
    dates=timeline.observation_date.to_numpy();feature_dates=meta.feature_observation_date.to_numpy();target_dates=meta.target_end_observation_label.to_numpy()
    if not np.array_equal(feature_dates,dates[indices-1]):raise ValueError('feature date does not match one-row lag')
    if not np.array_equal(target_dates,dates[indices+1]):raise ValueError('stored h1 target date mismatch')
    columns=list(b.feature_names);missing=raw.isna().to_numpy()
    flags=meta[['missing__'+c for c in columns]].to_numpy()
    if not np.isin(flags,[0,1]).all():raise ValueError('missingness flags are not binary')
    if not np.array_equal(missing,flags.astype(bool)):raise ValueError('missingness flags disagree with X')
    full=np.ones((len(timeline),len(columns)),dtype=bool);full[indices]=missing
    training=indices<b.contract['split']['validation_start'];rows=[]
    for i,item in enumerate(registry):
        name=item['feature_id'];row={'feature_id':name,'registry_position':i,'registry_availability':item['availability'],
            'known_at_status':'SOURCE_CLOCK_UNVERIFIED','raw_total_missing':int(missing[:,i].sum()),
            'raw_training_missing':int(missing[training,i].sum())}
        for h in (1,5,20):
            ids,_,_=b.batch(h,'evaluation');window_idx=ids[:,None]-np.arange(7,-1,-1)[None,:]
            row[f'selected_h{h}']=name in selected[str(h)]['feature_ids']
            row[f'evaluation_last_row_imputed_count_h{h}']=int(full[ids,i].sum())
            row[f'evaluation_window_imputed_cells_h{h}']=int(full[window_idx,i].sum())
        rows.append(row)
    frame=pd.DataFrame(rows);frame.to_csv(csv_path,index=False,float_format='%.17g')
    timestamp_candidates=['prediction_cutoff','prediction_cutoff_utc','available_at','publication_at','source_timestamp','bar_close_time','feature_known_at']
    timestamp_columns=[name for name in timestamp_candidates if name in meta.columns]
    summary={'rows_checked':len(meta),'feature_count':len(columns),'all_feature_dates_match_prior_canonical_observation':True,
        'all_h1_target_dates_match_next_canonical_observation':True,'all_missing_flags_match_raw_feature_cells':True,
        'timing_status_counts':meta.timing_status.value_counts(dropna=False).to_dict(),
        'feature_known_at_status_counts':meta.feature_known_at_status.value_counts(dropna=False).to_dict(),
        'checked_timestamp_column_names':timestamp_candidates,'present_checked_timestamp_columns':timestamp_columns,
        'interpretation':'Row-date lag is verified, not authenticated source publication, bar close, revisions, or point-in-time availability.',
        'selected_imputation_by_horizon':{str(h):{'selected_features':int(frame[f'selected_h{h}'].sum()),
          'last_row_imputed_cells':int(frame.loc[frame[f'selected_h{h}'],f'evaluation_last_row_imputed_count_h{h}'].sum()),
          'window_imputed_cells':int(frame.loc[frame[f'selected_h{h}'],f'evaluation_window_imputed_cells_h{h}'].sum())} for h in (1,5,20)}}
    json_path.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
