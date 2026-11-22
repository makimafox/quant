"""Document label populations omitted by the saved evaluation-only replay."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from quant.models.gold_benchmark_data import load_benchmark

def run(output):
    output.mkdir(parents=True,exist_ok=True);path=output/'online_boundary_scope.json'
    if path.exists():raise FileExistsError(f'refusing to overwrite {path}')
    b=load_benchmark();records={}
    for h in (1,5,20):
        train_ids,_,_=b.batch(h,'train');valid_ids,_,_=b.batch(h,'validation');ids,_,_=b.batch(h,'evaluation')
        first,last=int(ids[0]),int(ids[-1]);last_timeline=len(b.dates)-1
        mature_valid=valid_ids[valid_ids+h<=first]
        consumed=ids[ids+h<=last];pending=ids[ids+h>last]
        if not np.all(pending+h<=last_timeline):raise ValueError('evaluation target not present on canonical timeline')
        records[str(h)]={'first_evaluation_origin':first,'last_evaluation_origin':last,
            'training_window_count':len(train_ids),'validation_window_count':len(valid_ids),
            'validation_labels_mature_by_first_evaluation_origin':len(mature_valid),
            'validation_first_origin':int(valid_ids[0]),'validation_last_origin':int(valid_ids[-1]),
            'validation_base_forecasts_supplied_to_residual_learner':0,
            'evaluation_forecast_count':len(ids),'evaluation_labels_consumed_by_last_forecast':len(consumed),
            'evaluation_labels_pending_after_last_forecast':len(pending),
            'pending_origin_indices':pending.astype(int).tolist(),'pending_label_indices':(pending+h).astype(int).tolist(),
            'all_pending_labels_mature_by_end_of_stored_timeline':bool(np.all(pending+h<=last_timeline)),
            'canonical_timeline_last_index':last_timeline,
            'policy':'reinitialize at evaluation start; online residual and online base updates only consume earlier evaluation-forecast labels; no post-evaluation queue flush or state checkpoint',
            'interpretation':'validation labels are mature but not supplied; they are not missing from the evaluation-only queue. Pending last forecasts cannot influence reported forecasts and are not consumed after the final prediction.'}
    path.write_text(json.dumps(records,indent=2)+'\n');print(json.dumps(records,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
