"""Audit the timing of scaling relative to the internal feature-ranking split."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from quant.models.gold_benchmark_data import load_benchmark

def run(output):
    output.mkdir(parents=True,exist_ok=True);path=output/'selector_preprocessing_scope.json'
    if path.exists():raise FileExistsError(f'refusing to overwrite {path}')
    b=load_benchmark(); result={}
    for h in (1,5,20):
        ids,_,_=b.batch(h,'train'); split=max(2,min(len(ids)-2,int(len(ids)*.8)));fit_end=max(2,split-h)
        rank=ids[split:]; fit=ids[:fit_end]; pre=b.preprocessing_fit_rows
        overlap=pre[(pre>=rank[0]) & (pre<=rank[-1])]
        result[str(h)]={'selector_fit_window_count':len(fit),'selector_ranking_window_count':len(rank),
            'selector_fit_last_origin':int(fit[-1]),'selector_fit_latest_target':int((fit+h).max()),
            'selector_ranking_first_origin':int(rank[0]),'selector_ranking_last_origin':int(rank[-1]),
            'preprocessing_fit_max_timeline_index':int(pre.max()),
            'preprocessing_fit_rows_within_ranking_origin_interval':len(overlap),
            'fit_target_precedes_ranking_origins':bool((fit+h).max()<rank[0]),
            'preprocessing_uses_ranking_period_features':bool(len(overlap)),
            'preprocessing_uses_validation_or_evaluation_partition':bool(pre.max()>=b.contract['split']['validation_start'])}
        if not result[str(h)]['fit_target_precedes_ranking_origins']:raise ValueError('selector target overlap')
        if result[str(h)]['preprocessing_uses_validation_or_evaluation_partition']:raise ValueError('preprocessing boundary violated')
    path.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
