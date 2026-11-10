"""Descriptive Phase 30 scale, fold, rolling, and QLIKE-component checks.

Inputs are the Gate-A-passed Phase 28.2 paired forecast CSV only. No scores are
recomputed, no labels are constructed, and no fitting or inferential tests run.
"""
from __future__ import annotations
import csv, math, statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
RUN = Path(__file__).resolve().parent
INPUT = ROOT / "reports/figures/2026-11-09_10-36-00_phase28_2_gspc_variance_execution/paired_forecasts.csv"
EPS = 1e-12
NEAR_ZERO = 1e-8
WINDOWS = (20, 60)

def quantile(xs, p):
    x = sorted(xs)
    q = (len(x)-1)*p
    lo, hi = math.floor(q), math.ceil(q)
    return x[lo] if lo == hi else x[lo] + (q-lo)*(x[hi]-x[lo])

def mean(xs): return math.fsum(xs)/len(xs) if xs else float('nan')
def median(xs): return statistics.median(xs) if xs else float('nan')
def write_csv(name, fields, rows):
    if rows:
        fields=list(dict.fromkeys([*fields,*(key for row in rows for key in row)]))
    with (RUN/name).open('w', newline='', encoding='utf-8') as f:
        w=csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        w.writeheader(); w.writerows(rows)

def load():
    with INPUT.open(newline='', encoding='utf-8') as f:
        rows=[]
        for r in csv.DictReader(f):
            for k in ('horizon','outer_fold'): r[k]=int(r[k])
            for k in ('actual_rv','ridge_forecast','ewma_forecast','ridge_qlike','ewma_qlike','delta_ridge_minus_ewma'): r[k]=float(r[k])
            r['delta_calc']=r['ridge_qlike']-r['ewma_qlike']
            rows.append(r)
    return rows

def main():
    rows=load(); byh=defaultdict(list)
    for r in rows:
        byh[r['horizon']].append(r)

    scale=[]; fold=[]; rolling=[]
    for h in (1,5,20):
        group=sorted(byh[h],key=lambda r:r['origin_date']); ys=[r['actual_rv'] for r in group]
        q99=quantile(ys,.99)
        for model, fkey in [('ridge','ridge_forecast'),('ewma','ewma_forecast')]:
            fs=[r[fkey] for r in group]; ratios=[r[fkey]/max(r['actual_rv'],EPS) for r in group]; lograt=[math.log(r[fkey]/r['actual_rv']) for r in group]; abslog=[abs(x) for x in lograt]
            scale.append({'horizon':h,'model':model,'n':len(group),'epsilon_for_ratio':EPS,'near_zero_target_threshold':NEAR_ZERO,'target_q99_threshold':format(q99,'.17g'),'actual_min':format(min(ys),'.17g'),'actual_median':format(median(ys),'.17g'),'actual_q95':format(quantile(ys,.95),'.17g'),'actual_q99':format(q99,'.17g'),'actual_max':format(max(ys),'.17g'),'forecast_min':format(min(fs),'.17g'),'forecast_median':format(median(fs),'.17g'),'forecast_q95':format(quantile(fs,.95),'.17g'),'forecast_q99':format(quantile(fs,.99),'.17g'),'forecast_max':format(max(fs),'.17g'),'forecast_actual_ratio_median':format(median(ratios),'.17g'),'forecast_actual_ratio_q05':format(quantile(ratios,.05),'.17g'),'forecast_actual_ratio_q95':format(quantile(ratios,.95),'.17g'),'log_forecast_actual_median':format(median(lograt),'.17g'),'log_forecast_actual_q05':format(quantile(lograt,.05),'.17g'),'log_forecast_actual_q95':format(quantile(lograt,.95),'.17g'),'absolute_log_forecast_actual_median':format(median(abslog),'.17g'),'absolute_log_forecast_actual_q95':format(quantile(abslog,.95),'.17g'),'mean_absolute_log_forecast_actual':format(mean(abslog),'.17g'),'over_count':sum(x>1 for x in ratios),'under_count':sum(x<1 for x in ratios),'equal_count':sum(x==1 for x in ratios),'over_fraction':format(sum(x>1 for x in ratios)/len(ratios),'.17g'),'under_fraction':format(sum(x<1 for x in ratios)/len(ratios),'.17g'),'floor_activations_below_1e_12':sum(x<EPS for x in fs),'near_zero_target_count':sum(y<=NEAR_ZERO for y in ys),'top_1pct_target_count':sum(y>=q99 for y in ys)})
        for f in (1,2,3):
            fg=[r for r in group if r['outer_fold']==f]; ds=[r['delta_calc'] for r in fg]; ab=sorted((abs(d) for d in ds),reverse=True)
            pos=math.fsum(max(d,0) for d in ds); neg=math.fsum(min(d,0) for d in ds); abs_total=math.fsum(abs(d) for d in ds)
            fold.append({'horizon':h,'outer_fold':f,'n':len(fg),'mean_delta':format(mean(ds),'.17g'),'median_delta':format(median(ds),'.17g'),'positive_count':sum(d>0 for d in ds),'zero_count':sum(d==0 for d in ds),'negative_count':sum(d<0 for d in ds),'positive_fraction':format(sum(d>0 for d in ds)/len(ds),'.17g'),'negative_fraction':format(sum(d<0 for d in ds)/len(ds),'.17g'),'positive_delta_subtotal':format(pos,'.17g'),'negative_delta_subtotal':format(neg,'.17g'),'top5_abs_share_of_abs_delta':format(math.fsum(ab[:5])/abs_total,'.17g') if abs_total else '','top10_abs_share_of_abs_delta':format(math.fsum(ab[:10])/abs_total,'.17g') if abs_total else ''})
        for window in WINDOWS:
            for end in range(window,len(group)+1):
                chunk=group[end-window:end]; ds=[r['delta_calc'] for r in chunk]
                rolling.append({'horizon':h,'window_origins':window,'window_start_origin':chunk[0]['origin_date'],'window_end_origin':chunk[-1]['origin_date'],'n':len(chunk),'mean_delta':format(mean(ds),'.17g'),'median_delta':format(median(ds),'.17g'),'positive_fraction':format(sum(d>0 for d in ds)/len(ds),'.17g')})
    scale_fields=list(scale[0].keys())
    write_csv('forecast_scale_diagnostics.csv',scale_fields,scale)
    write_csv('fold_horizon_attribution.csv',list(fold[0].keys()),fold)
    write_csv('rolling_time_diagnostics.csv',list(rolling[0].keys()),rolling)
    origin_maps={h:{r['origin_date']:r['delta_calc'] for r in byh[h]} for h in (1,5,20)}
    common=sorted(set(origin_maps[1]) & set(origin_maps[5]) & set(origin_maps[20]))
    common_rows=[{'horizon':h,'common_origin_count':len(common),'first_common_origin':common[0],'last_common_origin':common[-1],'mean_delta_on_common_origins':format(mean([origin_maps[h][d] for d in common]),'.17g'),'median_delta_on_common_origins':format(median([origin_maps[h][d] for d in common]),'.17g'),'positive_fraction_on_common_origins':format(sum(origin_maps[h][d]>0 for d in common)/len(common),'.17g'),'interpretation':'descriptive only; horizon targets/QLIKE scales differ; overlapping labels are dependent'} for h in (1,5,20)]
    write_csv('horizon_common_origin_comparison.csv',list(common_rows[0].keys()),common_rows)
    fig, axes = plt.subplots(3,1,figsize=(12,9),sharex=True)
    for ax,h in zip(axes,(1,5,20)):
        for window,color in ((20,'#2166ac'),(60,'#b2182b')):
            points=[r for r in rolling if r['horizon']==h and r['window_origins']==window]
            xs=[datetime.strptime(r['window_end_origin'],'%Y-%m-%d') for r in points]
            ys=[float(r['mean_delta']) for r in points]
            ax.plot(xs,ys,label=f'{window}-origin rolling mean',color=color,lw=1.0)
        ax.axhline(0,color='black',lw=.7,alpha=.7)
        ax.set_ylabel(f'h={h}\nmean Δ QLIKE')
        ax.grid(True,alpha=.2)
        ax.legend(loc='best',fontsize=8)
    axes[-1].set_xlabel('Window end forecast origin')
    fig.suptitle('Saved development-sample paired loss by origin\nPost-hoc description; horizons overlap and rows are dependent')
    fig.tight_layout(rect=(0,0,1,.95))
    fig.savefig(RUN/'rolling_paired_delta_means.png',dpi=160,bbox_inches='tight')
    plt.close(fig)
    print({'rows':len(rows),'scale_rows':len(scale),'fold_rows':len(fold),'rolling_rows':len(rolling)})
if __name__=='__main__': main()
