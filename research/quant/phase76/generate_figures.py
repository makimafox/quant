"""Generate Phase 76 scientific exports from verified Phase 75 matrices/results."""
from __future__ import annotations
import csv, hashlib, json, os
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from quant.eda.features.temporal_diagnostics import next_export_basename, sha256_file

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'reports/figures/phase76'; OUT.mkdir(parents=True,exist_ok=True)
DATA=ROOT/'research/features/matrices/2026-11-13_snapshot_783'
M=json.load(open(ROOT/'research/quant/phase75/reproducibility_manifest.json'))
OVER=json.load(open(ROOT/'research/quant/phase76/overlap_analysis.json'))
INNOV=json.load(open(ROOT/'research/quant/phase76/feature_innovation.json'))
DEP=json.load(open(ROOT/'research/quant/phase76/dependence_validation.json'))

def sha(p): return sha256_file(p)
def verify_sources():
    for p,h in M['inputs_sha256'].items():
        q=ROOT/p
        if not q.exists() or sha(q)!=h: raise RuntimeError(f'Phase75 source mismatch: {p}')
def read_csv(name):
    with open(DATA/f'{name}.csv',newline='') as f:return list(csv.DictReader(f))
def save(fig, stem, figure_id, typ, sources, scope, n, config, interpretation, limitations):
    # Preserve previous exports by incrementing version if any format exists.
    base=f'2026-11-13_phase76_{stem}'
    name=next_export_basename(OUT,base)
    files=[]
    fig.savefig(OUT/f'{name}.png',dpi=300,bbox_inches='tight')
    fig.savefig(OUT/f'{name}.svg',bbox_inches='tight')
    fig.savefig(OUT/f'{name}.pdf',bbox_inches='tight')
    plt.close(fig)
    for ext in ('png','svg','pdf'):
        p=OUT/f'{name}.{ext}'; files.append({'path':str(p.relative_to(ROOT)),'sha256':sha(p)})
    return {'figure_id':figure_id,'phase':76,'generated_at_utc':datetime.now(timezone.utc).isoformat(),
      'source_paths':sources,'source_sha256':{p:sha(ROOT/p) for p in sources},'output_files':files,
      'dataset_instrument_scope':scope,'configuration':config,'figure_type':typ,'sample_size':n,
      'code_revision':{'path':'research/quant/phase76/generate_figures.py','sha256':sha(__file__)},
      'interpretation':interpretation,'limitations':limitations,'superseded_by':None}
verify_sources()
plt.rcParams.update({'font.size':9,'axes.titlesize':12,'axes.labelsize':10,'figure.facecolor':'white','axes.facecolor':'white'})
manifest=[]
sources=['research/features/matrices/2026-11-13_snapshot_783/market_prices.csv','research/features/matrices/2026-11-13_snapshot_783/macro_indicators.csv','research/features/matrices/2026-11-13_snapshot_783/cot_positioning.csv','research/features/matrices/2026-11-13_snapshot_783/feature_registry.json']
# 1 conceptual overlap protocol diagram: return inputs overlap 19/20, their close-level span 20/21.
fig,ax=plt.subplots(figsize=(9,3.7)); ax.set_xlim(-.5,21); ax.set_ylim(-.85,3.5); ax.axis('off')
for row,(label,start,color) in enumerate([('Returns ending t−1',0,'#2878B5'),('Returns ending t',1,'#E07A32')]):
    y=2.5-row*1.35
    ax.text(-.5,y,label,ha='right',va='center',weight='bold')
    for j in range(20):
        shared=(row==0 and j<19) or (row==1 and j>0)
        fc='#B9D5E8' if shared and row==0 else '#F4CCAD' if shared else '#2878B5' if row==0 else '#E07A32'
        ax.add_patch(plt.Rectangle((start+j,y-.24),.82,.48,facecolor=fc,edgecolor='white'))
        ax.text(start+j+.41,y,str(j+start-19),ha='center',va='center',fontsize=6)
ax.text(10.25,.2,'19 of 20 return inputs are shared between adjacent outputs',ha='center',weight='bold')
ax.text(10.25,-.12,'Each 20-return window spans 21 close rows; adjacent windows share 20 of 21 closes.',ha='center',fontsize=8)
ax.text(10.25,-.55,'Conceptual only. Strictly disjoint close-row windows require endpoint spacing 21.',ha='center',fontsize=8)
ax.set_title('A rolling return window overlaps in returns and source close rows')
manifest.append(save(fig,'rolling_window_overlap','phase76_rolling_window_overlap','PROTOCOL',[], 'Conceptual 20-return window geometry',None,{'return_window_length':20,'shared_return_inputs':19,'raw_close_rows_required':21,'shared_close_rows_adjacent':20},'A 20-return feature requires 21 close observations; consecutive outputs share 19 returns and 20 close levels.','Protocol diagram only; does not represent empirical observations or imply a volatility ACF benchmark.'))
# 2 overlapping and offset-sampled ACF comparisons with matched source-span lag and uncertainty.
features=[x for x in OVER['feature_results'] if x['feature'].startswith('realized_volatility')]
inst=list(dict.fromkeys(x['instrument'] for x in features)); lags=[1,5,20,21,40,42]
fig,ax=plt.subplots(figsize=(10,5.8)); xloc=np.arange(len(lags))
for r in features:
    ax.plot(xloc,[r['acf_overlapping'][str(k)]['r'] for k in lags],marker='o',alpha=.7,label=r['instrument'])
non=[np.median([x['acf_adjacent_disjoint_windows']['r'] for x in r['nonoverlap_by_offset'] if x['acf_adjacent_disjoint_windows']['r'] is not None]) for r in features]
ax.scatter([lags.index(21)]*len(non),non,marker='D',s=35,color='black',label='Disjoint raw-close windows (21-row stride; 21 offsets)')
# The whisker spans the 95% block-bootstrap intervals across block sizes 20, 40, and 80.
for r in features:
    item=next((z for z in DEP['block_bootstrap_selected'] if z['instrument_id']==r['instrument'] and z['feature']=='realized_volatility_20@1.0.0'),None)
    if item:
        intervals=item['block_bootstrap_lag1_acf']; low=min(v['lower_2_5'] for v in intervals); high=max(v['upper_97_5'] for v in intervals); center=float(np.median([v['median'] for v in intervals]))
        ax.errorbar([lags.index(1)],[center],yerr=[[center-low],[high-center]],fmt='none',ecolor='black',capsize=3,lw=1.2)
ax.axhline(.95,color='gray',ls=':',label='0.95 conceptual MA(20) IID reference only')
ax.set(xticks=xloc,xticklabels=[str(k) for k in lags],xlabel='Lag in stored source rows (categorical spacing; disjoint stride = 21 rows)',ylabel='Pearson autocorrelation',title='Realized volatility: overlap and disjoint raw-close windows',ylim=(-.05,1.05))
ax.tick_params(axis='x',labelrotation=0); ax.grid(alpha=.2)
pair1=[r['acf_overlapping']['1']['n_pairs'] for r in features];pair21=[r['acf_overlapping']['21']['n_pairs'] for r in features];npairs=[z['acf_adjacent_disjoint_windows']['n_pairs'] for r in features for z in r['nonoverlap_by_offset']]
fig.text(.5,.96,f'Pair counts: lag 1 {min(pair1)}–{max(pair1)}; lag 21 {min(pair21)}–{max(pair21)}; each offset ACF {min(npairs)}–{max(npairs)} pairs. Black whiskers: envelope across block lengths 20/40/80.',ha='center',fontsize=8)
fig.subplots_adjust(top=.84,bottom=.32); handles,legend_labels=ax.get_legend_handles_labels(); fig.legend(handles,legend_labels,fontsize=7,ncol=3,loc='lower center',bbox_to_anchor=(.5,.01))
manifest.append(save(fig,'overlap_vs_nonoverlap_acf','phase76_overlap_vs_nonoverlap_acf','EMPIRICAL',sources[:2]+['research/quant/phase76/overlap_analysis.json','research/quant/phase76/dependence_validation.json'],f'Market realized_volatility_20 within {len(inst)} instruments',{'instrument_results':len(features),'offsets_per_instrument':21,'overlap_pair_count_lag1':[min(pair1),max(pair1)],'overlap_pair_count_lag21':[min(pair21),max(pair21)],'disjoint_offset_pair_count_range':[min(npairs),max(npairs)]},{'overlap_lags_source_rows':lags,'nonoverlap_offsets':21,'nonoverlap_spacing_source_rows':21,'lag1_uncertainty':'Envelope across 95% block-bootstrap intervals at block sizes 20,40,80'},'Lag-1 persistence is very high; offset-selected windows with no shared close rows retain association. The lag-21 full-sequence estimate is shown at the matching elapsed source-row distance.','Offset samples have about 21 times lower coverage and differing alignment; disjoint source windows are not asserted independent. The whisker is a block-length envelope, not one fixed interval. The MA(20) reference applies only to the IID equal-weight rolling-mean case.'))
# 3 instrument comparison
fig,ax=plt.subplots(figsize=(9,4.5)); x=np.arange(len(features)); a=[r['acf_overlapping']['1']['r'] for r in features]; b=[r['acf_overlapping']['21']['r'] for r in features]
ax.bar(x-.18,a,.36,label='Lag 1 source row'); ax.bar(x+.18,b,.36,label='Lag 21 source rows (raw window span)'); ax.set_xticks(x,[r['instrument'] for r in features],rotation=25,ha='right'); ax.set_ylim(-.25,1.05); ax.set_ylabel('Pearson ACF'); ax.set_title('Realized volatility persistence varies by instrument'); ax.legend(); ax.grid(axis='y',alpha=.2)
manifest.append(save(fig,'volatility_persistence_comparison','phase76_volatility_persistence_comparison','EMPIRICAL',sources[:2]+['research/quant/phase76/overlap_analysis.json'],'Market realized_volatility_20, instrument-level',{'instrument_results':len(features)},{'lags_source_rows':[1,21]},'Stored-row persistence is high at lag one, with material heterogeneity at lag 21.','Five instruments in this snapshot; row lag is trading-row spacing, not calendar time. No universal market inference.'))
# 4 series level and difference, choose highest completeness realized vol by rows
rows=read_csv('market_prices'); by={}
for r in rows:by.setdefault(r['instrument_id'],[]).append(r)
inst=max(by,key=lambda k:sum(bool(r['realized_volatility_20@1.0.0']) for r in by[k])); seq=by[inst]; vals=np.array([float(r['realized_volatility_20@1.0.0']) if r['realized_volatility_20@1.0.0'] else np.nan for r in seq]); dates=[r['observation_timestamp'] for r in seq]; d=np.full(len(vals),np.nan); m=np.isfinite(vals[1:])&np.isfinite(vals[:-1]); d[1:][m]=np.diff(vals)[m]
fig,(ax1,ax2)=plt.subplots(2,1,figsize=(10,5.7),sharex=True); ax1.plot(dates,vals,lw=.8); ax1.set_ylabel('Realized volatility (20 rows)'); ax1.set_title(f'{inst}: feature level and adjacent-row change'); ax2.plot(dates,d,lw=.65,color='#C45A36'); ax2.axhline(0,color='gray',lw=.6); ax2.set_ylabel('First difference'); ax2.set_xlabel('Stored observation timestamp'); ax1.grid(alpha=.2);ax2.grid(alpha=.2);fig.autofmt_xdate()
manifest.append(save(fig,'feature_level_vs_change','phase76_feature_level_vs_change','EMPIRICAL',sources[:1],f'Market instrument {inst}',{'source_rows':len(vals),'finite_levels':int(np.isfinite(vals).sum()),'finite_changes':int(np.isfinite(d).sum())},{'feature':'realized_volatility_20@1.0.0','difference':'f[t]-f[t-1] on adjacent finite source rows'},'First differences emphasize changing feature values while retaining original timestamp alignment.','Descriptive transformation only; no predictive interpretation. Missing values and adjacent gaps remain unbridged.'))
# 5 uncertainty plot from bootstrap report
boot=DEP['block_bootstrap_selected']; fig,ax=plt.subplots(figsize=(10,5)); labels=[]; ypos=[]; centers=[]; lo=[]; hi=[]; y=0
for item in boot:
 for res in item.get('block_bootstrap_lag1_acf',[]):
  est=item['raw_lag1_acf']; labels.append(f"{item['instrument_id']} · {item['feature'].split('@')[0]} · block {res['block_length_rows']}"); ypos.append(y); centers.append(res['median']); lo.append(res['median']-res['lower_2_5']);hi.append(res['upper_97_5']-res['median']);y+=1
if labels:
 ax.errorbar(centers,ypos,xerr=[lo,hi],fmt='o',ms=3,capsize=2);ax.set_yticks(ypos,labels,fontsize=7);ax.invert_yaxis();ax.set_xlabel('Bootstrap median lag-1 ACF with 95% percentile interval');ax.set_title('Selected feature series: moving-block bootstrap sensitivity');ax.grid(axis='x',alpha=.2)
else:
 ax.text(.5,.5,'Bootstrap interval fields unavailable in validated output',ha='center',va='center');ax.axis('off')
manifest.append(save(fig,'dependence_uncertainty','phase76_dependence_uncertainty','EMPIRICAL',sources[:3]+['research/quant/phase76/dependence_validation.json'],'Selected within-instrument/series lag-1 ACFs',len(labels),{'method':'circular moving-block bootstrap','replicates':300,'block_lengths':[20,40,80]},'Bootstrap intervals vary with block length, making dependence assumptions consequential.','Intervals rely on local-stationarity/mixing approximations, do not remove rolling overlap, and are not significance tests.'))
# 6 within-family correlation heatmaps level and difference for market rolling features; computed directly from stored values.
market=read_csv('market_prices'); instruments=sorted({r['instrument_id'] for r in market}); fs=['realized_volatility_20@1.0.0','parkinson_volatility_20@1.0.0','garman_klass_volatility_20@1.0.0','price_directional_balance_20@1.0.0','price_path_efficiency_20@1.0.0']
def matrix(transform):
    mats=[]
    for sym in instruments:
        rr=sorted([r for r in market if r['instrument_id']==sym],key=lambda r:r['observation_timestamp']); cols=[]
        for f in fs:
            v=np.array([float(r[f]) if r[f] else np.nan for r in rr]);
            if transform:
                z=np.full(len(v),np.nan);ok=np.isfinite(v[1:])&np.isfinite(v[:-1]);z[1:][ok]=np.diff(v)[ok];v=z
            cols.append(v)
        c=np.full((len(fs),len(fs)),np.nan)
        for i in range(len(fs)):
         for j in range(len(fs)):
          ok=np.isfinite(cols[i])&np.isfinite(cols[j]);
          if ok.sum()>2 and np.ptp(cols[i][ok])>0 and np.ptp(cols[j][ok])>0:
           from scipy.stats import spearmanr
           c[i,j]=spearmanr(cols[i][ok],cols[j][ok]).statistic
        mats.append(c)
    return np.nanmedian(np.stack(mats),axis=0)
lev=matrix(False); dif=matrix(True); fig,axs=plt.subplots(1,2,figsize=(10,5)); names=['Realized vol.','Parkinson vol.','Garman–Klass','Directional balance','Path efficiency']
for ax,c,title in zip(axs,[lev,dif],['Feature levels','First differences']):
 im=ax.imshow(c,vmin=-1,vmax=1,cmap='coolwarm');ax.set_xticks(range(len(fs)),names,rotation=35,ha='right',fontsize=7);ax.set_yticks(range(len(fs)),names,fontsize=7);ax.set_title(title)
 for i in range(len(fs)):
  for j in range(len(fs)):
   if np.isfinite(c[i,j]):ax.text(j,i,f'{c[i,j]:.2f}',ha='center',va='center',fontsize=7)
fig.colorbar(im,ax=axs.ravel().tolist(),label='Median within-instrument Spearman correlation',shrink=.75);fig.suptitle('Redundancy changes after adjacent-row differencing')
manifest.append(save(fig,'feature_innovation_redundancy','phase76_feature_innovation_redundancy','EMPIRICAL',[sources[0]],f'Market rolling feature family; median across {len(instruments)} instruments',{'features':len(fs),'instruments':len(instruments)},{'association':'pairwise-complete within-instrument Spearman','transformation':'first difference; adjacent finite source rows only'},'Descriptive redundancy patterns change after differencing; transformed columns remain related representations of the same observed series.','Correlation summaries are not conditional independence or predictive complementarity.'))
# 7 findings summary plot
rv=[r for r in OVER['feature_results'] if r['feature'].startswith('realized_volatility')]
lag1=(min(r['acf_overlapping']['1']['r'] for r in rv),max(r['acf_overlapping']['1']['r'] for r in rv));lag21=(min(r['acf_overlapping']['21']['r'] for r in rv),max(r['acf_overlapping']['21']['r'] for r in rv)); nmed=np.median([np.median([z['acf_adjacent_disjoint_windows']['r'] for z in r['nonoverlap_by_offset'] if z['acf_adjacent_disjoint_windows']['r'] is not None]) for r in rv])
fig,ax=plt.subplots(figsize=(10,5));ax.axis('off'); lines=[('OBSERVED',f'Realized-volatility lag-1 ACF across 5 instruments: {lag1[0]:.3f} to {lag1[1]:.3f}.'),('OFFSET SENSITIVITY',f'Median across instruments of 21 offset-specific disjoint-close-window ACFs: {nmed:.3f}; residual association remains.'),('HORIZON',f'Lag-21 overlapping ACF range: {lag21[0]:.3f} to {lag21[1]:.3f}; same source-row span as disjoint sampling.'),('INNOVATION','First differences differ descriptively from levels; no alpha or stochastic-innovation claim.'),('UNCERTAINTY','Block bootstrap intervals are block-length sensitive; non-overlap is not independence.'),('DECISION','MIXED_OR_INCONCLUSIVE: overlap contributes, but remaining persistence cannot be uniquely attributed.')]
for i,(h,t) in enumerate(lines):
 y=.9-i*.145;ax.text(.04,y,h,weight='bold',color='#245577',transform=ax.transAxes,fontsize=9,va='top');ax.text(.04,y-.035,t,transform=ax.transAxes,fontsize=8,va='top',wrap=True)
ax.set_title('Phase 76 — descriptive findings and unresolved interpretation',fontsize=14,pad=16)
manifest.append(save(fig,'research_findings_summary','phase76_research_findings_summary','EMPIRICAL',sources[:3]+['research/quant/phase76/overlap_analysis.json','research/quant/phase76/feature_innovation.json','research/quant/phase76/dependence_validation.json'],'Existing authorized matrices; no cross-source pooling',{'market_rows':12706,'macro_rows':6380,'cot_rows':522},{'summary':'registered diagnostics and worker outputs'},'Observed persistence remains after disjoint-window subsampling, while overlap and underlying process persistence cannot be uniquely decomposed from stored features alone.','Descriptive only; source availability/PIT and provider terms remain unverified; no predictive validation.'))
manifest_path=OUT/'figure_manifest.json'
if manifest_path.exists():
    old=json.load(open(manifest_path)); prior=old.get('figures',[])
    for old_item in prior:
        replacement=next((x for x in manifest if x['figure_id']==old_item['figure_id']),None)
        if replacement:
            old_item['superseded_by']=replacement['output_files'][0]['path']
    manifest=prior+manifest
manifest_path.write_text(json.dumps({'schema_version':1,'phase':76,'generated_at_utc':datetime.now(timezone.utc).isoformat(),'figures':manifest},indent=2)+'\n')
print(json.dumps({'manifest':str(manifest_path),'figures':len(manifest),'files':sum(len(x['output_files']) for x in manifest)},indent=2))
