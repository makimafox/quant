"""Generate Phase 75 descriptive figures from the frozen Phase 70 matrix bundle."""
from __future__ import annotations
import hashlib, json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
BUNDLE = ROOT / 'research/features/matrices/2026-11-13_snapshot_783'
OUT = ROOT / 'reports/figures/phase75'
DATE = datetime.now(timezone.utc).strftime('%Y-%m-%d')
FEATURE_PREFIX = {'market_prices': 'market', 'macro_indicators': 'macro', 'cot_positioning': 'cot'}
LAGS = (1, 5, 20)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def feature_cols(df):
    return [c for c in df.columns if '@' in c]

def save_figure(fig, stem, details, source_hashes):
    outputs=[]
    for ext in ('png','svg','pdf'):
        base=OUT/f'{DATE}_phase75_{stem}'
        version=1
        while True:
            suffix='' if version==1 else f'_v{version}'
            candidate=Path(str(base)+suffix+f'.{ext}')
            if not candidate.exists(): break
            version+=1
        path=candidate
        if ext=='png': fig.savefig(path,dpi=300,bbox_inches='tight')
        else: fig.savefig(path,bbox_inches='tight')
        outputs.append({'path':str(path.relative_to(ROOT)),'sha256':sha(path)})
    plt.close(fig)
    return {'figure_id':Path(outputs[0]['path']).stem.replace(f'{DATE}_phase75_',''),'generated_at_utc':datetime.now(timezone.utc).isoformat(),'source_paths':details['source_paths'],'source_sha256':source_hashes,'output_files':outputs,'dataset_instrument':details['dataset_instrument'],'analysis_method':details['analysis_method'],'configuration':details['configuration'],'figure_type':'EMPIRICAL','sample_size':details['sample_size'],'code_revision':{'path':'research/quant/phase75/generate_figures.py','sha256':sha(Path(__file__))},'interpretation':details['interpretation'],'limitations':details['limitations']}

frames={name:pd.read_csv(BUNDLE/f'{name}.csv',parse_dates=['observation_timestamp']) for name in FEATURE_PREFIX}
hashes={name:sha(BUNDLE/f'{name}.csv') for name in FEATURE_PREFIX}
registry_hash=sha(BUNDLE/'feature_registry.json')
entries=[]
# Temporal dependence: per instrument series, report median signed ACF across instruments at selected lags.
fig, axes=plt.subplots(1,3,figsize=(18,6),constrained_layout=True)
summary={}
for ax,(dataset,df) in zip(axes,frames.items()):
    cols=feature_cols(df); rows=[]
    for col in cols:
        per=[]
        for instrument,g in df.sort_values('observation_timestamp').groupby('instrument_id',sort=True):
            x=pd.to_numeric(g[col],errors='coerce')
            vals=[]
            for lag in LAGS:
                vals.append(float(x.autocorr(lag=lag)) if len(x)>lag+2 and x.nunique()>1 else np.nan)
            per.append({'instrument':str(instrument),'n':int(x.size),'acf':vals})
        arr=np.array([x['acf'] for x in per],float)
        rows.append({'feature':col,'per_instrument':per,'median_acf_by_lag':np.nanmedian(arr,axis=0).tolist(),'instrument_count':len(per)})
    summary[dataset]=rows
    mat=np.array([r['median_acf_by_lag'] for r in rows],float)
    ax.imshow(mat,aspect='auto',vmin=-1,vmax=1,cmap='RdBu_r')
    ax.set_title(dataset.replace('_',' ').title())
    ax.set_xticks(range(len(LAGS)),[f'Lag {v}' for v in LAGS])
    ax.set_yticks(range(len(cols)),[c.split('@')[0] for c in cols],fontsize=7)
    ax.set_xlabel('Adjacent stored rows')
fig.suptitle('Feature temporal dependence (signed autocorrelation)')
fig.colorbar(axes[-1].images[0],ax=axes,shrink=.75,label='Pearson autocorrelation')
entries.append(save_figure(fig,'feature_temporal_dependence',{'source_paths':[str((BUNDLE/f'{n}.csv').relative_to(ROOT)) for n in frames]+[str((BUNDLE/'feature_registry.json').relative_to(ROOT))],'dataset_instrument':'Market, macro, and COT features; within-instrument only','analysis_method':'Pearson autocorrelation of each feature in timestamp order at lags 1, 5, 20 stored rows; cells show median across instruments; no cross-source joins.','configuration':{'lags':LAGS,'aggregation':'median across instrument series','sorting':'observation_timestamp ascending','missing':'preserve source-row positions; pairwise finite observations only; never bridge missing rows'},'sample_size':{n:{'rows':len(df),'instruments':int(df.instrument_id.nunique())} for n,df in frames.items()},'interpretation':'Temporal dependence differs across feature families and lag lengths; this figure is descriptive and does not establish predictive value or availability at the historical timestamp.','limitations':'Instrument-level ACFs are summarized by median; unequal histories are not weighted. Historical PIT and provider terms remain unverified.'},{**hashes,'feature_registry.json':registry_hash}))
# Conditional distributions formed within each instrument/series, then equally weighted.
fig, axes=plt.subplots(2,3,figsize=(17,9),constrained_layout=True)
axes=axes.flat
conditional={}
configs=[('market_prices','close_location_value@1.0.0','realized_volatility_20@1.0.0','Realized volatility (20 rows)','Close location value',None),('macro_indicators','macro_change_directional_balance_20@1.0.0','macro_change_volatility_20@1.0.0','Native-change volatility (20 rows)','Directional balance (20 rows)','CPIAUCSL'),('macro_indicators','macro_change_directional_balance_20@1.0.0','macro_change_volatility_20@1.0.0','Native-change volatility (20 rows)','Directional balance (20 rows)','DFF'),('macro_indicators','macro_change_directional_balance_20@1.0.0','macro_change_volatility_20@1.0.0','Native-change volatility (20 rows)','Directional balance (20 rows)','DFII10'),('cot_positioning','cot_net_position_share@1.0.0','cot_net_position_change@1.0.0','Position change (adjacent reports)','Net position / open interest',None)]
for ax,(dataset,ycol,xcol,xlabel,ylabel,only_instrument) in zip(axes,configs):
    df=frames[dataset].sort_values(['instrument_id','observation_timestamp']).copy()
    x=pd.to_numeric(df[xcol],errors='coerce'); y=pd.to_numeric(df[ycol],errors='coerce')
    paired=df.assign(_x=x,_y=y).dropna(subset=['_x','_y'])
    if only_instrument is not None: paired=paired.loc[paired['instrument_id']==only_instrument]
    by_label={}; details={}; labels=['Low','Middle','High'] if dataset!='macro_indicators' else ['Zero','Nonzero low','Nonzero high']
    for inst,g in paired.groupby('instrument_id',sort=True):
        if dataset=='macro_indicators':
            xv=g['_x']; zero=xv.eq(0); group=pd.Series(index=g.index,dtype='object'); group.loc[zero]='Zero'
            nz=xv.loc[~zero]
            if len(nz): group.loc[nz.index]=np.where(nz<=nz.median(),'Nonzero low','Nonzero high')
        else:
            try: group=pd.qcut(g['_x'],3,labels=['Low','Middle','High'],duplicates='drop')
            except ValueError: group=pd.Series(['All']*len(g),index=g.index)
        details[str(inst)]={}
        for label in labels:
            vals=g.loc[group==label,'_y']
            if len(vals):
                by_label.setdefault(label,[]).append((str(inst),vals.to_numpy()))
                details[str(inst)][label]={'n':int(len(vals)),'median':float(vals.median()),'q25':float(vals.quantile(.25)),'q75':float(vals.quantile(.75))}
    group_summary=[]
    for label in labels:
        series=by_label.get(label,[])
        if not series: continue
        # Each contributing instrument/series has total weight 1/K, regardless of row count.
        vals=np.concatenate([v for _,v in series])
        weights=np.concatenate([np.full(len(v),1/len(v)/len(series)) for _,v in series])
        ax.hist(vals,bins=24,weights=weights,density=True,histtype='step',linewidth=1.8,label=f'{label} (n={len(vals)}, groups={len(series)})')
        medians=[float(np.median(v)) for _,v in series]
        group_summary.append({'condition':label,'row_n':int(len(vals)),'group_count':len(series),'equal_group_weight_density':True,'median_of_group_medians':float(np.median(medians)),'group_medians':dict(zip([i for i,_ in series],medians))})
    ax.set_title(only_instrument if only_instrument is not None else dataset.replace('_',' ').title()); ax.set_xlabel(ylabel); ax.set_ylabel('Equal-group-weight density'); ax.legend(fontsize=8)
    conditional_key=f'{dataset}:{only_instrument or "all"}'
    conditional[conditional_key]={'conditioning_feature':xcol,'outcome_feature':ycol,'paired_n':int(len(paired)),'grouping':'within instrument_id tertiles' if dataset in {'market_prices','cot_positioning'} else f'within {only_instrument}: zero vs split at median among nonzero conditioning values','groups':group_summary,'per_instrument_or_series':details}
for ax in list(axes)[len(configs):]: ax.set_visible(False)
fig.suptitle('Within-instrument/series conditional feature distributions')
entries.append(save_figure(fig,'conditional_distributions',{'source_paths':[str((BUNDLE/f'{n}.csv').relative_to(ROOT)) for n in frames]+[str((BUNDLE/'feature_registry.json').relative_to(ROOT))],'dataset_instrument':'Market instruments, separate CPIAUCSL/DFF/DFII10 panels, and GOLD COT; groups formed within instrument/series','analysis_method':'Condition each outcome feature on within-instrument or within-series activity groups; each contributing instrument/series receives equal total density weight within a condition. No cross-source joins.','configuration':{'market':{'condition':'realized_volatility_20@1.0.0','value':'close_location_value@1.0.0','binning':'within instrument empirical tertiles'},'macro':{'condition':'macro_change_volatility_20@1.0.0','value':'macro_change_directional_balance_20@1.0.0','binning':'within-series zero vs lower/higher nonzero split at median'},'cot':{'condition':'cot_net_position_change@1.0.0','value':'cot_net_position_share@1.0.0','binning':'within GOLD empirical tertiles'},'missing':'paired finite observations only','histogram_bins':24,'density_weighting':'equal total weight per contributing instrument/series'},'sample_size':{k:v['paired_n'] for k,v in conditional.items()},'interpretation':'Descriptive conditional distributions after within-instrument/series grouping. Each series has a separate panel; medians summarize group medians and curves assign equal total weight to each contributing instrument within that panel.','limitations':'Unadjusted descriptive conditioning; small macro CPI sample and differing native frequencies remain. Macro series are plotted separately. COT report_date and macro observation dates are not publication clocks. No causal, predictive, or PIT interpretation.'},{**hashes,'feature_registry.json':registry_hash}))
manifest={'schema_version':1,'phase':75,'generated_at_utc':datetime.now(timezone.utc).isoformat(),'figures':entries}
mp=OUT/'figure_manifest.json'
if mp.exists():
    manifest=json.loads(mp.read_text())
    for old in manifest.get('figures',[]):
        if old.get('figure_id','').startswith(('feature_temporal_dependence','conditional_distributions')):
            old['superseded_by']=old['figure_id']+'_v5'
            old['limitations']=old.get('limitations','')+' Superseded by a corrected figure that preserves source-row positions and series-specific conditioning.'
    manifest['generated_at_utc']=datetime.now(timezone.utc).isoformat()
    manifest.setdefault('figures',[]).extend(entries)
else:
    manifest={'schema_version':1,'phase':75,'generated_at_utc':datetime.now(timezone.utc).isoformat(),'figures':entries}
mp.write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
# Machine-readable numerical outputs that support the plotted summaries.
(OUT/'temporal_dependence_summary.json').write_text(json.dumps({'snapshot_id':'783:783:','matrix_sha256':hashes,'feature_registry_sha256':registry_hash,'lags':LAGS,'results':summary},indent=2,allow_nan=False)+'\n')
(OUT/'conditional_distribution_summary.json').write_text(json.dumps({'snapshot_id':'783:783:','matrix_sha256':hashes,'feature_registry_sha256':registry_hash,'results':conditional},indent=2,allow_nan=False)+'\n')
print(json.dumps({'figures':[(e['figure_id'],[o['path'] for o in e['output_files']]) for e in entries],'manifest':str(mp),'temporal_feature_counts':{k:len(v) for k,v in summary.items()},'conditional':conditional},indent=2))
