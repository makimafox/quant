"""Render within-instrument Spearman feature complementarity from the frozen matrices."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[3]
BUNDLE=ROOT/'research/features/matrices/2026-11-13_snapshot_783'
OUT=ROOT/'reports/figures/phase75'
DATE=datetime.now(timezone.utc).strftime('%Y-%m-%d')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
datasets=['market_prices','macro_indicators','cot_positioning']
frames={d:pd.read_csv(BUNDLE/f'{d}.csv',parse_dates=['observation_timestamp']) for d in datasets}
fig,axes=plt.subplots(1,3,figsize=(18,7),constrained_layout=True)
summary={}
for ax,d in zip(axes,datasets):
 df=frames[d].sort_values(['instrument_id','observation_timestamp'])
 cols=[c for c in df if '@' in c]
 matrices=[]; ns=[]
 for instrument,g in df.groupby('instrument_id',sort=True):
  x=g[cols].apply(pd.to_numeric,errors='coerce')
  matrices.append(x.corr(method='spearman',min_periods=3).to_numpy())
  ns.append({'instrument_id':str(instrument),'rows':len(g),'features':len(cols)})
 mat=np.nanmedian(np.stack(matrices),axis=0)
 ax.imshow(mat,vmin=-1,vmax=1,cmap='RdBu_r')
 abbr={'price_path_efficiency_20':'path_eff20','price_directional_balance_20':'dir_bal20','realized_volatility_20':'RV20','parkinson_volatility_20':'PK20','garman_klass_volatility_20':'GK20','candle_body_range_fraction':'body_range','open_to_prior_close_log_change':'gap_change','log_range_autocorrelation_1_20':'range_acf','close_location_value':'CLV','macro_change_acceleration':'acceleration','macro_change_directional_balance_20':'direction20','macro_change_volatility_20':'volatility20','macro_native_change':'native_change','cot_noncommercial_spread_share':'spread_share','cot_net_position_change':'net_change','cot_net_position_share':'net_share'}
 labels=[abbr.get(c.split('@')[0],c.split('@')[0]) for c in cols]
 ax.set_xticks(range(len(cols)),labels,rotation=75,ha='right',fontsize=7)
 ax.set_yticks(range(len(cols)),labels,fontsize=7)
 ax.set_title(d.replace('_',' ').title())
 summary[d]={'features':cols,'instrument_count':len(matrices),'instrument_rows':ns,'median_within_instrument_spearman':mat.tolist()}
fig.suptitle('Within-instrument feature rank association (descriptive redundancy/complementarity)')
fig.colorbar(axes[-1].images[0],ax=axes,shrink=.75,label='Median Spearman correlation')
stem='feature_complementarity'
files=[]
for ext in ['png','svg','pdf']:
 base=OUT/f'{DATE}_phase75_{stem}'
 version=1
 while True:
  suffix='' if version==1 else f'_v{version}'
  path=Path(str(base)+suffix+f'.{ext}')
  if not path.exists(): break
  version+=1
 fig.savefig(path,dpi=300,bbox_inches='tight') if ext=='png' else fig.savefig(path,bbox_inches='tight')
 files.append({'path':str(path.relative_to(ROOT)),'sha256':sha(path)})
plt.close(fig)
sources=[str((BUNDLE/f'{d}.csv').relative_to(ROOT)) for d in datasets]
source_hashes={f'{d}.csv':sha(BUNDLE/f'{d}.csv') for d in datasets}
source_hashes['feature_registry.json']=sha(BUNDLE/'feature_registry.json')
entry={'figure_id':Path(files[0]['path']).stem.replace(f'{DATE}_phase75_',''),'generated_at_utc':datetime.now(timezone.utc).isoformat(),'source_paths':sources+[str((BUNDLE/'feature_registry.json').relative_to(ROOT))],'source_sha256':source_hashes,'output_files':files,'dataset_instrument':'Market, macro, COT; within-instrument correlations summarized by median across instruments/series','analysis_method':'Pairwise-complete Spearman correlations computed independently within each instrument_id; display the unweighted median correlation across instruments. No cross-source join.','configuration':{'correlation':'Spearman','missing':'pairwise complete','aggregation':'unweighted instrument median','min_periods':3},'figure_type':'EMPIRICAL','sample_size':{d:{'rows':len(frames[d]),'instruments':int(frames[d].instrument_id.nunique())} for d in datasets},'code_revision':{'path':'research/quant/phase75/generate_complementarity_figure.py','sha256':sha(Path(__file__))},'interpretation':'High absolute association indicates descriptive redundancy in these stored features; low association indicates distinct marginal rank patterns, not predictive complementarity.','limitations':'Pairwise associations do not establish conditional independence, causal structure, or predictive information gain. Macro series differ in cadence and missingness; COT report timing is not first-availability evidence.'}
manifest_path=OUT/'figure_manifest.json'
manifest=json.loads(manifest_path.read_text())
manifest['generated_at_utc']=datetime.now(timezone.utc).isoformat(); manifest['figures'].append(entry)
manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
(OUT/'feature_complementarity_summary.json').write_text(json.dumps({'snapshot_id':'783:783:','source_sha256':source_hashes,'results':summary},indent=2,allow_nan=False)+'\n')
print(json.dumps({'figure_id':stem,'files':files},indent=2))
