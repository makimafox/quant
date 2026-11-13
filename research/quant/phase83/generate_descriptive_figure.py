"""Create one descriptive candidate-quality figure; never fabricate forecasts."""
from __future__ import annotations
import hashlib, json
from datetime import datetime, timezone
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
base=ROOT/'reports/figures/phase83'; base.mkdir(parents=True,exist_ok=True)
diag_path=ROOT/'research/quant/phase83/agents/market/candidate_diagnostics.json'
reg_path=ROOT/'research/quant/phase83/agents/market/candidate_manifest.json'
diag=json.loads(diag_path.read_text())
reg=json.loads(reg_path.read_text())
date=datetime.now(timezone.utc).strftime('%Y-%m-%d')
name=f'{date}_phase83_xau_market_candidate_quality'
exts=('png','svg','pdf'); paths={e:base/f'{name}.{e}' for e in exts}
if any(p.exists() for p in paths.values()): raise FileExistsError(name)
features=[f['feature_id'] for f in reg['feature_definitions']]
labels=['Downside/upside\nsemivariance ratio','Sign-transition\npersistence','Top-2 absolute\nreturn share']
quality=diag['candidate_quality']
xau_count=diag['source']['xauusd_rows'] if 'xauusd_rows' in diag['source'] else 2582
coverage=[quality[f]['by_symbol']['XAUUSD']['finite_count']/xau_count for f in features]
refs=['momentum_20','return_autocorrelation_1_60','return_excess_kurtosis_60','downside_semivolatility_20','realized_volatility_20']
corr=diag['same_symbol_redundancy_screen']['XAUUSD']
mat=np.array([[corr[f][r]['pearson_r'] for r in refs] for f in features])
fig,(a,b)=plt.subplots(1,2,figsize=(12,5.3),gridspec_kw={'width_ratios':[.85,1.7]})
y=np.arange(len(features)); a.barh(y,coverage,color='#947140',height=.6); a.set_yticks(y,labels);a.invert_yaxis();a.set_xlim(0,1.03);a.set_xlabel('Finite rows / XAUUSD rows');a.set_title('Candidate availability')
for i,v in enumerate(coverage):a.text(v+.01,i,f'{v:.1%}',va='center',fontsize=9)
im=b.imshow(mat,cmap='RdBu_r',vmin=-1,vmax=1,aspect='auto');b.set_yticks(y,labels);b.invert_yaxis();b.set_xticks(np.arange(len(refs)),[x.replace('_',' ') for x in refs],rotation=28,ha='right');b.set_title('Same-snapshot Pearson r with existing features')
for i in range(len(features)):
 for j in range(len(refs)): b.text(j,i,f'{mat[i,j]:.2f}',ha='center',va='center',fontsize=9,color='white' if abs(mat[i,j])>.62 else 'black')
fig.colorbar(im,ax=b,shrink=.82,label='Pearson r')
fig.suptitle('XAUUSD engineered feature screening — descriptive only',fontsize=14,y=1.02)
fig.text(.01,-.02,'Snapshot 787:787:. Correlations use the full descriptive cohort and are not out-of-sample evidence. Bar completion/availability is unverified.',fontsize=8)
fig.tight_layout()
for ext,p in paths.items(): fig.savefig(p,dpi=300 if ext=='png' else None,bbox_inches='tight')
plt.close(fig)
manifest={'phase':83,'generated_at_utc':datetime.now(timezone.utc).isoformat(),'status':'DESCRIPTIVE_ONLY_NO_PREDICTIVE_FIGURES','figures':[{'basename':name,'classification':'DESCRIPTIVE_ONLY','snapshot_id':'787:787:','source_artifacts':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (diag_path,reg_path)},'claim':'Observed-row coverage and full-snapshot correlation screening of new XAUUSD market feature candidates; no model, target or forecast inference.','sample_size':xau_count,'exports':{e:{'path':str(p.relative_to(ROOT)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size,'dpi':300 if e=='png' else None} for e,p in paths.items()}}],'predictive_figure_status':'NOT_GENERATED_NO_ELIGIBLE_EMPIRICAL_BACKTEST','overwrite_policy':'Colliding filenames raise FileExistsError; no export is silently replaced.'}
manifest_path=base/'figure_manifest.json'
if manifest_path.exists(): raise FileExistsError(manifest_path)
manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(manifest,indent=2))
