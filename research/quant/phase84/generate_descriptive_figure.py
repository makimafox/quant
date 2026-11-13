"""Generate Phase84 descriptive feature-support and redundancy figure; no targets/models."""
from __future__ import annotations
import hashlib,json
from datetime import datetime,timezone
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
PHASE=ROOT/'research/quant/phase84'
OUT=ROOT/'reports/figures/phase84'
OUT.mkdir(parents=True,exist_ok=True)
MATRIX=ROOT/'research/quant/phase84/feature_matrices/xauusd_features_primary_assumption.csv'
MARKET=ROOT/'research/quant/phase84/agents/market/market_feature_matrix.csv'
DIAG=PHASE/'feature_matrix_alignment_diagnostics.json'

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    day=datetime.now(timezone.utc).date().isoformat()
    base=f'{day}_phase84_xau_feature_support_and_redundancy_v3'
    paths={ext:OUT/f'{base}.{ext}' for ext in ('png','svg','pdf')}
    exists=[p.name for p in paths.values() if p.exists()]
    if exists: raise FileExistsError(f'Figure export collision: {exists}')
    data=pd.read_csv(MATRIX,parse_dates=['trade_date'])
    market=pd.read_csv(MARKET)
    xau=market[market.symbol.eq('XAUUSD')].drop(columns='symbol').set_index('trade_date')
    xau=xau.select_dtypes(include='number')
    diag=json.loads(DIAG.read_text())['assumption_scenarios']['primary_assumption']['feature_families']
    groups={
      'XAU market':[c for c in data if c.startswith('xau__')],
      'Other market':[c for c in data if any(c.startswith(p) for p in ('XAGUSD__','DX-Y.NYB__','idx_GSPC__','idx_VIX__'))],
      'Cross-asset':[c for c in data if c.startswith('cross_asset__')],
      'Macro':[c for c in data if c.startswith('macro_')],
      'COT':[c for c in data if c.startswith('cot__')],
    }
    colors=['#bc6c25','#457b9d','#2a9d8f','#6d597a','#e76f51']
    fig,(ax1,ax2)=plt.subplots(1,2,figsize=(14,5.8),gridspec_kw={'width_ratios':[1.15,1]})
    # Relative within-family feature support over the XAU date grid.
    for (name,cols),color in zip(groups.items(),colors):
        if not cols: continue
        series=data.set_index('trade_date')[cols].notna().mean(axis=1).sort_index()
        weekly=series.resample('W').mean()
        ax1.plot(weekly.index,weekly.values,label=f'{name} ({len(cols)} features)',color=color,lw=1.8)
    ax1.set_title('Feature availability under primary lag assumptions')
    ax1.set_ylabel('Share of family features with a value')
    ax1.set_ylim(-0.03,1.03);ax1.grid(alpha=.22);ax1.legend(frameon=False,fontsize=8,loc='lower right')
    ax1.set_xlabel('XAUUSD origin date')
    # Correlation heatmap is descriptive and restricted to XAU-derived market features.
    cols=['momentum_5','momentum_20','momentum_60','realized_volatility_5','realized_volatility_20','realized_volatility_60','volatility_regime_log_20_60','price_path_efficiency_20','price_directional_balance_20','range_expansion_log_20v60']
    cols=[c for c in cols if c in xau]
    corr=xau[cols].corr(min_periods=100)
    image=ax2.imshow(corr.values,cmap='RdBu_r',vmin=-1,vmax=1,aspect='auto')
    ax2.set_xticks(range(len(cols)),[x.replace('momentum_','mom ').replace('realized_volatility_','RV ').replace('volatility_regime_log_','regime ').replace('price_path_efficiency_','eff ').replace('price_directional_balance_','balance ').replace('range_expansion_log_','range ') for x in cols],rotation=42,ha='right',fontsize=7)
    ax2.set_yticks(range(len(cols)),[x.replace('_',' ') for x in cols],fontsize=7)
    ax2.set_title('Same-snapshot XAU market-feature correlation')
    for i in range(len(cols)):
      for j in range(len(cols)):
        if np.isfinite(corr.iloc[i,j]): ax2.text(j,i,f'{corr.iloc[i,j]:.2f}',ha='center',va='center',fontsize=6,color='black')
    fig.colorbar(image,ax=ax2,fraction=.046,pad=.04,label='Pearson correlation')
    fig.suptitle('Phase 84 — descriptive feature support and redundancy',fontsize=15,fontweight='bold')
    fig.text(.5,.01,'Descriptive only. Date lags are assumptions; no target, model, prediction or performance result is shown.',ha='center',fontsize=9,color='#555')
    fig.tight_layout(rect=(0,.12,1,.94))
    fig.savefig(paths['png'],dpi=300,bbox_inches='tight')
    fig.savefig(paths['svg'],bbox_inches='tight')
    fig.savefig(paths['pdf'],bbox_inches='tight')
    plt.close(fig)
    manifest={'phase':84,'status':'DESCRIPTIVE_ONLY_NO_PREDICTIVE_FIGURES','generated_at_utc':datetime.now(timezone.utc).isoformat(),'figure_basename':base,'claim':'Per-family date-grid feature availability under explicit primary lag assumptions and same-snapshot XAU feature correlation; no predictive or model inference.','snapshot_id':'787:787:','input_hashes':{str(p.relative_to(ROOT)):sha(p) for p in (MATRIX,MARKET,DIAG)},'scenario':'primary_assumption; sensitivity_lag_plus retained in diagnostics and not selected by outcome','exports':{ext:{'path':str(path.relative_to(ROOT)),'sha256':sha(path),'bytes':path.stat().st_size,'dpi':300 if ext=='png' else None} for ext,path in paths.items()},'predictive_figure_status':'NOT_GENERATED_NO_EMPIRICAL_MODEL_EXECUTION'}
    manifest_path=OUT/'figure_manifest.json'
    previous=json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    entries=[]
    if previous:
      entries.extend(previous.get('figures',[]))
      prior_current=previous.get('current_figure_basename')
      for prior_entry in entries:
        if prior_entry.get('figure_basename')==prior_current:
          prior_entry['status']='SUPERSEDED_FOR_LABEL_READABILITY; EXPORT_HASHES_RETAINED'
      if not entries and previous.get('figure_basename'):
        entries.append({'figure_basename':previous['figure_basename'],'status':'DESCRIPTIVE_ONLY_PRIOR_MATRIX_VERSION','input_hashes':previous.get('input_hashes',{}),'exports':previous.get('exports',{})})
    entries.append(manifest)
    combined={'phase':84,'status':'DESCRIPTIVE_ONLY_NO_PREDICTIVE_FIGURES','current_figure_basename':base,'figures':entries,'superseded_unretained':previous.get('superseded_unretained',[]) if previous else [],'predictive_figure_status':'NOT_GENERATED_NO_EMPIRICAL_MODEL_EXECUTION'}
    manifest_path.write_text(json.dumps(combined,indent=2)+'\n')
    print(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
