"""Summarize observed descriptive outcomes without implying predictive performance."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,textwrap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'reports/figures/phase75'
DATE=datetime.now(timezone.utc).strftime('%Y-%m-%d')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
market=json.loads((ROOT/'research/quant/phase75/market_temporal_analysis.json').read_text())
macro=json.loads((ROOT/'research/quant/phase75/macro_cot_analysis.json').read_text())
comp=json.loads((ROOT/'research/quant/phase75/feature_complementarity.json').read_text())
rows=[
('MKT-TEMP-PERSIST-01','Rolling market volatility','Lag-1 ACF about 0.986–0.992; lag-20 remains positive.','Strong observed persistence; 20-row features overlap by 19 rows.'),
('MKT-VOL-ASSOC-02','Same-row candle/volatility','Candle-body vs realized-volatility r=-0.131; close-location r=-0.173.','Descriptive association only; pooled instruments and no inference.'),
('P75-MACRO-TEMPORAL-PERSISTENCE','Macro native changes','Lag-1 Spearman: CPI +0.487, DFF -0.048, DFII10 +0.007.','Series-specific, heterogeneous pattern; cadence and units differ.'),
('P75-COT-POSITIONING-DYNAMICS','COT weekly stored reports','Lag-1 Spearman: net share +0.957, spread share +0.823, net change +0.183.','Levels/composition persist more than adjacent-report change; report-time availability unknown.'),
('F75-COMP-01 / F75-COMP-02','Market feature redundancy','Volatility estimators r=0.898–0.997; candle body/close location r=0.834–0.862.','Redundant descriptive clusters; no superiority or predictive complementarity established.'),
('F75-COMP-05','COT feature distinctions','Net share vs spread share r=-0.360; net change vs net share r=0.119.','Level, composition, and change differ descriptively; timing caveat remains.'),
]
fig,ax=plt.subplots(figsize=(15,10)); ax.axis('off')
ax.set_title('Phase 75 descriptive hypothesis outcomes',fontsize=16,pad=18)
columns=['Hypothesis','Observed evidence','Outcome / limitation']
cell=[[textwrap.fill(a+'\n'+b,width=30),textwrap.fill(c,width=48),textwrap.fill(d,width=58)] for a,b,c,d in rows]
tab=ax.table(cellText=cell,colLabels=columns,cellLoc='left',colLoc='left',colWidths=[.24,.36,.40],loc='center')
tab.auto_set_font_size(False); tab.set_fontsize(8); tab.scale(1,2.6)
for (r,c),cell_obj in tab.get_celld().items():
 cell_obj.set_edgecolor('#c8ced8')
 if r==0: cell_obj.set_facecolor('#e8edf4'); cell_obj.set_text_props(weight='bold')
 else: cell_obj.set_facecolor('#ffffff' if r%2 else '#f6f8fb')
fig.text(.01,.01,'Descriptive estimates only. No targets, predictive models, p-values, or out-of-sample results were produced.',fontsize=9)
base=OUT/f'{DATE}_phase75_research_hypothesis_outcome_summary'; files=[]
for ext in ['png','svg','pdf']:
 v=1
 while True:
  suffix='' if v==1 else f'_v{v}'
  p=Path(str(base)+suffix+'.'+ext)
  if not p.exists(): break
  v+=1
 if ext=='png': fig.savefig(p,dpi=300,bbox_inches='tight')
 else: fig.savefig(p,bbox_inches='tight')
 files.append({'path':str(p.relative_to(ROOT)),'sha256':sha(p)})
plt.close(fig)
sources=['research/quant/phase75/market_temporal_analysis.json','research/quant/phase75/macro_cot_analysis.json','research/quant/phase75/feature_complementarity.json']
entry={'figure_id':Path(files[0]['path']).stem.replace(f'{DATE}_phase75_',''),'generated_at_utc':datetime.now(timezone.utc).isoformat(),'source_paths':sources,'source_sha256':{s:sha(s) for s in sources},'output_files':files,'dataset_instrument':'Existing market, macro, and COT feature matrices; descriptive only','analysis_method':'Evidence summary table transcribed from registered descriptive diagnostics and redundancy analysis; no new statistical tests.','configuration':{'outcome_rows':len(rows),'predictive_metrics_included':False},'figure_type':'EMPIRICAL','sample_size':{'market_rows':market['row_count'],'macro_rows':sum(g['n_rows'] for g in macro['data']['macro']['groups']),'cot_rows':macro['data']['cot']['row_count']},'code_revision':{'path':'research/quant/phase75/generate_hypothesis_outcomes_figure.py','sha256':sha(Path(__file__))},'interpretation':'Summarizes observed descriptive patterns and their caveats, including negative/weak and heterogeneous findings.','limitations':'Summary is not an inferential test; inherited correlations are descriptive and subject to serial dependence, overlapping windows, multiple comparisons, and historical availability limits.'}
mp=OUT/'figure_manifest.json'; manifest=json.loads(mp.read_text()); manifest['generated_at_utc']=datetime.now(timezone.utc).isoformat(); manifest['figures'].append(entry); mp.write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps({'figure_id':entry['figure_id'],'files':files},indent=2))
