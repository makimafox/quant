"""Rebuild Phase 71 documentation figures from verified Phase 69/70 artifacts.

No targets are computed. Empirical panels summarize existing descriptive artifacts;
protocol panels are explicitly illustrative.
"""
from __future__ import annotations
import hashlib, json, subprocess
from datetime import datetime, timezone
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'reports/figures/phase71'
FIGURE_MANIFEST = ROOT / 'reports/figures/phase71_figure_manifest.json'
BUNDLE = ROOT / 'research/features/matrices/2026-11-13_snapshot_783'
QUALITY = ROOT / 'research/features/quality/feature_quality_registry.json'
DIAG = ROOT / 'reports/figures/phase70/diagnostics.json'
PHASE70_MANIFEST = ROOT / 'reports/figures/phase70/figure_manifest.json'
UTC_NOW = datetime.now(timezone.utc)
DATE = UTC_NOW.strftime('%Y-%m-%d')
STAMP = UTC_NOW.isoformat(timespec='seconds').replace('+00:00', 'Z')

BENCHMARK_DIR = ROOT / 'research/benchmarks/phase71'
REPRODUCIBILITY_MANIFEST = BENCHMARK_DIR / 'reproducibility_manifest.json'
GENERATED_ARTIFACT_PATHS = [
    'research/benchmarks/phase71/benchmark_specification.json',
    'research/benchmarks/phase71/feature_selection.json',
    'research/benchmarks/phase71/eligibility_matrix.json',
    'research/benchmarks/phase71/research_readiness.json',
    'reports/figures/phase71_figure_manifest.json',
]
IMPLEMENTATION_CODE_PATHS = [
    'src/quant/eda/features/benchmark/matrix.py',
    'src/quant/eda/features/matrix_builder.py',
    'src/quant/eda/features/benchmark/specification.py',
    'src/quant/eda/features/benchmark/eligibility.py',
    'src/quant/eda/features/benchmark/validation.py',
    'research/benchmarks/phase71/generate_figures.py',
]



def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n', encoding='utf-8')

def write_reproducibility_manifest(source_hashes: dict[str, str], revision: str) -> None:
    generated = [{'path': path, 'sha256': sha(ROOT / path)} for path in GENERATED_ARTIFACT_PATHS]
    code = [{'path': path, 'sha256': sha(ROOT / path)} for path in IMPLEMENTATION_CODE_PATHS]
    spec_hash = next(item['sha256'] for item in generated if item['path'].endswith('/benchmark_specification.json'))
    manifest_hash = sha(FIGURE_MANIFEST)
    write_json(REPRODUCIBILITY_MANIFEST, {
        'schema_version': 2,
        'phase': 71,
        'generated_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z'),
        'code_revision': revision,
        'source_artifacts': [{'path': path, 'sha256': digest} for path, digest in source_hashes.items()],
        'benchmark_specification': 'research/benchmarks/phase71/benchmark_specification.json',
        'benchmark_specification_sha256': spec_hash,
        'generated_artifacts': generated,
        'implementation_code': code,
        'figure_manifest': 'reports/figures/phase71_figure_manifest.json',
        'figure_manifest_sha256': manifest_hash,
        # Retained for existing consumers; detailed hashes are in generated_artifacts.
        'artifacts': [item['path'] for item in generated],
    })

def existing_outputs_match(source_hashes: dict[str, str]) -> bool:
    """Reuse a complete same-date render only when provenance and every hash match."""
    path = FIGURE_MANIFEST
    if not path.is_file():
        return False
    try:
        current = json.loads(path.read_text(encoding='utf-8'))
        recorded = {item['path']: item['sha256'] for item in current['source_artifacts']}
        if recorded != source_hashes or current.get('generator_sha256') != sha(Path(__file__)):
            return False
        expected = {f"{DATE}_phase71_{name}" for name in (
            'feature_eligibility_matrix', 'dataset_coverage_missingness', 'curated_feature_selection',
            'chronological_evaluation_protocol', 'research_readiness_gaps', 'feature_redundancy_overview')}
        found = set()
        for figure in current['figures']:
            stem = Path(figure['files'][0]['path']).stem
            found.add(stem)
            for output in figure['files']:
                out_path = ROOT / output['path']
                if not out_path.is_file() or sha(out_path) != output['sha256']:
                    return False
        return expected == found
    except (KeyError, OSError, ValueError, TypeError):
        return False

def style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':13,'axes.labelsize':9,
                         'figure.facecolor':'white','axes.facecolor':'#fbfcfe','savefig.facecolor':'white',
                         'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})

def save(fig, name):
    files=[]
    for ext in ('png','svg','pdf'):
        p=OUT/f'{DATE}_phase71_{name}.{ext}'
        if p.exists():
            raise FileExistsError(f'refusing to overwrite existing figure: {p}')
        fig.savefig(p, dpi=300 if ext=='png' else None, bbox_inches='tight')
        files.append(p)
    plt.close(fig)
    return files

def input_hashes():
    return {str(p.relative_to(ROOT)):sha(p) for p in (QUALITY,BUNDLE/'manifest.json',BUNDLE/'market_prices.csv',BUNDLE/'macro_indicators.csv',BUNDLE/'cot_positioning.csv',DIAG,PHASE70_MANIFEST)}

def main():
    style()
    OUT.mkdir(parents=True, exist_ok=True)
    q=json.loads(QUALITY.read_text()); manifest=json.loads((BUNDLE/'manifest.json').read_text()); diag=json.loads(DIAG.read_text())
    records=q['features']; source_hashes=input_hashes()
    if existing_outputs_match(source_hashes):
      rev=subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,text=True,capture_output=True,check=True).stdout.strip()
      write_reproducibility_manifest(source_hashes, rev)
      return
    feature_dataset={}
    for dataset_entry in manifest['matrices'].values():
      for col in dataset_entry['feature_columns']:
        feature_dataset[col.split('@',1)[0]]=dataset_entry['dataset_id']
    for r in records: r['dataset_id']=feature_dataset.get(r['feature_id'])
    dispositions={r['feature_id']:r['recommended_descriptive_library_disposition'] for r in records}
    families={r['feature_id']:r['feature_family'] for r in records}
    # Machine-readable selection and eligibility derived solely from the curated registry/evidence.
    selection={'schema_version':1,'phase':71,'source_registry':str(QUALITY.relative_to(ROOT)),'source_registry_sha256':sha(QUALITY),
      'policy':{'default':'RETAIN','warning':'excluded unless explicit acknowledgement','deprioritized':'excluded by default; retained in registry'},
      'features':[{'feature_id':r['feature_id'],'dataset_id':r.get('dataset_id'),'feature_family':r['feature_family'],
                   'disposition':r['recommended_descriptive_library_disposition'],'availability_status':r['availability_status'],
                   'default_selected':r['recommended_descriptive_library_disposition']=='RETAIN'} for r in records]}
    # Dataset is operational selection unit; authorization evidence applies to feature engineering only.
    elig={'schema_version':1,'phase':71,'source_snapshot_id':manifest['database_snapshot_id'],'source_manifest_sha256':sha(BUNDLE/'manifest.json'),
      'interpretation':'Gate states are independent. UNKNOWN is not a pass and does not imply prohibition.',
      'datasets':[]}
    for key,entry in manifest['matrices'].items():
      auth=entry.get('data_use_authorization',{})
      elig['datasets'].append({'dataset_id':entry['dataset_id'],'rows':entry['row_count'],'features':len(entry['feature_columns']),
        'gates':{'G1_feature_engineering':'VERIFIED' if all('ENGINEERING_VALID' in r['classifications'] for r in records if r.get('dataset_id')==entry['dataset_id']) else 'UNKNOWN',
          'G2_source_lineage':'VERIFIED' if entry.get('matrix_sha256') else 'UNKNOWN',
          'G3_historical_PIT_availability':'UNKNOWN','G4_data_use_authorization_feature_engineering':'OWNER_ATTESTED' if auth.get('status')=='OWNER_ATTESTED' else 'UNKNOWN',
          'G4_data_use_authorization_predictive_modeling':'UNKNOWN','G5_target_construction':'NOT_AUTHORIZED_OR_EXECUTED',
          'G6_evaluation_interval_exposure':'UNKNOWN','G7_model_execution':'NOT_ELIGIBLE'},
        'source_availability_note':'Observation timestamps are present; historical first-available/release/bar-close timing is not verified.'})
    write_json(ROOT/'research/benchmarks/phase71/feature_selection.json',selection)
    write_json(ROOT/'research/benchmarks/phase71/eligibility_matrix.json',elig)
    readiness={'schema_version':1,'phase':71,'as_of_utc':STAMP,'scope':'benchmark preparation, not predictive evaluation',
      'gaps':[{'gate':'Historical PIT validity','status':'UNVERIFIED','evidence':'Source artifacts lack authenticated historical release/availability clocks.'},
       {'gate':'Usage authorization for predictive operations','status':'UNVERIFIED','evidence':'Existing owner attestation covers academic feature engineering; does not independently verify vendor rights or ML use.'},
       {'gate':'Target generation','status':'NOT_EXECUTED','evidence':'No target labels generated; no ML operation authorization established.'},
       {'gate':'Evaluation-set integrity','status':'UNVERIFIED','evidence':'Historical intervals have prior research exposure; no sealed untouched holdout is established.'},
       {'gate':'Model execution','status':'NOT_ELIGIBLE','evidence':'Prerequisite gates G3–G6 are not satisfied.'}],
      'gates_are_independent':True,'no_numeric_readiness_score':True}
    write_json(ROOT/'research/benchmarks/phase71/research_readiness.json',readiness)

    figures=[]
    # A. Eligibility matrix: empirical registry statuses plus explicit unknowns.
    ordered=records
    cols=['Engineering','Descriptive\nstatus','Historical\nPIT','Predictive-use\nauthorization','Evaluation\neligibility']
    vals=[]; labels=[]
    # categorical: 0 unknown, 1 pass/retained descriptive, 2 not eligible/blocked; status column is descriptive only
    for r in ordered:
      disp=r['recommended_descriptive_library_disposition']
      vals.append([1,1 if disp=='RETAIN' else (3 if disp=='RETAIN_WITH_WARNING' else 2),0,0,0])
      short_dataset={'public.market_prices':'market','public.macro_indicators':'macro','public.cot_positioning':'COT'}[r['dataset_id']]
      labels.append(f"{r['feature_id']}  ·  {r['feature_family']}  ·  {short_dataset}")
    fig,ax=plt.subplots(figsize=(11,7.6)); ax.imshow(vals,aspect='auto',cmap=ListedColormap(['#d8dee9','#238b70','#b45353','#d59b26']),vmin=0,vmax=3)
    ax.set_xticks(range(len(cols)),cols); ax.set_yticks(range(len(labels)),labels,fontsize=7.5); ax.tick_params(length=0)
    ax.set_title('Feature eligibility matrix'); ax.set_xlabel('Gate status (unknown is not a pass)')
    for i,row in enumerate(vals):
      for j,v in enumerate(row): ax.text(j,i,{0:'UNKNOWN',1:('VALID' if j==0 else 'RETAIN'),2:('DEPRIORITIZED' if j==1 else 'NOT ELIGIBLE'),3:'WARNING'}[v],ha='center',va='center',fontsize=6.4,color='#111827')
    ax.text(0,-1.5,'Engineering validity is based on Phase 69 registry evidence. All features remain HISTORICAL_DESCRIPTIVE_ONLY.',transform=ax.transData,fontsize=8)
    fig.tight_layout(); figures.append(('feature_eligibility_matrix',save(fig,'feature_eligibility_matrix'),'EMPIRICAL',len(records),'Curated feature engineering and descriptive disposition; PIT and ML gates remain unknown.'))

    # B. dataset coverage/missingness, directly from verified matrix manifest
    entries=manifest['matrices']; rows=list(entries)
    fig,axs=plt.subplots(1,2,figsize=(10,4.7)); names=['Market prices','Macro indicators','COT positioning']; counts=[entries[k]['row_count'] for k in rows]
    axs[0].bar(names,counts,color=['#326a8c','#4d9078','#b58b52']); axs[0].set_ylabel('Rows (observations)'); axs[0].set_title('Matrix sample sizes')
    fcounts=[len(entries[k]['feature_columns']) for k in rows]; missing=[sum(entries[k]['missing_values'].values())/(entries[k]['row_count']*len(entries[k]['feature_columns']))*100 for k in rows]; axs[1].bar(names,missing,color=['#326a8c','#4d9078','#b58b52']); axs[1].set_ylabel('Missing feature cells (%)'); axs[1].set_title('Feature missingness')
    for i,v in enumerate(missing): axs[1].text(i,v+.15,f'{v:.2f}%',ha='center',fontsize=8)
    for ax in axs:
      ax.tick_params(axis='x',rotation=18); ax.grid(axis='y',alpha=.2)
    total=sum(counts); fig.suptitle(f'Dataset coverage & missingness · {total:,} rows across one read-only snapshot',y=1.02)
    fig.text(.5,-.01,'Missing feature counts are preserved in source matrix manifests; rows are never imputed in the export.',ha='center',fontsize=8)
    fig.tight_layout(); figures.append(('dataset_coverage_missingness',save(fig,'dataset_coverage_missingness'),'EMPIRICAL',total,'Row/feature counts from verified matrix bundle. Missingness remains represented in source matrices.'))

    # C. Curated dispositions
    disp_order=['RETAIN','RETAIN_WITH_WARNING','DEPRIORITIZE_AS_REDUNDANT']; counts=[sum(1 for d in dispositions.values() if d==s) for s in disp_order]
    fig,ax=plt.subplots(figsize=(9,5)); y=np.arange(len(records)); colors={'RETAIN':'#238b70','RETAIN_WITH_WARNING':'#d59b26','DEPRIORITIZE_AS_REDUNDANT':'#b45353'}
    ax.barh(y,[1]*len(records),color=[colors[dispositions[r['feature_id']]] for r in records]); ax.set_yticks(y,[f"{r['feature_id']}  ·  {families[r['feature_id']]}" for r in records],fontsize=7.4); ax.invert_yaxis(); ax.set_xticks([]); ax.set_xlim(0,1.4)
    for i,r in enumerate(records): ax.text(1.03,i,dispositions[r['feature_id']],va='center',fontsize=7)
    ax.set_title(f"Curated descriptive feature selection\n{counts[0]} RETAIN · {counts[1]} RETAIN_WITH_WARNING · {counts[2]} DEPRIORITIZE_AS_REDUNDANT",fontsize=11,pad=12)
    fig.text(.5,.01,'Quality disposition is descriptive library curation, not predictive feature importance.',ha='center',fontsize=8); fig.tight_layout(rect=(0,.04,1,1))
    figures.append(('curated_feature_selection',save(fig,'curated_feature_selection'),'EMPIRICAL',len(records),'Feature quality dispositions from Phase 69; no predictive selection performed.'))

    # D. Protocol diagram only, stylized intervals are not dated/eligible
    fig,ax=plt.subplots(figsize=(10,3.5)); ax.set_xlim(0,100); ax.set_ylim(-.6,2.5); ax.axis('off')
    ax.set_title('Chronological evaluation protocol · illustrative, not executed',loc='left')
    segs=[(0,48,'Train','#326a8c'),(48,53,'Purge /\nembargo','#d59b26'),(53,70,'Validation','#4d9078'),(70,75,'Purge /\nembargo','#d59b26'),(75,95,'Test','#6c6fa8')]
    for x0,x1,label,c in segs:
      ax.barh(1,x1-x0,left=x0,height=.55,color=c); ax.text((x0+x1)/2,1,label,ha='center',va='center',color='white',fontsize=8)
    ax.annotate('Feature availability cutoff',xy=(47,1.35),xytext=(37,2.1),arrowprops={'arrowstyle':'->','color':'#344054'},ha='center',fontsize=8)
    ax.text(50,.35,'Intervals and boundaries are schematic; purge/embargo length must match target horizon and overlap.',ha='center',fontsize=8)
    ax.text(50,-.15,'No dates, holdout status, or eligibility are asserted. Train-only preprocessing; all fitting inside each training fold.',ha='center',fontsize=8)
    figures.append(('chronological_evaluation_protocol',save(fig,'chronological_evaluation_protocol'),'PROTOCOL',None,'Illustrative chronological split with availability cutoff; not an empirical split or sealed holdout.'))

    # E. readiness gap statuses
    items=readiness['gaps']; fig,ax=plt.subplots(figsize=(9,4.6)); y=np.arange(len(items)); c={'UNVERIFIED':'#d59b26','NOT_EXECUTED':'#8b95a5','NOT_ELIGIBLE':'#b45353'}
    ax.barh(y,[1]*len(items),color=[c[x['status']] for x in items]); ax.set_yticks(y,[x['gate'] for x in items]); ax.invert_yaxis(); ax.set_xlim(0,1.5); ax.set_xticks([])
    for i,x in enumerate(items): ax.text(1.04,i,x['status'],va='center',fontsize=8)
    ax.set_title('Research readiness gaps'); fig.text(.5,.02,'Status labels summarize evidence gaps; no numerical readiness score is assigned.',ha='center',fontsize=8); fig.tight_layout(rect=(0,.04,1,1))
    figures.append(('research_readiness_gaps',save(fig,'research_readiness_gaps'),'EMPIRICAL',None,'Evidence-backed gate status derived from source availability and authorization records.'))

    # F. redundancy diagnostic reused from Phase 70
    pair=[]
    for group in diag['within_instrument_pairwise_spearman']:
      pa=next((p for p in group['pairs'] if p['feature_a'].split('@')[0]=='parkinson_volatility_20' and p['feature_b'].split('@')[0]=='garman_klass_volatility_20'),None)
      if pa: pair.append((group['instrument'],pa['spearman_rho'],pa['pairwise_valid_n']))
    fig,ax=plt.subplots(figsize=(8.5,4.5)); xx=np.arange(len(pair)); rho=[x[1] for x in pair]
    ax.bar(xx,rho,color='#567c9f'); ax.set_ylim(0,1.05); ax.set_ylabel('Spearman ρ'); ax.set_xticks(xx,[x[0] for x in pair],rotation=15); ax.set_title('Parkinson vs Garman–Klass · descriptive rank correlation')
    for i,(ins,r,n) in enumerate(pair): ax.text(i,r+.015,f'{r:.3f}\nn={n:,}',ha='center',fontsize=8)
    ax.axhline(.98,color='#b45353',ls='--',lw=1,label='Phase 69 redundancy threshold |ρ| = 0.98'); ax.legend(frameon=False,fontsize=8); ax.grid(axis='y',alpha=.2)
    fig.text(.5,.01,'Five market instruments; descriptive redundancy signal only. No predictive selection or equivalence claim.',ha='center',fontsize=8); fig.tight_layout(rect=(0,.04,1,1))
    figures.append(('feature_redundancy_overview',save(fig,'feature_redundancy_overview'),'EMPIRICAL',sum(x[2] for x in pair),'Phase 70 within-instrument pairwise Spearman diagnostics; counts are pairwise valid samples.'))

    rev=subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,text=True,capture_output=True,check=True).stdout.strip()
    manifest_out={'schema_version':1,'phase':'71','generated_at_utc':STAMP,'code_revision':rev,
      'generator_path':str(Path(__file__).relative_to(ROOT)),'generator_sha256':sha(Path(__file__)),
      'source_artifacts':[{'path':p,'sha256':h} for p,h in source_hashes.items()],
      'figures':[],'reproduction':'python research/benchmarks/phase71/generate_figures.py',
      'limitations':['Current figure bytes include renderer metadata and may differ by environment.','PIT validity and predictive evaluation eligibility are not established.']}
    for name,paths,typ,n,interp in figures:
      manifest_out['figures'].append({'figure_id':'PHASE71-'+name.upper(),'figure_name':name,'files':[{'path':str(p.relative_to(ROOT)),'sha256':sha(p),'dpi':300 if p.suffix=='.png' else None} for p in paths],
       'generated_at_utc':STAMP,'research_phase':71,'source_artifacts':list(source_hashes),'source_artifact_hashes':source_hashes,'dataset_instrument_scope':['market_prices','macro_indicators','cot_positioning'] if n is not None else [],
       'generation_configuration':{'matplotlib_backend':'Agg','svg_fonttype':'none','figure_type':typ,'date_prefix_utc':DATE,'output_directory':'reports/figures/phase71','dataset_labels':['market','macro','COT'] if name=='feature_eligibility_matrix' else []},'figure_type':typ,'sample_size':n,'code_revision':rev,'interpretation':interp,
       'limitations':['Empirical means descriptive source artifact summary only.' if typ=='EMPIRICAL' else 'Schematic proposal; no empirical interval or model result.']})
    write_json(FIGURE_MANIFEST,manifest_out)
    # one grouped benchmark reproducibility manifest records all source inputs and rendered outputs
    write_reproducibility_manifest(source_hashes, rev)

if __name__=='__main__': main()
