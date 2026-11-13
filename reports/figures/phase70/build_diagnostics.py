"""Build descriptive Phase 70 diagnostics from immutable Phase 69 matrix CSVs."""
from __future__ import annotations
import csv, hashlib, json, math, statistics
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SNAP = ROOT / 'research/features/matrices/2026-11-13_snapshot_783'
OUT = Path(__file__).resolve().parent / 'diagnostics.json'

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def read(name):
    with (SNAP/name).open(newline='') as f: return list(csv.DictReader(f))
def num(x):
    try:
        n=float(x)
        return n if math.isfinite(n) else None
    except (TypeError,ValueError): return None
def ranks(x):
    order=sorted(range(len(x)),key=x.__getitem__); out=[0.0]*len(x); i=0
    while i<len(order):
        j=i+1
        while j<len(order) and x[order[j]]==x[order[i]]: j+=1
        rank=(i+j-1)/2+1
        for q in order[i:j]: out[q]=rank
        i=j
    return out
def corr(x,y):
    n=len(x)
    if n<2:return None
    mx=sum(x)/n; my=sum(y)/n
    a=sum((u-mx)**2 for u in x); b=sum((v-my)**2 for v in y)
    if a<=0 or b<=0:return None
    return sum((u-mx)*(v-my) for u,v in zip(x,y))/math.sqrt(a*b)
def spearman(x,y): return corr(ranks(x),ranks(y))
def mean(x): return sum(x)/len(x) if x else None
def sd(x): return statistics.stdev(x) if len(x)>1 else None
def half_stats(rows,col):
    vals=[num(r[col]) for r in rows]; mid=len(vals)//2
    halves=[v for v in vals[:mid] if v is not None],[v for v in vals[mid:] if v is not None]
    a,b=halves; pooled=math.sqrt(((len(a)-1)*(sd(a) or 0)**2+(len(b)-1)*(sd(b) or 0)**2)/(len(a)+len(b)-2)) if len(a)+len(b)>2 else None
    return {'first_valid_n':len(a),'second_valid_n':len(b),'missing_n':sum(v is None for v in vals),'first_mean':mean(a),'second_mean':mean(b),'standardized_mean_difference':(mean(b)-mean(a))/pooled if pooled else None}
def rolling(rows,col,width=60):
    result=[]
    for start in range(0,len(rows),width):
        chunk=rows[start:start+width]; vals=[num(r[col]) for r in chunk]; good=[v for v in vals if v is not None]
        result.append({'start':chunk[0]['observation_timestamp'],'end':chunk[-1]['observation_timestamp'],'n_rows':len(chunk),'valid_n':len(good),'missing_n':len(chunk)-len(good),'median':statistics.median(good) if good else None,'sample_sd':sd(good)})
    return result

def main():
    manifest=json.loads((SNAP/'manifest.json').read_text())
    reg=json.loads((ROOT/'research/features/quality/feature_quality_registry.json').read_text())
    inputs={}
    names={'market_prices':'market_prices.csv','macro_indicators':'macro_indicators.csv','cot_positioning':'cot_positioning.csv'}
    tables={}
    for key,name in names.items():
        p=SNAP/name; tables[key]=read(name)
        expected=manifest['matrix_files'][key]['sha256']
        actual=sha(p)
        expected_rows=manifest['matrix_files'][key]['rows']
        if actual != expected:
            raise ValueError(f'{name} raw SHA-256 does not match the snapshot manifest')
        if len(tables[key]) != expected_rows:
            raise ValueError(f'{name} row count does not match the snapshot manifest')
        inputs[name]={'sha256':actual,'manifest_csv_sha256':expected,'manifest_matrix_sha256':manifest['matrices'][key]['matrix_sha256'],'manifest_row_count':expected_rows,'actual_row_count':len(tables[key]),'verified':True,'manifest_hash_semantics':'matrix content digest differs from the raw CSV byte hash'}
    # Verify core registry file digest against snapshot manifest.
    reg_path=SNAP/'feature_registry.json'
    inputs['feature_registry.json']={'sha256':sha(reg_path),'manifest_sha256':manifest['feature_registry_sha256'],'verified':sha(reg_path)==manifest['feature_registry_sha256']}
    market=tables['market_prices']; macro=tables['macro_indicators']
    vol_a='parkinson_volatility_20@1.0.0'; vol_b='garman_klass_volatility_20@1.0.0'
    volatility=[]
    by={}
    for r in market: by.setdefault(r['instrument_id'],[]).append(r)
    for instrument,rows in sorted(by.items()):
        pairs=[(num(r[vol_a]),num(r[vol_b])) for r in rows if num(r[vol_a]) is not None and num(r[vol_b]) is not None]
        x=[p[0] for p in pairs]; y=[p[1] for p in pairs]
        volatility.append({'instrument':instrument,'valid_pair_n':len(pairs),'missing_pair_n':len(rows)-len(pairs),'pearson_r':corr(x,y),'spearman_rho':spearman(x,y) if len(x)>1 else None,'parkinson_unit':'unspecified volatility scale in source registry','garman_klass_unit':'unspecified volatility scale in source registry','identity_line_interpretation':'omitted: registry units are unspecified, so comparability cannot be asserted'})
    cpi=[r for r in macro if r['instrument_id']=='CPIAUCSL']
    cpi.sort(key=lambda r:r['observation_timestamp'])
    cpi_feature='macro_change_directional_balance_20@1.0.0'
    cpi_shift=half_stats(cpi,cpi_feature)
    cpi_shift.update({'instrument':'CPIAUCSL','feature':cpi_feature,'rows':len(cpi),'first_timestamp':cpi[0]['observation_timestamp'] if cpi else None,'last_timestamp':cpi[-1]['observation_timestamp'] if cpi else None,'split':'chronological equal-row halves; middle boundary follows floor(n/2)','first_half_start':cpi[0]['observation_timestamp'] if cpi else None,'first_half_end':cpi[len(cpi)//2-1]['observation_timestamp'] if len(cpi)>1 else None,'second_half_start':cpi[len(cpi)//2]['observation_timestamp'] if len(cpi)>1 else None,'second_half_end':cpi[-1]['observation_timestamp'] if cpi else None,'interpretation':'descriptive comparison only; no prespecified instability threshold or PIT claim'})
    temporal=[]
    for key,rows in [('market_prices',market),('macro_indicators',macro),('cot_positioning',tables['cot_positioning'])]:
        groups={}
        for r in rows: groups.setdefault(r['instrument_id'],[]).append(r)
        for instrument,rs in sorted(groups.items()):
            rs.sort(key=lambda r:r['observation_timestamp'])
            feature_cols=[c for c in rs[0] if c.endswith('@1.0.0')]
            for col in feature_cols:
                temporal.append({'dataset':key,'instrument':instrument,'feature':col,'row_count':len(rs),'overall_valid_n':sum(num(r[col]) is not None for r in rs),'rolling_window_rows':60,'rolling':rolling(rs,col)})
    # Pairwise Spearman matrices restricted to each instrument; correlations undefined are null.
    pairwise=[]
    for key, rows in [('market_prices',market),('macro_indicators',macro),('cot_positioning',tables['cot_positioning'])]:
        groups={}
        for r in rows: groups.setdefault(r['instrument_id'],[]).append(r)
        for inst,rs in sorted(groups.items()):
            cols=[c for c in rs[0] if c.endswith('@1.0.0')]
            entries=[]
            for i,a in enumerate(cols):
                for b in cols[i:]:
                    xy=[(num(r[a]),num(r[b])) for r in rs if num(r[a]) is not None and num(r[b]) is not None]
                    entries.append({'feature_a':a,'feature_b':b,'pairwise_valid_n':len(xy),'spearman_rho':spearman([v[0] for v in xy],[v[1] for v in xy]) if len(xy)>1 else None})
            pairwise.append({'dataset':key,'instrument':inst,'features':cols,'pairs':entries})
    quality_counts={}
    families={}
    for f in reg['features']:
        disp=f.get('recommended_descriptive_library_disposition','UNKNOWN'); quality_counts[disp]=quality_counts.get(disp,0)+1
        families.setdefault(f.get('feature_family','unspecified'),{}).setdefault(f.get('source_dataset','unspecified'),0)
        families[f.get('feature_family','unspecified')][f.get('source_dataset','unspecified')]+=1
    script_hash=sha(Path(__file__))
    data={'phase':'70','source_snapshot':'2026-11-13_snapshot_783','snapshot_id':manifest.get('database_snapshot_id'),'availability_status':'HISTORICAL_DESCRIPTIVE_ONLY','generated_at_utc':datetime.now(timezone.utc).isoformat(),'code_revision':{'git_head':__import__('subprocess').run(['git','rev-parse','HEAD'],cwd=ROOT,text=True,capture_output=True).stdout.strip() or None,'working_tree_state':'uncommitted_phase70_changes','builder_sha256':script_hash},'inputs':inputs,'matrix_integrity':{'manifest_row_counts_match':all(v['manifest_row_count']==v['actual_row_count'] for k,v in inputs.items() if k.endswith('.csv')),'csv_hashes_match_manifest':all(v['verified'] for k,v in inputs.items() if k.endswith('.csv')),'registry_hash_matches_manifest':inputs['feature_registry.json']['verified'],'note':'Per-matrix manifest matrix digests are recorded, alongside independent CSV byte hashes. The manifest digest is not the raw CSV hash.'},'volatility_comparison':volatility,'cpiaucsl_distribution_shift':cpi_shift,'temporal_stability':{'method':'chronologically sorted fixed 60-row descriptive windows; median, sample SD, valid and missing counts; no forward-looking feature recomputation','features':temporal},'within_instrument_pairwise_spearman':pairwise,'feature_quality_overview':{'disposition_counts':quality_counts,'family_dataset_counts':families},'limitations':['Availability clocks are unverified; no cross-source PIT joins or prediction-time claims.','Feature units are unspecified in the snapshot registry, so volatility identity-line interpretation is withheld.','Equal-row halves and 60-row windows are descriptive and do not establish stationarity.','Correlation is descriptive redundancy evidence only, not causality or predictive equivalence.']}
    OUT.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    print(OUT, 'bytes=',OUT.stat().st_size, 'matrix_rows=',{k:len(v) for k,v in tables.items()})
if __name__=='__main__': main()
