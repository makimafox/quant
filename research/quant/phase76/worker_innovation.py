"""Reproducible Phase 76 descriptive feature-change analysis."""
import hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'research/features/matrices/2026-11-13_snapshot_783'
OUT = ROOT / 'research/quant/phase76/feature_innovation.json'
FILES = {'market_prices':'market_prices.csv','macro_indicators':'macro_indicators.csv','cot_positioning':'cot_positioning.csv'}

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def acf(x, lag):
    x=np.asarray(x,dtype=float)
    if lag<1 or len(x)<=lag: return None, max(0,len(x)-lag)
    a,b=x[:-lag],x[lag:]; m=np.isfinite(a)&np.isfinite(b); n=int(m.sum())
    if n<3 or np.std(a[m])==0 or np.std(b[m])==0: return None,n
    return float(np.corrcoef(a[m],b[m])[0,1]),n

def main():
    phase75=json.loads((ROOT/'research/quant/phase75/reproducibility_manifest.json').read_text())
    res={'phase':76,'scope':'Existing owner-attested internal feature matrices only; descriptive; no warehouse access or writes.', 'phase75_code_revision':phase75.get('code_revision'), 'phase75_expected_source_hashes':{}, 'source_hashes':{},'source_hash_validation':{},'transform_definitions':{},'series':{},'redundancy':{},'limitations':[]}
    per_dataset={}
    for ds,file in FILES.items():
        p=BASE/file; res['source_hashes'][str(p.relative_to(ROOT))]=sha(p)
        rel=str(p.relative_to(ROOT)); expected=phase75['inputs_sha256'].get(rel)
        res['phase75_expected_source_hashes'][rel]=expected
        res['source_hash_validation'][rel]={'matches_phase75_manifest':expected==res['source_hashes'][rel]}
        if expected != res['source_hashes'][rel]: raise RuntimeError(f'Phase75 source hash mismatch: {rel}')
        df=pd.read_csv(p)
        df['observation_timestamp']=pd.to_datetime(df['observation_timestamp'])
        idc='instrument_id'; fcols=[c for c in df if c.endswith('@1.0.0')]
        ds_rows=[]; trans_by_feature={}
        for inst,g in df.sort_values([idc,'observation_timestamp']).groupby(idc,sort=True):
            g=g.reset_index(drop=True)
            for col in fcols:
                x=pd.to_numeric(g[col],errors='coerce').to_numpy(float)
                # preserve source row positions and only difference adjacent finite observations
                d=np.full(x.shape,np.nan); m=np.isfinite(x[1:])&np.isfinite(x[:-1]); d[1:][m]=x[1:][m]-x[:-1][m]
                med=float(np.nanmedian(np.abs(x))) if np.isfinite(x).any() else 0.0
                eps=max(1e-12, med*1e-8)
                rel=np.full(x.shape,np.nan); mr=m&(np.abs(x[:-1])>eps); rel[1:][mr]=(x[1:][mr]-x[:-1][mr])/np.abs(x[:-1][mr])
                lagset=[1,5,20]
                rec={'n_rows':len(x),'level_finite':int(np.isfinite(x).sum()),'difference_finite':int(np.isfinite(d).sum()),'relative_change_finite':int(np.isfinite(rel).sum()),'relative_denominator_epsilon':eps,'level_acf':{},'difference_acf':{},'relative_change_acf':{},'first_difference_level_correlation':None}
                for lag in lagset:
                    av,n=acf(x,lag); rec['level_acf'][str(lag)]={'r':av,'pair_count':n}
                    av,n=acf(d,lag); rec['difference_acf'][str(lag)]={'r':av,'pair_count':n}
                    av,n=acf(rel,lag); rec['relative_change_acf'][str(lag)]={'r':av,'pair_count':n}
                # corr between current level and adjacent change where both valid
                mm=np.isfinite(x)&np.isfinite(d)
                if mm.sum()>=3 and np.std(x[mm])>0 and np.std(d[mm])>0: rec['first_difference_level_correlation']=float(np.corrcoef(x[mm],d[mm])[0,1])
                # temporal halves; simple descriptive robustness not inferential
                split=len(x)//2
                rec['chronological_halves']={}
                for name,sl in [('first',slice(0,split)),('second',slice(split,None))]:
                    vals=x[sl]; rec['chronological_halves'][name]={'rows':len(vals),'finite':int(np.isfinite(vals).sum()),'acf1':acf(vals,1)[0]}
                res['series'].setdefault(ds,{}).setdefault(str(inst),{})
                res['series'][ds][str(inst)][col]=rec
                ds_rows.append((inst,col,x,d,rel))
                trans_by_feature.setdefault(col,[]).append((inst,x,d,rel))
        # per feature median within-instrument pairwise Spearman redundancy matrix for levels and differences
        def corr_matrix(kind):
            cols=sorted(trans_by_feature); matrix={}
            for i,a in enumerate(cols):
                matrix[a]={}
                for b in cols:
                    rs=[]; ns=[]
                    for inst,x,da,ra in trans_by_feature[a]:
                        match=next((y,db,rb) for inst2,y,db,rb in trans_by_feature[b] if inst2==inst)
                        xx={'level':x,'difference':da,'relative_change':ra}[kind]; yy={'level':match[0],'difference':match[1],'relative_change':match[2]}[kind]
                        m=np.isfinite(xx)&np.isfinite(yy)
                        if m.sum()>=3:
                            # Spearman via ranks; constant guards
                            rx=pd.Series(xx[m]).rank().to_numpy(); ry=pd.Series(yy[m]).rank().to_numpy()
                            if np.std(rx)>0 and np.std(ry)>0: rs.append(float(np.corrcoef(rx,ry)[0,1])); ns.append(int(m.sum()))
                    matrix[a][b]={'median_within_instrument_spearman':float(np.median(rs)) if rs else None,'instrument_count':len(rs),'median_pair_count':int(np.median(ns)) if ns else 0}
            return matrix
        res['redundancy'][ds]={k:corr_matrix(k) for k in ['level','difference','relative_change']}
    res['transform_definitions']={
        'first_difference':'delta_f[t] = f[t] - f[t-1] only when both adjacent source-row feature values are finite; no filling or bridging.',
        'relative_change':'(f[t]-f[t-1])/abs(f[t-1]); only where adjacent values finite and abs(previous)>max(1e-12,1e-8*median(abs(level))). Undefined denominator cases remain NaN.',
        'acf':'Pearson correlation of finite pairs exactly lag k apart in original stored row positions; no compressing missing rows.',
        'redundancy':'Within-instrument/series pairwise Spearman correlations across distinct feature columns; median across instruments. For differences and relative changes, pair values require aligned adjacent finite values.'}
    res['limitations']=['Observed rows are HISTORICAL_DESCRIPTIVE_ONLY; no historical first-availability/PIT inference.', 'Feature transformations are descriptive representations, not predictive features or stochastic innovations.', 'Lag pair counts do not imply independent information; no confidence intervals are estimated here.', 'Chronological halves are sensitivity summaries, not significance tests.', 'Relative changes can be unstable near zero; threshold is deterministic and reported per series-feature.']
    res['analysis_script_sha256']=sha(Path(__file__))
    OUT.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
if __name__=='__main__': main()
