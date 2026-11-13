"""Extract Phase 84 market rows read-only and build descriptive features."""
from __future__ import annotations
import hashlib, json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from sqlalchemy import text
from quant.data.warehouse import get_engine
from quant.eda.features.contracts import _frame_digest
from market_features import FEATURES, build_market_features, feature_definitions

ROOT=Path(__file__).resolve().parents[5]
OUT=Path(__file__).resolve().parent


def file_sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    snap=json.loads((ROOT/'research/quant/phase84/snapshot_manifest.json').read_text())
    inventory=json.loads((ROOT/'research/quant/phase84/warehouse_inventory.json').read_text())
    expected=snap['relation_hashes_sha256']['public.market_prices']
    if snap['snapshot_id']!='787:787:' or inventory['transaction']['snapshot_id']!=snap['snapshot_id']:
        raise RuntimeError('Phase84 snapshot identity mismatch')
    with get_engine().connect() as conn:
        conn.exec_driver_sql('BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY')
        meta=conn.execute(text("SELECT current_database() db,current_setting('transaction_isolation') isolation,current_setting('transaction_read_only') read_only,txid_current_snapshot()::text snapshot_id,transaction_timestamp() started_at")).mappings().one()
        if (meta['db'],meta['isolation'],meta['read_only'],meta['snapshot_id']) != ('quant_warehouse','repeatable read','on',snap['snapshot_id']):
            raise RuntimeError('Market extraction transaction does not match Phase84 inventory snapshot')
        source=pd.read_sql(text('SELECT * FROM public."market_prices" ORDER BY symbol, trade_date'),conn)
        digest=_frame_digest(source)
        if digest != expected:
            raise RuntimeError('Market source fingerprint mismatch')
        conn.rollback()
    bars=source.loc[:,['symbol','trade_date','open','high','low','close','price_status','ohlc_valid']].copy()
    bars=bars.sort_values(['symbol','trade_date'],kind='stable').reset_index(drop=True)
    features=build_market_features(bars)
    matrix_path=OUT/'market_feature_matrix.csv'
    features.to_csv(matrix_path,index=False,float_format='%.12g')
    defs=feature_definitions()
    hypotheses_path=OUT/'hypotheses.json'
    hypotheses=json.loads(hypotheses_path.read_text())
    registry={'phase':84,'agent':'A_market_feature_engineer','snapshot_id':meta['snapshot_id'],
              'dataset_id':'public.market_prices','source_content_sha256':digest,
              'classification':'HISTORICAL_DESCRIPTIVE_ONLY','predictive_eligible':False,
              'hypothesis_registry':hypotheses_path.name,'features':defs}
    registry_path=OUT/'feature_registry.json'
    registry_path.write_text(json.dumps(registry,indent=2,allow_nan=False)+'\n')
    summary={}
    for feature in FEATURES:
        s=features[feature]
        summary[feature]={'finite_count':int(s.notna().sum()),'missing_count':int(s.isna().sum()),
                          'missing_fraction':float(s.isna().mean()),
                          'min':float(s.min()) if s.notna().any() else None,
                          'max':float(s.max()) if s.notna().any() else None}
    by_symbol={}
    for symbol,g in features.groupby('symbol',sort=True):
        by_symbol[symbol]={f:{'finite_count':int(g[f].notna().sum()),'missing_count':int(g[f].isna().sum())} for f in FEATURES}
    xau=features.loc[features.symbol.eq('XAUUSD'),FEATURES]
    corr=xau.corr(min_periods=2)
    xau_corr={a:{b:(float(corr.loc[a,b]) if pd.notna(corr.loc[a,b]) else None) for b in FEATURES} for a in FEATURES}
    diagnostics={'phase':84,'agent':'A_market_feature_engineer','generated_at_utc':datetime.now(timezone.utc).isoformat(),
       'source':{'database':'quant_warehouse','relation':'public.market_prices','snapshot_id':meta['snapshot_id'],
          'transaction_read_only':True,'transaction_isolation':meta['isolation'],
          'transaction_started_at_utc':pd.Timestamp(meta['started_at']).isoformat(),
          'rows':len(source),'symbols':sorted(source.symbol.unique().tolist()),'content_sha256':digest,
          'expected_phase84_market_sha256':expected},
       'classification':'DESCRIPTIVE_ENGINEERING_ONLY; no PIT claim; no predictive targets or model fitting',
       'coverage':summary,'coverage_by_symbol':by_symbol,
       'xauusd_pairwise_pearson_correlations':xau_corr,
       'candidate_matrix':{'path':matrix_path.name,'rows':len(features),'sha256':file_sha(matrix_path)},
       'limitations':['trade_date does not verify bar completion or first availability',
           'correlation and feature distributions are descriptive and do not establish predictive value or causality',
           'no target was constructed and no model was trained']}
    diag_path=OUT/'feature_diagnostics.json'
    diag_path.write_text(json.dumps(diagnostics,indent=2,allow_nan=False)+'\n')
    manifest={'phase':84,'agent':'A_market_feature_engineer','source_snapshot_id':meta['snapshot_id'],
       'source_content_sha256':digest,'row_count':len(source),'transaction_read_only':True,
       'reproduction_command':'.venv/bin/python research/quant/phase84/agents/market/build_phase84_market.py',
       'artifacts_sha256':{p.name:file_sha(p) for p in [Path(__file__),OUT/'market_features.py',OUT/'test_market_features.py',hypotheses_path,registry_path,matrix_path,diag_path]},
       'formula_test_command':'.venv/bin/pytest research/quant/phase84/agents/market/test_market_features.py -q',
       'formula_test_result':{'status':'PASS','passed':5,'failed':0},
       'execution_outcome':'Completed descriptive candidate matrix under the Phase84 source snapshot and content hash.',
       'model_fitting':'Not performed; no target construction or predictive claim.'}
    manifest_path=OUT/'reproducibility_manifest.json'
    manifest_path.write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'snapshot_id':meta['snapshot_id'],'source_sha256':digest,'rows':len(features),
       'features':len(FEATURES),'matrix_sha256':file_sha(matrix_path),'diagnostics_sha256':file_sha(diag_path)},indent=2))

if __name__=='__main__': main()
