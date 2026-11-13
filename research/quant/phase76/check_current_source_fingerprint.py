import json
import pandas as pd
from sqlalchemy import text
from quant.data.warehouse import get_engine
from quant.eda.features.dataset_catalog import build_multi_dataset_feature_registry
from quant.eda.features.contracts import _frame_digest
from pathlib import Path
root=Path.cwd(); manifest=json.loads((root/'research/features/matrices/2026-11-13_snapshot_783/manifest.json').read_text())
expected=manifest['matrices']['market_prices']['source_fingerprint']
registry=build_multi_dataset_feature_registry(); required=sorted(set(c for d in registry.values() if d.dataset_id=='public.market_prices' for c in d.source_columns))
with get_engine().connect() as c:
 c.exec_driver_sql('BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY')
 ro=c.execute(text("SELECT current_setting('transaction_read_only')")).scalar_one()
 q='SELECT '+', '.join('"'+x+'"' for x in required)+' FROM public.market_prices ORDER BY symbol, trade_date'
 df=pd.read_sql(text(q),c)
 snap=c.execute(text('SELECT txid_current_snapshot()::text')).scalar_one()
 c.rollback()
actual=_frame_digest(df.loc[:,required])
print(json.dumps({'read_only':ro,'rows':len(df),'snapshot_id_current':snap,'snapshot_id_phase75':manifest.get('database_snapshot_id'),'expected_source_fingerprint':expected,'current_source_fingerprint':actual,'fingerprint_match':expected==actual,'columns':required}))
