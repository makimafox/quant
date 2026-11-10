# Phase 29.1 audit commands and reproducibility limits

Run these only from the repository root. This bundle performs no PostgreSQL, provider, SQLite, model-fit, forecast, target-construction, or bootstrap operation.

## Frozen input identity check

```sh
python - <<'PY'
import hashlib, json
from pathlib import Path
root = Path('.')
p = root / 'reports/figures/2026-11-09_10-36-00_phase28_2_gspc_variance_execution/run_manifest.json'
m = json.loads(p.read_text())
canonical = json.dumps({k:v for k,v in m.items() if k != 'manifest_sha256'}, sort_keys=True, separators=(',', ':')).encode()
assert hashlib.sha256(canonical).hexdigest() == m['manifest_sha256']
for item in m['files']:
    f = root / item['path']
    b = f.read_bytes()
    assert len(b) == item['bytes'] and hashlib.sha256(b).hexdigest() == item['sha256']
print(f"verified {len(m['files'])} entries")
PY
```

This checks byte identity only; it cannot prove the original producer was correct or reproduce the historical live source snapshot.

## Synthetic audit-tool tests

```sh
cd reports/figures/2026-11-09_12-42-54_phase29_1_qlike_provenance_audit
python test_reconcile_saved_rows.py
python -m compileall -q reconcile_saved_rows.py reconcile_saved_rows_executed.py test_reconcile_saved_rows.py
```

The test suite uses synthetic fixtures only. It covers the frozen and alternate QLIKE expressions, zero targets and forecast floor, invalid support, float32 precision drift, decimal serialization, wrong-target sensitivity, row shuffle, duplicate/missing/horizon/fold/origin key errors, date/timezone coercion, units/model identity, corrupt/truncated hashes, and an injected crash during atomic staged output publication.

## Saved-row replay (already executed; do not repeat within this Phase 29.1 scope)

```sh
python reports/figures/2026-11-09_12-42-54_phase29_1_qlike_provenance_audit/reconcile_saved_rows_executed.py
```

The exact executed script bytes are preserved as `reconcile_saved_rows_executed.py` (SHA-256 recorded in `code_environment_provenance.json`). It validates the Phase28.2 manifest and exact paired-CSV hash before reading the CSV, joins by `(horizon, outer_fold, origin_date, target_end_date)`, and inlines the frozen NumPy formula without importing the scorer or Phase29 replayer. It would read all saved forecast/target/score rows and write a new summary; it must not be rerun in this audit because the two-pass ceiling has been reached. The current reusable helper source `reconcile_saved_rows.py` includes later synthetic-tested utilities; it is not the exact executed source snapshot.

The first Python `math.log` attempt completed the row loop but exited on `min(empty_mismatch_list)` before it persisted metrics. Its exact tool exception is transcribed as an incomplete execution in the reconciliation summary; it is not used to certify a result. No further row pass is permitted here.

## Independent verification

The independent reviewer checks current artifact hashes, source control flow, and recorded metrics without opening paired row values. Because the reviewer did not independently recompute every row and the earlier Phase29 exception lacks its exact max/key/runtime log, the result remains `AUDIT_TRAIL_UNCERTIFIED`. Resolving that gap requires a separate authorization for one reviewer-led, fail-closed keyed replay or retrieval of a contemporaneous Phase29 execution log.
