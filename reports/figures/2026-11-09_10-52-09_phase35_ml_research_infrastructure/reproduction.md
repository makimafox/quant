# Phase35 fixture reproduction

From repository root:

```sh
PYTHONPATH=src python - <<'PY'
from pathlib import Path
from quant.eda.experiments.examples import run_synthetic_example
result = run_synthetic_example(Path("/tmp/quant-phase35-fixture"))
print(result["plan_sha256"])
print(result["run"]["verification"])
print(result["ridge_fit_demo"]["fit_calls"])
PY
PYTHONPATH=src python -m pytest -q tests/eda/test_phase35_experiments.py
```

The example creates a content-addressed local plan registry, synthetic review and approval events, three supplied forecast rows with keyed QLIKE replay, and a separate deterministic 40-row synthetic Ridge fit smoke fixture using the existing fold-local helper. The demo identities are harness-only and do not authorize owner or empirical execution. The fit fixture is not an experiment finding.

Run outputs include plan/fixture, row scores, summary, typed `ExperimentRun`, source-code digests, runtime/package versions, event trail, and SHA-256 manifest. A test independently applies `log(prediction) + target / prediction`; hash matching alone is not mathematical certification.
