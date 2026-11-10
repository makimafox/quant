# Phase 36 — ML Integration Acceptance

**Decision: `ML_RESEARCH_INTEGRATION_BLOCKED`.** The Phase 35 infrastructure passed its existing regression suite, but Phase 36's required end-to-end causal, execution reliability, and independent-review gates were not demonstrated. This is a lack-of-evidence decision, not evidence of historical-data corruption.

**Independent statuses:** `EMPIRICAL_EXECUTION_AUTHORIZED=false`; `PROSPECTIVE_READY=false`; `MODEL_SUPERIORITY_ESTABLISHED=false`. Phase 34 remains `NO_DISTINCT_MODEL_HYPOTHESIS_SUPPORTED`.

## Scope and provenance

This continuation used only local repository files and isolated synthetic software tests. No PostgreSQL connection/query, market rows/labels, provider, Airflow, protected holdout, or production/legacy ledger access occurred. Historical Phases 15–35 were not edited. HEAD remained `9e5454c07abad349c7e9669c8c08474fc9e5a970`. The repository already had a broadly dirty worktree; it was not cleaned or reset. Phase 36 changes are uncommitted and limited to the Phase 35 registry/aggregate behavior, the Phase 35 test file, and this phase's report/evidence/checkpoint.

Acceptance matrix was drafted before tests in `reports/figures/2026-11-09_21-09-19_phase36_ml_integration_acceptance/acceptance_matrix.json`. It records individual scenarios; unexecuted scenarios remain so. Source hashes and runtime metadata are in `source_code_provenance.json`.

## Architecture inspected and narrow changes

The reused implementation is under `src/quant/eda/experiments/`:

- `contracts.py` provides versioned dataclasses and canonical JSON/SHA-256 plan identity. It does not deeply freeze nested dictionaries.
- `registry.py` provides a filesystem registry and append-only hash-chained state events. In this continuation it gained `ARCHIVED`, post-run review, review-rejection lockout, and plan listing. Archive requires the stored archive hash to equal the post-run review hash, but neither registry API verifies that caller-supplied review hash against the run directory manifest. Local actor strings remain attribution, not authenticated identity.
- `synthetic.py::replay_synthetic_fixture` validates already-supplied synthetic target/forecast rows and scores them. It writes directly to the final run directory; no attempt ID or restart recovery is implemented.
- `causal.py` contains standalone synthetic snapshot validation and feature/target construction, but it is not invoked by the registry execution path. Therefore it does not establish an end-to-end causal run or bind its trace to the resulting manifest.
- `replay_audit.py` compares keyed rows. `legacy_index.py` is metadata-only.

A focused archive test now rejects a mismatching archive digest, accepts the matching reviewed digest, and rejects duplicate archive. A focused archive test now rejects a mismatching archive digest, accepts the matching reviewed digest, and rejects duplicate archive. The aggregate helper in `registry.py` was narrowed to admit only completed `SYNTHETIC_SOFTWARE_VALIDATION` records with `SYNTHETIC_VERIFIED`, a passing manifest verification, a passing independent review, metrics, and no quarantine/placeholder flag. This change was exercised by the updated quarantine-filter test in `tests/eda/test_phase35_experiments.py`.

## Verification results

- Focused: `PYTHONPATH=src .venv/bin/python -m pytest -q tests/eda/test_phase35_experiments.py` — **30 passed, 7 subtests passed**, 0 failed.
- Full repository: `PYTHONPATH=src .venv/bin/python -m pytest -q` — **602 passed, 18 skipped, 41 warnings, 76 subtests passed** in 58.41 seconds. The 18 skips are pre-existing clean-pipeline contract tests gated on source-use rights. After pytest exited successfully, a `py4j` destructor emitted a logging `ValueError`; pytest's exit status was 0.
- `.venv/bin/python -m compileall -q src/quant/eda/experiments` — passed.
- `git diff --check` — passed.
- EDA and model CLI `--help` smoke checks — passed.

These results establish regression compatibility, not Phase 36 acceptance. No Phase 36 end-to-end causal run, fault injection/recovery matrix, paired numerical replay, or independent recalculation of a final fixture was executed.

## Acceptance and independent review

The machine-readable matrix and individual artifacts in the run bundle distinguish executed regression evidence from unexecuted Phase 36 scenarios. In particular:

- `causal_boundary_and_mutation_tests.json`: `NOT_EXECUTED_END_TO_END`; no mutation matrix or registry-linked causal trace.
- `synthetic_execution_replay.json`: Phase 35 existing path only; no Phase 36 integrated execution.
- `fault_injection_results.json`: `NOT_EXECUTED`; crash, restart, concurrent state updates, and recovery unverified.
- `quarantine_governance_audit.json`: filter was tightened and covered by a test; historical Phase 29 inventory and full chain-of-custody checks were not repeated.
- `independent_review.json`: records reviewer verdict `FAIL` due to missing causal integration, end-to-end replay, reliability scenarios, and archive-manifest verification. The reviewer rechecked all nine final bundle hashes and found no missing or unlisted files. This verifies artifact integrity only; no row-level numerical recomputation occurred.

All listed files in `run_manifest.json` are hash/size verified. A matching hash confirms byte identity, not mathematical correctness or independent certification.

## Highest-impact next actions

1. Integrate the synthetic causal validator and builder into the actual approved registry run lifecycle; bind raw fixture, feature/target trace, run/attempt IDs, keyed scores, review, and verified manifest.
2. Add and run isolated crash/restart, retry/concurrency, archive-manifest binding, and quarantine promotion tests. Preserve exact failure artifacts and do not create validated-looking metric outputs on failure.
3. Have a separate reviewer independently recompute every row of a preserved tiny synthetic fixture, verify summaries and manifests, and challenge the executed failure scenarios before changing the blocked status.

## Evidence bundle

`reports/figures/2026-11-09_21-09-19_phase36_ml_integration_acceptance/` contains the acceptance matrix, contract/registry audit, causal test status, replay status, fault-injection status, quarantine audit, reviewer status, test summary, source provenance, and hash/size manifest. Its artifacts are software-process evidence only; they establish no empirical model performance, real-data causal validity, production readiness, or prospective forecasting capability.
