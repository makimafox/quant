# Phase 36.1 — Integration Remediation and Acceptance Replay

**Decision: `ML_RESEARCH_INTEGRATION_ACCEPTED_SYNTHETIC_ONLY` (PASS_WITH_LIMITATIONS).** The approved raw-fixture path now fits one frozen Ridge configuration (`alpha=1.0`, `max_fits=1`) and records a fixed EWMA(0.94) baseline plus ten keyed paired deltas. A1 passes; archive promotion, crash/restart and process concurrency pass for the tested synthetic POSIX model, with same-UID race limitations on B2 and manual quarantine semantics on C1. D1 passes with limitations through an independently authored replay script. E1 passes with limitations: the archived positive lifecycle and required negative synthetic branches have executed and are preserved. A2 passes at the supported public API boundary; underscored Python internals remain importable.

**Preserved flags:** `EMPIRICAL_EXECUTION_AUTHORIZED=false`; `PROSPECTIVE_READY=false`; `MODEL_SUPERIORITY_ESTABLISHED=false`; `PHASE34_MODEL_DECISION=NO_DISTINCT_MODEL_HYPOTHESIS_SUPPORTED`. No synthetic result changes these decisions.

## Scope and provenance

This continuation used deterministic synthetic rows and controlled temporary directories only. It did not access PostgreSQL, market/macro/COT rows, protected labels, live providers, Airflow, or the Phase21/24 SQLite ledgers. Phase35 and Phase36 evidence bundles remain read only. HEAD is recorded in the current source-scope artifact. The worktree was already broadly dirty; the status snapshot and current changed-file hashes are in [source_and_scope.json](../../reports/figures/2026-11-10_03-40-50_phase36_1_integration_remediation/source_and_scope.json).

The acceptance semantics and scenario requirements are frozen in [acceptance_matrix.json](../../reports/figures/2026-11-10_03-40-50_phase36_1_integration_remediation/acceptance_matrix.json). The matrix distinguishes A1 from A2 and uses the required C crash/recovery, D numerical replay, E lifecycle, and F review gate assignments.

## Changes

- `src/quant/eda/experiments/synthetic.py`: approved runner binds execution to the registered plan/approval, validates raw causality before `RUNNING`, fits one frozen alpha, records an EWMA(0.94) baseline and keyed paired deltas, and writes trace, raw fixture, results and manifest. The supplied-score replay and fitter are private; this is an API boundary, not capability security.
- `src/quant/eda/experiments/registry.py`: verified staged archive copy, atomic directory promotion, promoted-copy revalidation, POSIX advisory lock, deterministic registration recovery and explicit RUNNING-to-QUARANTINED recovery under a persisted new-plan-required policy.
- `src/quant/eda/experiments/causal.py`: validates raw schema and fingerprints, ordered unique row identities, timezone-aware observation/availability clocks, feature availability, exact fold timestamps, outer and inner target overlap, exact purge gaps, outer/inner key and aggregate membership digests, and optional split-contract digests. The one-fold adapter rejects nonzero embargo because it does not implement multi-fold embargo semantics.
- `src/quant/eda/experiments/examples.py`: removed the standalone Ridge fit demo so the packaged example no longer calls the fitter outside the approved runner.
- `tests/eda/test_phase35_experiments.py`: added positive approved execution, unapproved and post-approval mutation denial, future-feature/fold/purge/key/digest/embargo counterexamples with fit/score spies, and a real subprocess crash/reopen case. Existing Phase35/36 archive and replay regressions remain.

No Phase35 or Phase36 evidence bundle was modified.

## Gate results

| Gate | Result | Evidence |
|---|---|---|
| A1 — approved raw-run causality | **PASS for the raw Ridge runner** | [causality_traces.json](../../reports/figures/2026-11-10_03-40-50_phase36_1_integration_remediation/causality_traces.json), [preserved positive run](../../reports/figures/2026-11-10_03-40-50_phase36_1_integration_remediation/e2e_causal_success_final/). Independent reviewer verified zero fit/score calls on invalid cases, one fixed Ridge fit, and ten validation rows with EWMA deltas. |
| A2 — no alternate scoring bypass | **PASS_WITH_LIMITATIONS** | The module exports only the approved raw runner; the supplied-score replay and fitter are private, and the [current-source archived public example](../../reports/figures/2026-11-10_03-40-50_phase36_1_integration_remediation/reviewed_archive_lifecycle_final/) uses the approved causal path. Deliberate imports of underscored helpers remain technically possible in Python. |
| B1 — actual run-directory manifest | **PASS_WITH_LIMITATIONS** | [manifest_integrity_tests.json](../../reports/figures/2026-11-10_03-40-50_phase36_1_integration_remediation/manifest_integrity_tests.json): on-disk bytes, stale digest, drift, canonicalization, traversal, and symlink cases pass; swapped-directory case was not executed. |
| B2 — race-aware archive/promotion | **PASS_WITH_LIMITATIONS** | [manifest_integrity_tests.json](../../reports/figures/2026-11-10_03-40-50_phase36_1_integration_remediation/manifest_integrity_tests.json): staged copy, atomic promotion, source mutation test, tamper rejection and archive crash/retry pass. Same-UID hostile mutation in the final verification window and directory swap remain untested. |
| C1 — crash/restart recovery | **PASS_WITH_LIMITATIONS** | [fault_injection_results.json](../../reports/figures/2026-11-10_03-40-50_phase36_1_integration_remediation/fault_injection_results.json): six durable crash cuts recover or quarantine; partial results are not promoted. Recovery requires a new plan digest and leaves physical partial files quarantined in the run root. |
| C2 — process concurrency | **PASS for tested POSIX fork/barrier model** | [recovery_and_concurrency_results.json](../../reports/figures/2026-11-10_03-40-50_phase36_1_integration_remediation/recovery_and_concurrency_results.json): one execution and one archive transition commit. |
| D1 — independent numerical replay | **PASS_WITH_LIMITATIONS** | [independent_causal_replay.py](../../reports/figures/2026-11-10_03-40-50_phase36_1_integration_remediation/independent_causal_replay.py) independently reconstructs features/targets, fixed-alpha Ridge coefficients, predictions, Ridge/EWMA QLIKE and paired deltas for ten keyed rows; maximum absolute discrepancy is below `1e-12`. Synthetic only; reviewer attribution is local. |
| E1 — integrated lifecycle | **PASS_WITH_LIMITATIONS** | [Current-source archived lifecycle](../../reports/figures/2026-11-10_03-40-50_phase36_1_integration_remediation/reviewed_archive_lifecycle_final/) includes fixed Ridge, EWMA, independent replay, post-run review and archive. [e1_negative_paths.json](../../reports/figures/2026-11-10_03-40-50_phase36_1_integration_remediation/e1_negative_paths.json) and focused tests record authorization, fingerprint, cutoff/fold, injected-score, disk drift, duplicate archive, crash and concurrency rejection. |
| F1 — skeptical review | **PASS_WITH_LIMITATIONS** | [reviewer_verdict.md](../../reports/figures/2026-11-10_03-40-50_phase36_1_integration_remediation/reviewer_verdict.md) finds A-E substantiated for synthetic-only use. Reviewer labels are local attribution, not authenticated identities. |

The current-source archived run contains the raw deterministic fixture, approved plan and event chain, causal trace, Ridge and EWMA row scores, paired deltas, post-run review, archive copy and per-run manifest. Its manifest verifies 4/4 files. A separate clean registry records independent limited review and archive promotion. An earlier mislinked directory artifact is marked superseded; a new registry check rejects plan/run mismatches. This is synthetic software evidence only.

## Verification

- Focused final: `PYTHONPATH=src .venv/bin/python -m pytest -q tests/eda/test_phase35_experiments.py` — **54 passed, 16 subtests passed**.
- Full repository after the latest changes: `PYTHONPATH=src .venv/bin/python -m pytest -q` — **622 passed, 18 skipped, 41 warnings, 4 errors, 83 subtests passed**. The four errors are Spark `setUpClass` failures because the Java gateway exited before sending its port under OpenJDK 25.0.3.
- `compileall`, existing EDA/model CLI `--help` checks, and `git diff --check` passed.
- The timestamped bundle’s independent SHA-256/size check verified **80/80 files**, with no missing, extra, or mismatching files. `run_manifest.json` is 15,408 bytes; SHA-256 `185cbf332cb4af6acb32eff9a8e613b8bf2545ba69a2a53b5b4919bb0b4040e8`.

Exact commands and outcomes are in [test_summary.json](../../reports/figures/2026-11-10_03-40-50_phase36_1_integration_remediation/test_summary.json). The four errors are unrelated Spark gateway setup failures; the synthetic acceptance cases and independent evidence pass with stated limitations.

## Reviewer response and next repair

The read-only skeptical reviewer returned **PASS_WITH_LIMITATIONS** for all mandatory synthetic gates A-E and final F1. Local reviewer identity is attribution, not cryptographic authentication.

No mandatory synthetic acceptance gate remains open. The accepted scope is synthetic-only; retain all empirical/prospective/model-superiority flags as false. Portability beyond the tested POSIX process model and authenticated reviewer identities remain explicit limitations.

**Final status: `ML_RESEARCH_INTEGRATION_ACCEPTED_SYNTHETIC_ONLY` (PASS_WITH_LIMITATIONS).**
