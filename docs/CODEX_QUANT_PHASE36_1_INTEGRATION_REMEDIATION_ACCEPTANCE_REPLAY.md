# CODEX QUANT — PHASE 36.1 MASTER GOAL
## Integration Remediation, Fault Injection & Independent Acceptance Replay

**Role:** `$chief-of-staff` — research-infrastructure orchestration, bounded engineering repair, skeptical review, and evidence governance.

**Parent decision:** Phase 36 `ML_RESEARCH_INTEGRATION_BLOCKED` (reviewer `FAIL`).  
**Inherited decisions:** Phase 35 `ML_RESEARCH_INFRASTRUCTURE_READY_FOR_SYNTHETIC_USE`; Phase 34 `NO_DISTINCT_MODEL_HYPOTHESIS_SUPPORTED`.  
**Target:** close the *specific* Phase 36 acceptance gaps and demonstrate an end-to-end **synthetic-only**, fail-closed, independently verified run. No empirical execution authorization.

## 0. Non-negotiable constraints

1. **Do not use PostgreSQL, market prices, macro/COT rows, protected labels, live providers, historical model datasets, or any real market observations** for this phase. Only purpose-built, clearly labeled deterministic synthetic fixtures and controlled temporary filesystem copies are permitted.
2. **No model-family search, empirical fitting, hyperparameter selection, predictive claims, new alpha signals, or reexamination of historical QLIKE outcomes.** Only the existing synthetic test runner and fixture-level numerical checks are in scope.
3. **Do not open, read, write, migrate, or repair the Phase 21 or Phase 24 SQLite forecast ledgers.** Do not resume Airflow/scheduler/ingestion work.
4. Preserve the broad pre-existing dirty worktree. Inspect before editing; modify the minimum relevant source/tests, never blindly reset, clean, overwrite, reformat unrelated files, or create commits unless explicitly requested.
5. `EDA_MISSION.md` is the **single shared Markdown memory**, updated **only by Chief**. Subagents return structured findings to Chief and do not write this file. Reuse existing registry and contract architecture; no parallel replacement framework.
6. Never promote synthetic verification to empirical/prospective validation. Preserve flags exactly: `EMPIRICAL_EXECUTION_AUTHORIZED=false`, `PROSPECTIVE_READY=false`, `MODEL_SUPERIORITY_ESTABLISHED=false`.
7. Do not mark acceptance PASS on the basis of test counts, bundle hashes, or review of code alone. Every required scenario must produce executed, inspectable evidence.
8. Time and effort are bounded: prioritize four known gaps; permit at most two repair/retest cycles per failing gap. On unresolved failures stop with exact blocker and remediation plan, not a manufactured PASS.

## 1. Required source-of-truth inventory before writing code

Read and reconcile, in this order:
- `EDA_MISSION.md` (current shared state; Chief only updates).
- `EDA/Final_Report/Phase35_ML_Research_Infrastructure.md`.
- `EDA/Final_Report/Phase36_ML_Integration_Acceptance.md`.
- Phase 35 and Phase 36 acceptance bundles and their `run_manifest.json` files, **read only**:
  - `reports/figures/2026-11-09_10-52-09_phase35_ml_research_infrastructure/`
  - `reports/figures/2026-11-09_21-09-19_phase36_ml_integration_acceptance/`
- Actual versioned contract schemas, registry implementation, approval-state checks, synthetic Ridge/QLIKE runner, causal/fold validators, replay audit, archive/promotion logic, tests and CLI interfaces in current repository.

Treat report and path names as discovery hints; if actual on-disk names differ, resolve and document them; do not invent missing artifacts or interfaces. Distinguish which assertions were independently verified from assertions that were merely reported.

Baseline facts to preserve:
- Phase 36 focused: **30 passed, 7 subtests**; full suite: **602 passed, 18 skipped, 41 warnings, 76 subtests**.
- Archive digest mismatch is already rejected and regression-covered for mismatch, match, duplicate archive.
- Remaining acceptance failures: (a) causal checks not wired to approved run path, (b) crash/recovery not exercised, (c) no reviewer-independent recomputation of fixture scores, (d) reviewer-supplied manifest hash not verified against actual run directory.
- Phase 36 review: **FAIL**, nine bundle file hashes verified. Bundle integrity alone is not run-directory integrity.

Record `git status --short`, HEAD, precise file scope, Python/test environment, and relevant entry points. Report pre-existing vs introduced changes without misattribution.

## 2. Agent architecture and separation of duties

Chief coordinates parallel **read-only** discovery and serial/bounded repair work. Delegate narrowly:

- **Contract & Causality Agent:** trace registered → approved → runnable transition and identify the exact mandatory prefit causal/fold/info-cutoff validation boundaries. Propose adversarial cases.
- **Storage & Recovery Agent:** inspect registry persistence, lock/transaction semantics, idempotency keys, crash windows, state transitions, and archive consistency. Specify executable fault injection.
- **Integrity & Provenance Agent:** derive canonical run-directory manifest rules, safe relative paths, content hashing, immutable evidence, tamper tests.
- **Independent Numerical Reviewer:** build an **independent calculation path** (not importing the production score routine, expected-output snapshots, or replay function) from raw synthetic fixture rows; independently calculate QLIKE and compare keyed values. This agent must not implement the runner it reviews.
- **Skeptical Acceptance Reviewer:** receives frozen specification, source diff, executed artifacts and independent recomputation; may reject, quarantine or request bounded repair. Reviewer must not self-approve their own implementation changes.

If agent orchestration is unavailable, execute duties sequentially with role-separated checklists and explicit provenance; do not claim true independence if code or calculation paths are shared.

Chief produces an up-front **acceptance matrix** with each scenario ID, precondition, action, observable expected result, source test path, resulting evidence file, and reviewer disposition. Freeze acceptance semantics before running tests.

## 3. Gate A — Approved-run causality must be fail-closed

Trace the real production/synthetic execution call path end to end: protocol registration → content digest → review/approval → locked dataset and feature contracts → validation → runner → results → archive.

Implementation requirements:
- A frozen approved protocol alone is **not sufficient** to fit. The *actual executable path* must recheck dataset fingerprint, exact fold boundaries, chronological order, purge/embargo constraints, target lookahead availability, input feature timestamp/information cutoff, row identity and contract hashes at the correct trust boundary.
- Check before ANY model fit or score computation. A mocked/spy runner should prove zero fit/score calls on every invalid input.
- No advisory-only validator, optional CLI flag, audit-only validation, or bypass through an alternate public entrypoint.
- Explicitly test approval bypass, wrong dataset digest, future-dated feature, target leakage/overlap, corrupted fold, duplicate/out-of-order keys, modified contract after approval, and path variation.
- Distinguish blocked vs quarantined vs invalid state; durable audit outcome must not be mistaken for an executed model result.
- Keep existing schemas/backward-compatible migrations unless proof requires a minimal version bump; document any changed canonicalization.

Required evidence: call-path diagram or text trace with code locations; prefit validation report; negative-case test results and recorded **fit-call count = 0**.

## 4. Gate B — Bind run manifests to real filesystem bytes

Close Phase 36's registry manifest verification limitation.

- Registry/archive verification must compute the canonical digest from the **actual target run directory on disk** at verification time; compare to the asserted reviewer/producer digest. The producer's reported hash alone is never authoritative.
- Define documented deterministic canonicalization: relative POSIX paths, sorted ordering, per-file byte SHA-256 and sizes, canonical JSON serialization, schema/version; explicitly prevent recursion when the manifest includes itself (define exactly what is covered/excluded).
- Reject missing/extra files according to frozen allowlist policy; path traversal, absolute paths, symlinks escaping root, replaced file between verification and archive (TOCTOU), wrong size, hash mismatch, duplicate entries, noncanonical encoding, swapped run directory and stale manifest must fail closed.
- If race-resistant archive semantics cannot be guaranteed by architecture, stage to immutable copy / atomic promotion or document a blocking limitation; do not silently accept the race.
- Archive and subsequent promotion must validate the same directory identity and verified bytes; quarantine or reject upon drift. Do not alter old Phase 35/36 bundles.
- Preserve existing already passing archive digest regression tests and extend them rather than replacing them.

Required evidence: one successful real-directory verification, multiple tamper rejections including edited-on-disk content after reviewer hash submission, duplicate-archive behavior, directory binding proof, digest/size log, and no false certification.

## 5. Gate C — Executed crash, restart & concurrency testing

Use deterministic controlled fault-injection hooks only in temporary synthetic test directories; avoid probabilistic tests as the sole evidence.

Exercise at least these crash points:
1. After registration but before approval/state commit.
2. After approval but before validation.
3. Immediately after validation but before model start.
4. During synthetic run/result write (partial artifact).
5. After run result persisted but before registry state transition.
6. After archive files staged but before archive metadata commit.
7. During two concurrent attempts to execute/archive the same approved protocol.

For every point: inject actual process termination/exception or equivalent durable-process boundary (document which); re-open registry in a **fresh process**; check permitted state, durable record consistency, no duplicate result/archive identity, no partial result promoted, and retry/resume or terminal failure per the precommitted contract.

Include a concurrency barrier using independent workers/processes and verifiable conflict resolution; assert exactly-once *committed outcome* or unambiguous idempotent semantics, **not** magically exactly-once CPU work. If tests cannot prove a durability guarantee, document and retain blocker. Avoid flaky wall-clock sleeps to coordinate races.

Required evidence: per-fault scenario traces, pre/post restart state, recovery invariants, committed run/archive counts, deterministic logs, failure snapshots, and test implementation paths.

## 6. Gate D — Truly independent numerical replay

Create a small deterministic synthetic-only fixture with explicit origin keys, realized-variance target values strictly positive (or precommitted zero handling), finite positive model variance predictions, and expected validation failures for invalid data. Do not generate expectations using the runner under test.

- Freeze the QLIKE convention that the existing protocol actually uses: e.g. `log(f) + y/f` or algebraically equivalent form, **including the exact constant/normalization behavior**. Do not silently substitute another published QLIKE convention. Record floating point dtype, summation order, rounding/tolerances and origin-key join rules.
- Independently compute every row's Ridge and EWMA fixture score with reviewer-owned arithmetic from **raw fixture inputs**, not from the model's saved QLIKE column. If checking fitted predictions, isolate reviewer recomputation of prediction derivation from runner fitting; identify any shared assumptions transparently.
- Independently compute paired loss deltas and aggregate result, including any pre-specified uncertainty test only if Phase 35/36 fixture contract requires it; do not add new statistical inference.
- Assert keyed equality or predefined numeric tolerance, exact row counts, no missing/duplicate/extra rows, and appropriate failure for deliberate one-row perturbations. Include diagnostic `origin_key`, expected, actual, abs/relative error, and applicable threshold.
- Independent agent/reviewer signs off on the recomputation *method*, not merely hashes or result counts.

Required evidence: standalone independent reviewer code or auditable calculation worksheet, raw synthetic fixture, expected-vs-recomputed table, perturbation rejection trace, and reviewer verdict with limitations.

## 7. Gate E — End-to-end acceptance replay

Run one clean-room synthetic experiment through the **same public integration entrypoints** intended for supported users. Avoid test-only backdoors; temporary fixtures are fine, but the validation and archive code paths must be production-equivalent.

Sequence: register → freeze → skeptical review → approve → fingerprint+causal/fold validate → execute synthetic Ridge/EWMA as permitted by existing scope → score → independent replay → filesystem integrity verification → archive/promote or quarantine.

Test and record negative paths for: unapproved protocol, altered approval payload, invalid cutoff, wrong source hash, changed fold, injected score mismatch, changed disk manifest content, repeated archive, interrupted run and concurrent retry. Observe the state transition in registry and assert that **no forbidden outcome is promoted**.

Do not claim model validity from synthetic replay. Each positive scenario must have a matching malicious/invalid counterexample. Record commands and exit codes. Focus on the specific Phase 36 failures, not unrelated feature expansion.

## 8. Gate F — Verification and skeptical reviewer

After repairs, run:
- Relevant focused contract, registry, runner, archive and numerical replay tests, including all pre-existing Phase 35/36 regressions.
- Full repo test suite when practical, recording exact results/skips/warnings and reasons for failures.
- Python compile check for changed modules, CLI `--help` smoke checks for existing relevant interfaces, `git diff --check`.
- Independent SHA-256/size verification of the **new** Phase 36.1 run bundle.
- Manual source audit of high-risk trust boundaries, confirming the exported CLI/API path enforces gates (not just tests).

The skeptical reviewer must issue **PASS / PASS_WITH_LIMITATIONS / FAIL** per explicit scenario, with a final overall acceptance decision. A `PASS_WITH_LIMITATIONS` is acceptable **only** if each mandatory Phase 36.1 safety and correctness gate A–E is proven and remaining limitations are noncritical for *synthetic-only* use. If any mandatory gate is missing, the final decision is BLOCKED regardless of overall test green status.

Reviewer findings should address: authorization bypass, prefit causality bypass, file-hash spoofing, TOCTOU risk, duplicate committed outcomes, independent replay circularity, and evidence promotion of quarantined artifacts. Report independence honestly: local agent labels do not cryptographically authenticate identities.

## 9. Decisions and hard STOP conditions

Permitted final states:
- `ML_RESEARCH_INTEGRATION_ACCEPTED_SYNTHETIC_ONLY`: all mandatory integration and independent-replay gates pass; no permission for empirical run.
- `ML_RESEARCH_INTEGRATION_BLOCKED`: one or more mandatory gates unproven, failed, or unverifiable; explain precise scenario IDs, consequences, minimal next repair.
- `INTEGRITY_OR_REPRODUCIBILITY_FAILURE`: observed hash, immutable-state or numeric replay inconsistency; quarantine offending outputs and stop claims.

**STOP immediately** upon attempts to read real market data, protected labels, Phase 21/24 ledgers, or unapproved empirical modeling; unexpected mutation of protected history; irreconcilable contract mismatch; failed integrity binding; or a reviewer-identified high-severity bypass not fixed within bounded repair cycles. Preserve diagnostic evidence even on STOP; never fill missing artifacts with fabricated placeholders.

A passing acceptance result MUST NOT change:
```
EMPIRICAL_EXECUTION_AUTHORIZED=false
PROSPECTIVE_READY=false
MODEL_SUPERIORITY_ESTABLISHED=false
PHASE34_MODEL_DECISION=NO_DISTINCT_MODEL_HYPOTHESIS_SUPPORTED
```

## 10. Exact deliverables

1. `EDA/Final_Report/Phase36_1_ML_Integration_Remediation_and_Acceptance_Replay.md` containing executive decision, frozen acceptance matrix, code-change inventory, Gate A–F evidence links, tests, negative cases, known limitations, independent reviewer response and provenance restrictions.
2. Timestamped folder `reports/figures/YYYY-MM-DD_HH-mm-ss_phase36_1_integration_remediation/` with: `acceptance_matrix.json`, `source_and_scope.json`, `causality_traces.*`, `manifest_integrity_tests.*`, `fault_injection_results.*`, `recovery_and_concurrency_results.*`, `independent_replay.*`, `reviewer_verdict.md`, `test_summary.*`, and `run_manifest.json`. Use exact existing repo conventions where appropriate; explain changes from proposed names.
3. Minimal source code + tests implementing verified repairs. Preserve existing Phase 35/36 evidence folders and metadata-only legacy index.
4. One Chief-only checkpoint update in `EDA_MISSION.md` with Phase 36.1 decision, blockers/acceptance proof, exact run-folder locator, and successor recommendation only if justified.
5. Final console response with: decision; each mandatory gate PASS/FAIL; newly changed files; focused/full test counts; reviewer verdict; hashes/manifest count; preserved no-empirical flags; precise unresolved blockers.

### Acceptance matrix template

| ID | Mandatory proof | Negative demonstration | PASS only if |
|---|---|---|---|
| A1 | Approved execution invokes mandatory prefit causal/fold gate | Future feature / invalid fold / altered hash | Zero fit/score calls and durable rejection |
| A2 | No alternate entrypoint bypass | Direct run invocation without approval | Denied and audited |
| B1 | Registry verifies actual run-directory bytes | Reviewer hash matches stale/modified bytes | Reject and quarantine |
| B2 | Promotion/archive is race-aware and directory-bound | TOCTOU or switched directory | Not certified |
| C1 | Crash + fresh-process recovery | Injected crash at all required boundaries | Consistent durable state, no duplicate committed result |
| C2 | Concurrent retry/archive | Barrier-synchronized process attempts | Conflict/idempotent resolution with unique committed identity |
| D1 | Reviewer independently recomputes keyed scores | Perturb one row | Detect exact key and numeric mismatch |
| E1 | Synthetic full lifecycle success | Unapproved/quarantined branch | Proper transitions; forbidden evidence never promoted |
| F1 | Skeptical review + regression verification | Source-path/code-review challenge | Every mandatory proof substantiated |

## 11. Working style for Chief

Start by publishing the frozen acceptance matrix and smallest changes needed. Execute bounded improvements, gather observable evidence, and keep a precise working log. Have the skeptical reviewer challenge the **actual implementation** only after the evidence exists. Do not use test-output summaries in place of traces. If a necessary artifact is inaccessible, disclose this as a limitation or blocker; do not infer its content.

**Mission success means integration reliability proven on synthetic fixtures—not generating attractive metrics, not unlocking empirical training, and not reversing the Phase 34 research stop.**
