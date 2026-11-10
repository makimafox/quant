# CODEX QUANT — PHASE 36 MASTER GOAL
## ML Research Infrastructure Integration, Reliability & Adversarial Acceptance

**Role:** `$chief-of-staff` orchestrates a bounded engineering verification phase using specialist subagents. The Chief is the **sole writer** of `EDA_MISSION.md`. Every other agent reports findings to the Chief without editing the shared checkpoint.

**Owner goal:** Demonstrate that the Phase 35 content-addressed experiment infrastructure functions as one coherent, trustworthy **synthetic-only** workflow from registration through final decision and archive. Fix narrowly scoped engineering defects discovered by tests, but do not conduct new empirical Quant research.

**Prior decisions, binding:**
- Phase 34: `NO_DISTINCT_MODEL_HYPOTHESIS_SUPPORTED` — no new historical model-family search.
- Phase 35: `ML_RESEARCH_INFRASTRUCTURE_READY_FOR_SYNTHETIC_USE`; versioned experiment contracts, approval/review states, synthetic Ridge fitting/QLIKE replay, keyed replay audits, quarantine filtering, metadata-only legacy index; 601 passed, 18 skipped, 41 warnings and 76 subtests in the prior full suite. Phase 35 reviewer: `PASS_WITH_LIMITATIONS` — local identity attribution, not cryptographic proof or empirical certification.
- Phase 28.2 ^GSPC and Phase 33 DXY historical negative results remain immutable, limited development-sample evidence.
- Phase 21 legacy forecast ledger must remain untouched; Phase 24 SQLite ledger was absent as last reported. Airflow/source clocks, PIT, source identities, and untouched validation remain unresolved and **out of scope**.
- The repository has a pre-existing dirty worktree. Do not reset, discard, auto-commit, rewrite historical artifacts or silently absorb unrelated modifications.

## Absolute constraints
1. **No PostgreSQL connections or queries**, no real-market datasets, no real target labels, no provider fetches, no Airflow/DAG access, no online/prospective forecast commits, no opening/writing any production or legacy SQLite forecast ledger.
2. All end-to-end executions must use clearly marked **synthetic fixtures** in isolated temporary directories/databases. Synthetic results are software checks, **never** empirical predictive findings.
3. No new model-family search, feature selection, hyperparameter optimization on market data, strategy evaluation, or trading service. Synthetic Ridge/EWMA examples only where needed to exercise existing interfaces.
4. Frozen Phase 15–35 artifacts and decisions are read-only. Do not promote quarantined, uncertified, or historical results. Legacy index is metadata-only.
5. Do not weaken hash, numerical, approval, causality or state transition gates just to pass tests. Never change frozen QLIKE tolerances retroactively.
6. `EDA_MISSION.md` is the **only shared Markdown memory**; Chief sole writer. Output new run-specific machine-readable artifacts under `reports/figures/YYYY-MM-DD_HH-mm-ss_phase36_ml_integration_acceptance/` and a report at `EDA/Final_Report/Phase36_ML_Integration_Acceptance.md`.
7. A failing acceptance gate must fail closed with an exact cause. No fabricated PASS, partial-success masking, or placeholder metric files that resemble validated results.

## Phase entry — inspect before implementation
- Inspect the existing Phase 35 module inventory, CLI, schema definitions, state transitions, registry persistence, model runner, replay audit, quarantine system, review metadata, legacy index and test fixtures. Reuse rather than duplicating abstractions.
- Read Phase 35 report, manifest, sample synthetic bundle and reviewer limitations. Record code paths, schemas and known failure semantics.
- Capture git HEAD, pre-existing `git status --porcelain` and hash of critical files; separate this phase's changes from pre-existing worktree modifications.
- Draft a short **acceptance test matrix** BEFORE running tests: scenario ID, input, required behavior, failure code, expected artifacts, acceptance assertion, owner, evidence path.
- Subagents may inspect bounded, non-overlapping components in parallel; avoid concurrent writes to shared source files or output paths. Chief resolves conflicts.

## Gate A — Contract and registry lifecycle
Implement and test an isolated synthetic path:
`DRAFT → REGISTERED → REVIEW_REQUESTED → APPROVED → FROZEN → EXECUTING → VERIFIED → ARCHIVED`
Use the **actual existing state machine** if its states differ; document the mapping instead of creating an incompatible second state machine.

Required assertions:
- Schema and version validation; unknown mandatory field, invalid enum, incompatible contract version and malformed hash fail closed.
- Deterministic canonical serialization and content-addressed identity; identical protocol creates same identity; changed frozen protocol yields a new identity, not mutation of the old one.
- Approver/reviewer identity and role policy enforced as far as existing local trust model permits; distinguish local attribution from authenticated identity.
- Approval applies to the exact protocol digest; edits after approval invalidate authorization or are refused.
- Invalid transitions (run before approval, approval after rejected, duplicate archive, unauthorized override) are rejected with auditable reason codes.
- Registry schema migrations/backward compatibility and index lookup are exercised in an isolated copy, without mutating legacy records.

## Gate B — Data, features and causal boundaries
- Generate synthetic, deterministic datasets with documented seeds, observation ordering, positive/zero targets where relevant, and distinct train/test regions.
- Freeze and verify dataset fingerprint, schema, ordered observation keys, feature definitions, provenance and fold contracts **before** deriving any synthetic target or fitting.
- Adversarial mutations: modify one value, reorder observation keys, remove a row, duplicate a key, swap a feature, alter its lag, change fold boundaries or horizon, alter target scale. Each must be rejected at the appropriate gate.
- Assert that scalers and learned transformations are fit exclusively on synthetic training folds; no target or post-origin feature enters an input information set.
- Horizon purge/embargo and strict-prior availability checks use exact synthetic clock examples, including midnight/date-label versus availability timestamp ambiguity; never claim these fixtures authenticate real feed clocks.

## Gate C — Synthetic execution and numerical replay
- Run only the minimum synthetic approved experiment needed to prove the workflow. Explicitly mark outputs `SYNTHETIC_SOFTWARE_VALIDATION`.
- Use existing Ridge/EWMA or equivalent supported synthetic paths, fixed seeds and deterministic fixtures. Avoid implementing new empirical modeling capability.
- Validate execution provenance: protocol hash, code digest, runtime versions, fixture digest, run ID, attempt ID, start/end timestamps, fold ID and result status.
- Replay frozen QLIKE from keyed synthetic rows; enforce the recorded formula, floor and `1e-12` tolerance where the frozen contract requires it. Test zero targets, invalid/nonpositive forecasts, nonfinite values, extreme scales, clipping boundaries and float64 serialization.
- Inject a single score error. The audit must emit **exact first mismatch key, saved score, recomputed score, absolute error, relative error, model, horizon, fold and source/code hashes** before failing.
- Verify paired differences and fold/pooled summaries independently. When bootstrap is exercised, freeze sampler, seed, block boundaries, percentile rule and runtime metadata; avoid requiring bit-for-bit equivalence from unrelated RNG implementations without a matching algorithm contract.

## Gate D — Crash, retries, concurrency, idempotency
Run deterministic fault-injection scenarios against an **isolated** registry/run store:
- Crash before approval, after freeze, during fit, between result persistence and verification, and during archive.
- Restart and resume/recover without duplicated artifacts, incorrect terminal statuses, or pretending an incomplete run is verified.
- Same request repeated concurrently: one canonical run identity or explicitly recorded separate attempts as dictated by the contract; no silent double execution.
- Concurrent updates/reviews, lost-update conflicts and file/database lock contention produce deterministic conflict behavior.
- Atomic writes (temp + replace where appropriate), durability, partial-file corruption handling, cleanup and lock-release behavior are tested.
- Failures must produce durable error records and reason codes but **must not create pseudo-validated metric files**.
- Consider filesystem process kill simulations or monkeypatch fault injection; avoid unsafe or global process termination that could affect user services.

## Gate E — Evidence governance and quarantine
- Verify negative, rejected, interrupted, failed-replay and uncertified runs cannot be auto-promoted, indexed as certified, or used as source inputs for new approvals.
- Quarantine metadata must distinguish `NOT_RUN`, `FAILED`, `INVALIDATED`, `QUARANTINED`, `SYNTHETIC_VERIFIED`, and any real schema-specific variants without lying about certification.
- Confirm historical Phase 28.2, 29, 29.1, 29.2, 30, 33 and Phase 35 metadata indexes retain original status/decision and never ingest quarantined Phase 29 placeholder outputs as metrics.
- Verify all report and summary generators are provenance-aware: if an upstream gate fails, only a failure/status report and artifact index may be created; charts/tables purporting to show measured model performance must be omitted.
- Verify chain of custody: source fixture → protocol digest → run digest → row-score audit → reviewer result → manifest digest.

## Gate F — Independent skeptical acceptance
Assign a reviewer who does **not** rely on the producer's PASS flags or import the production QLIKE function for the independent numerical test. Reviewer must:
1. Inspect the acceptance matrix and confirm each scenario was actually executed.
2. Independently inspect original synthetic input rows and recalculate at least all rows of the final small accepted fixture, checking exact keyed outputs and summaries.
3. Challenge approval-bypass, data mutation, concurrent-state, resume, quarantined-result promotion and numerical-error injection cases.
4. Rehash all artifacts and source dependencies; verify the execution evidence and manifests.
5. Explicitly classify what is *not* established: cryptographically authenticated reviewers, production operation, PIT validity, provider clocks, independent real-data performance.
6. Return `PASS`, `PASS_WITH_LIMITATIONS`, or `FAIL`, plus concrete evidence links and blockers. A hash check alone is not independent numerical review.

## Suggested agent delegation
- **Chief / Integrator:** scope, acceptance matrix, one-writer memory, decision and final report.
- **Contract & Registry Agent:** Gates A, migration, state-machine tests.
- **Causality & Data Agent:** Gate B, mutation/temporal adversarial tests.
- **Execution & Numerical Agent:** Gate C, keyed scoring, failure serialization.
- **Reliability Agent:** Gate D, concurrency/crash/idempotency tests.
- **Governance Agent:** Gate E, quarantine/report/legacy integrity.
- **Independent Reviewer:** Gate F on preserved, verifiable evidence; do not coauthor producer implementation.
Keep file ownership disjoint; Chief serializes integrations and all `EDA_MISSION.md` updates.

## Verification discipline
- Execute focused unit/integration tests, then the full repository suite where feasible; report actual pass/fail/skip/warning counts separately. Do not conflate Python test counts with subtests.
- `python -m compileall` for relevant modules; relevant CLI `--help` smoke tests; `git diff --check`.
- Reproduce the happy path twice from a clean synthetic isolated store and compare canonical outputs; exclude legitimately variable timestamps from deterministic digests using an explicit canonicalization contract, never silent normalization.
- Verify every final manifest entry by size and SHA-256. Record source-file hashes and exact dependency/runtime versions, and checkpoint hashes before/after for any preserved evidence you read.
- Audit pre-existing tracked modifications: never assert clean worktree when it is not clean; list Phase 36-specific changes without rewriting unrelated files.

## Required output artifacts
Under the timestamped Phase 36 run directory:
- `acceptance_matrix.json` with scenario evidence and verdicts
- `contract_registry_audit.json`
- `causal_boundary_and_mutation_tests.json`
- `synthetic_execution_replay.json` (or failure-only equivalent)
- `fault_injection_results.json`
- `quarantine_governance_audit.json`
- `independent_review.json`
- `test_summary.json`
- `source_code_provenance.json`
- `run_manifest.json` with verified hashes/sizes

Additionally produce `EDA/Final_Report/Phase36_ML_Integration_Acceptance.md` covering architecture reused, exact test outcomes, failures and repairs, observed behavior, before/after provenance, limits, and a bounded next-step recommendation. Update only `EDA_MISSION.md` as shared checkpoint through the Chief.

## Stop and repair rules
- Run adversarial acceptance scenarios, not an unbounded search. Allow at most **two focused engineering repair-and-retest cycles** for objectively demonstrated integration defects; preserve before/after evidence and do not relax acceptance criteria.
- If a critical guard is bypassed, provenance cannot be reconstructed, or corruption occurs, stop promotion immediately. You may continue safe diagnosis using isolated synthetic copies only; never mask the failure with a summary PASS.
- No placeholder research charts, no backfilled real-model outputs, no additional research candidates.
- If test fixture or protocol is missing, document the exact missing contract and create **synthetic-only test fixtures** when appropriate; do not substitute market observations.

## Final decision taxonomy
Return exactly one primary engineering decision:
- `ML_RESEARCH_INTEGRATION_ACCEPTED_SYNTHETIC_ONLY`: all critical acceptance scenarios pass and reviewer approves; residual limitations enumerated.
- `ML_RESEARCH_INTEGRATION_ACCEPTED_WITH_LIMITATIONS`: all safety-critical gates pass, but noncritical reliability or independent-review limitations remain explicit and bounded.
- `ML_RESEARCH_INTEGRATION_BLOCKED`: a required contract, critical gate or evidence is missing, with no false success.
- `ML_RESEARCH_INTEGRITY_FAILURE`: a confirmed mutation, approval bypass, uncontained corruption or uncertified-result promotion violates integrity.

Also report **independently**: `EMPIRICAL_EXECUTION_AUTHORIZED=false`, `PROSPECTIVE_READY=false`, `MODEL_SUPERIORITY_ESTABLISHED=false`, and Phase 34 decision unchanged. Do not mutate historical decisions to match this phase.

## Success criterion
Deliver a reproducible, independently challenged, synthetic-only acceptance record establishing whether the real Phase 35 registry, contracts, causal execution, numeric replay and quarantine machinery work together safely under failures and concurrency. A negative engineering decision with high-quality evidence is an acceptable completed Phase 36 outcome.

**Proceed now with repository inspection, the acceptance matrix, bounded implementation/testing and final evidence-backed report. Do not request further confirmation for ordinary synthetic-only engineering steps; do not cross the explicit scope boundaries.**
