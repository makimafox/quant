# CODEX GOAL — PHASE 35: QUANT ML RESEARCH INFRASTRUCTURE

## Mission and authority

You are `$chief-of-staff`, the orchestrator for the Quant repository. Execute **Phase 35 — Reproducible ML Research Infrastructure and Evidence Governance**, using bounded subagents for repository reconnaissance, experiment metadata, dataset/feature contracts, deterministic runner engineering, validation, and skeptical independent review.

**This phase is an engineering phase, not a predictive research phase.** The Phase 34 decision is `NO_DISTINCT_MODEL_HYPOTHESIS_SUPPORTED`. Preserve that decision. Build reusable infrastructure that makes the *next independently justified study* easy to preregister, reproduce, audit, and stop safely. Do not draft or execute a new predictive hypothesis merely to exercise the platform.

### Background and invariants

- Prior XAUUSD Phase 15.3, ^GSPC Phase 28.2, and DXY Phase 33 results are development-sample evidence, not independently validated trading performance.
- Ridge failed preregistered improvement gates against EWMA(0.94) in ^GSPC and DXY; this **does not prove universal EWMA superiority**.
- Phase 29 had an unexplained contemporaneous row-score mismatch; Phase 29.2 subsequently independently certified ^GSPC QLIKE replay and bootstrap. Preserve both facts, do not erase the incident.
- Phase 34 noted a nonzero XAUUSD Phase 15.3 row-score replay discrepancy; do not mislabel it as certified.
- Existing historical data, availability clocks, PIT, source identity, and untouched sample status have limitations. No new model-selection claims are authorized.
- Phase 21 forecast ledger and its original forecasts must not be modified. Phase 24 SQLite ledger was previously absent; do not initialize it.
- Airflow/scheduler recovery is paused; do not trigger DAGs or modify ingestion services.
- Existing repo worktree is broadly dirty; do not reset, clean, rebase, commit, overwrite unrelated work, or interpret `HEAD` as the sole source snapshot.

Use `EDA_MISSION.md` as the **single shared Markdown agent memory**; only the Chief writes to it. Subagents return structured findings to the Chief and must not edit that shared file. Keep all new artifacts under `reports/figures/YYYY-MM-DD_HH-mm-ss_phase35_ml_research_infrastructure/`. Write final report to `EDA/Final_Report/Phase35_ML_Research_Infrastructure.md`.

## Research-to-engineering boundary (non-negotiable)

**Allowed:** inspect source/code/contracts and historical report metadata; implement registry/CLI/contracts/serialization/runners; create synthetic or deterministic tiny fixtures for software tests; use existing historical manifests for *read-only metadata migration*; verify original file hashes where safe; run tests on fixtures; create documentation and examples explicitly labeled synthetic.

**Not allowed:** new empirical PostgreSQL queries (unless an explicitly pre-existing metadata-only check is strictly required; prefer zero access); train/refit/tune/evaluate models on real historical market rows; construct new historical predictive targets or score QLIKE on market data; optimize feature families; alter existing forecast CSVs, research results, negative decisions, ledgers, or source timestamps; activate online inference, trading, execution, or forecasting; schedule background jobs; silently promote old run outputs to independent validation. Do not use quarantined Phase 29 outputs as model evidence.

Prefer **no PostgreSQL access at all** in this phase. Implement database source adapters as interfaces/fakes only. Any contemplated real-data execution must be blocked by a separate future approval and a source-fingerprint gate.

## Primary objective and minimal architecture

Build a **thin, composable research control plane**, not a broad MLOps platform. Reuse repository primitives where they already exist. Do not introduce heavyweight infrastructure (model-serving clusters, message queues, online feature stores, distributed schedulers, external tracking SaaS) without a demonstrated repository requirement.

Target interfaces:

1. `DatasetSnapshotContract`: source type, source identity/namespace, instrument and interval, date/observation semantics, schema signature, ordered-key digest, ordered-value digest, extraction/query or adapter digest, snapshot id, acquisition/access times with **explicit provenance and confidence**, row-count/date bounds, input signature, immutable identity. Unknown values remain `UNVERIFIED`, not fabricated.
2. `TargetContract`: task (e.g. cumulative realized variance), precise formula/units, horizons, origin and target intervals, native-observation order, maturity and leakage constraints, target source fingerprint. Include a `target_kind` that distinguishes variance from volatility and a `horizon_unit`.
3. `FeatureSetContract`: exact feature IDs, formula/version/hash, lookback, lag and availability assumptions, per-asset applicability, source lineage, fold-local transformations, missing data and clipping; **do not confuse feature-family × horizon readiness rows with unique feature IDs**.
4. `SplitContract`: frozen train/validation/test date or origin-key boundaries, fold membership hashes, purge/embargo rules, inner/outer split provenance; no resplitting as a function of results.
5. `ModelSpec`: baseline/candidate identity, feature contract reference, hyperparameter search space or fixed config, random seeds, environment fingerprint, fit restrictions, and reference code digest.
6. `MetricSpec`: QLIKE variant/formula and floor, support constraints, key alignment, pooling/weighting, CI/bootstrap method including RNG, block size, resampling order and percentile method. Cross-horizon scores are not naively pooled.
7. `ExperimentPlan`: immutable preregistered bundle linking all above; stated hypothesis and **bounded research budget**, research phase, permitted operations, stop conditions, reviewer sign-off; `DRAFT -> FROZEN -> APPROVED_FOR_SEPARATE_EXECUTION` state machine.
8. `ExperimentRun`: references exactly one frozen/approved plan plus actual dataset/code/environment fingerprints, gate and execution timestamps, immutable event log, output identities, failures, reviewer verdict, decision, numerical certification status and provenance caveats.

Implement only the smallest coherent subset necessary to support those contracts and a demonstrable *synthetic* lifecycle. Do not duplicate existing registry/dataclass functionality. Explicitly describe each reused component and every gap not addressed.

## Acceptance-gated execution plan

### Gate 0 — Repository and evidence inventory

- Discover the actual Python package/CLI layout (`src/quant/eda`, `src/quant/models`, tests, manifest helpers, reports, registry and forward modules).
- Map existing feature registry, purged-walk-forward logic, scoring helpers, output manifests, experiment artifacts, model adapters and any registries.
- Read Phase 15.3, 21, 24, 27, 28.1, 28.2, 29–30, 32–34 summary/contracts as needed, avoiding raw market rows.
- Inventory gaps in a `reuse_vs_build_matrix.json`. Do not build until identified duplication is resolved.
- Record initial `git status --short`, relevant file hashes and known frozen anchors; no cleanup.

### Gate 1 — Versioned contract schemas

- Define versioned, validated, typed schemas (JSON Schema/Pydantic/dataclasses consistent with existing repository conventions).
- Canonical JSON serialization, stable SHA-256 identity, deterministic float/decimal policy, explicit timezone UTC and ordered-key canonicalization.
- Reject missing IDs, duplicate IDs, inconsistent target kind/units, nonpositive horizons, unsafe time alignment, malformed digest, invalid fold boundaries and missing provenance with **fail-closed** decisions where required.
- Enforce content-hash-based references: never use filename alone as identity.
- Distinguish `UNKNOWN`, `NOT_APPLICABLE`, `UNVERIFIED`, `VERIFIED` clearly; unknown source clocks must not automatically block synthetic unit tests but must block claims of genuine on-time prospective evidence.
- Ensure backward-compatible **read-only import/adapters** for legacy reports, without retroactively rewriting their protocols or evidence classification.

### Gate 2 — Experiment registry and state machine

Implement a local, append-only or immutable-artifact-based registry (existing SQLite or filesystem pattern if appropriate) with:

- Immutable experiment plan after `FROZEN`; amendments must create new version and preserve lineage.
- Explicit approval for execution, separate from protocol readiness. Historical Phase 28.1/32 protocol-ready states alone do not authorize a new model fit.
- Idempotent registration keyed by stable plan hash, collision detection, duplicate-run policy and concurrent-writer safeguards if filesystem/SQLite are used.
- State transitions: `DRAFT`, `FROZEN`, `APPROVED_FOR_SEPARATE_EXECUTION`, `RUNNING`, `COMPLETED`, `STOPPED`, `FAILED`, `QUARANTINED`; choose exact names based on existing patterns and document legal transitions.
- Preserve negative, inconclusive, blocked and failed experiments; never silently replace or drop them.
- Attribution for run author/time, audit events and hash chain where useful, without pretending local file metadata proves provider timing.
- Reviewer role must be distinct in record identity/implementation where possible; no fake sign-off.

### Gate 3 — Synthetic deterministic runner and evaluation interface

- Implement a dry-run / fixture-only executor that can verify plan integrity, dataset identity, fold identity, feature/target contracts and model/metric configuration before any computation.
- Connect existing fit/score helpers *through a narrow interface*, but execute real Ridge/EWMA/HMM/kernel only **on synthetic fixture inputs**; no historical market fit or QLIKE results.
- Fixture-driven demo: create frozen synthetic plan -> approve in a test harness -> run -> validate metric keys -> produce manifest -> replay -> compare hashes.
- Add row-level numerical audit hooks that persist failing composite key, expected score, recomputed score, max abs/relative error, tolerance, scorer digest and exact exception details; do not repeat Phase 29's missing incident evidence.
- A failed gate must abort downstream numerical work. Emit explicit stopped-gate status only, **not placeholder analysis outputs** that look empirical.
- Separate verification of numerical scores, aggregate statistics, bootstrap intervals and forecast-source truth; never treat one as proof of all four.

### Gate 4 — Artifact provenance and reporting

- Produce a portable run bundle with canonical plan, source/code/environment manifest, compact execution event ledger, typed results, numerical checks, audit logs, final decision and manifest SHA-256 per artifact.
- Include actual source file-content digests for dirty-worktree code and runtime/package versions; don't claim `git HEAD` proves historical code identity.
- Record replay instructions that work **offline on synthetic fixtures**. Allow independent recomputation from saved row-level data when permitted, preserving sources and score definitions.
- Tag results `SYNTHETIC_SOFTWARE_TEST`, `EXPLORATORY_DEVELOPMENT`, `INDEPENDENT_VALIDATION`, or `PROSPECTIVE` only when justified; do not assign validation/prospective labels merely from split names.
- Build robust “untrusted/quarantined” artifact visibility rules so dashboards/aggregators never accidentally summarize Phase 29 quarantined outputs or placeholder rows as real metrics.
- Ensure a safe, read-only legacy-index output (metadata and verified file hashes only); never import live old ledgers into new registry as mutable records.

### Gate 5 — Adversarial verification

Write focused tests including at least:

1. Canonicalization stable under dictionary key order and timezone representation, but distinct content changes alter hashes.
2. Read-only import preserves originals and classifies legacy evidence accurately.
3. Same file name with different content cannot collide silently; same plan rerun behavior is explicit.
4. Feature count vs feature-family × horizon row count confusion is rejected.
5. Dataset source fingerprint mismatch stops before features/targets/fit.
6. Unverified clock is not upgraded to verified by ingestion time or a date label.
7. Outcome/fold leakage and purge violation cause fail-closed stop.
8. Dataset and target units mismatch (variance versus square-root volatility) fails validation.
9. Nonfinite/negative predictions and QLIKE floor semantics are handled according to the frozen contract.
10. Duplicate/missing composite row keys block comparisons.
11. Replay divergence records exact offending key, error, code digest and environment.
12. Post-stop diagnostics create no nonempty faux empirical outputs.
13. Hash/tamper detection, manifest missing-file and unexpected-file behavior.
14. Artifact quarantine prevents misleading result aggregation.
15. Registry concurrency/idempotency and illegal state transitions.
16. Negative result retention and protocol amendment history.
17. Simulated independent reviewer verifies real fixture calculations (not hash-only assertions).
18. No PostgreSQL, Airflow, Phase 21/24 ledger or market source access in the synthetic test mode.

Run focused tests, full repository suite if feasible, `compileall`, CLI help, `git diff --check`, artifact hash/size verification; clearly report skipped tests and reasons. Never edit unrelated tests simply to make a suite pass. Capture failures and scope honestly.

### Gate 6 — Independent skeptical review

Assign a separate reviewer subagent **after** implementation. Reviewer must inspect concrete source and run outputs, execute or independently implement at least one nontrivial synthetic score/contract verification, verify state-transition and failure-mode tests, check manifest and preservation rules, and write a signed/attributed review verdict: `PASS`, `PASS_WITH_LIMITATIONS`, or `FAIL`. Hash checks alone are not an independent numerical audit. If reviewer finds critical issues, permit at most two tightly scoped engineering correction passes followed by a fresh review. Do not broaden into feature/model searches.

### Gate 7 — Final decision and handoff

Produce:

- `EDA/Final_Report/Phase35_ML_Research_Infrastructure.md` — executive summary, architecture map, actual files changed, contract table, gating outcomes, synthetic demo, tests and skipped tests, numerical audit example, risks, legacy limitations, independent review, next steps.
- `reports/figures/YYYY-MM-DD_HH-mm-ss_phase35_ml_research_infrastructure/` — machine-readable reuse/build map, versioned schema examples, synthetic fixture plan and run, audit trail, hashes, reviewer report, run manifest, reproduction commands.
- Updated `EDA_MISSION.md` checkpoint by Chief only.
- Optional CLI subcommands only when naturally fitting existing CLI: `quant experiment plan validate`, `quant experiment register`, `quant experiment verify`, `quant experiment replay --fixture-only`, `quant experiment list`. Use actual package conventions; don't fabricate commands that don't run.
- Summary table classifying: built; reused; deliberately deferred; blocked by evidence.

Decision choices:
- `ML_RESEARCH_INFRASTRUCTURE_READY_FOR_SYNTHETIC_USE` — schemas, registry, synthetic replay, reviewer and tests meet acceptance gates.
- `ML_RESEARCH_INFRASTRUCTURE_PARTIAL` — useful foundation delivered but some gates incomplete; list blockers.
- `ML_RESEARCH_INFRASTRUCTURE_INTEGRITY_FAILURE` — contract, state-machine, provenance, or synthetic replay integrity fails; no readiness claim.

These are **engineering** decisions; Phase 34's `NO_DISTINCT_MODEL_HYPOTHESIS_SUPPORTED` remains unchanged. No live predictive protocol or real-data model execution is approved by this phase.

## Coordination and loop discipline

Chief coordinates bounded subagents with non-overlapping responsibilities; agents may run parallel read-only inventory, schema review, and test design. Chief alone integrates changes, writes `EDA_MISSION.md`, and signs the final decision. Preserve subagent findings, dissent and unresolved issues. Allow no more than two targeted verification-fix loops, with explicit issue IDs and regression tests for each fix. Do not create multiple interchangeable agent memory files.

## Success definition

The finished system should make a future separately authorized offline research attempt **auditable before the first fit**, reproducible from frozen inputs, honest about uncertainty and data provenance, and resilient to the exact failure classes exposed in Phases 28–34. A negative result must be just as first-class and reproducible as a positive one. Stop when these engineering gates are met or when the actual missing dependency is documented—not when an attractive backtest is found.

**Execute Phase 35 now within these boundaries. Do not ask for further confirmation for ordinary engineering steps. No model search, new empirical inference, database ingestion, forecasting, or trading.**
