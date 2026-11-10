# Codex Goal — Phase 28.2: Frozen-Protocol ^GSPC Variance Study Execution

## Operator invocation

Use `$chief-of-staff` to orchestrate this **single, bounded, auditable offline execution**. Proceed from the approved Phase 28.1 Gate A contract; do not redesign or expand the study. Work to completion within this invocation where feasible. If any mandatory gate cannot be verified, **fail closed**, report the specific blocker, and do not proceed to target construction, fitting, or scoring.

## Authorized scope and context

- Phase 27: `FEATURE_PROTOCOL_READY_FOR_BOUNDED_OFFLINE_STUDY`, a draft for one exploratory `^GSPC` variance study.
- Phase 28: `BLOCKED_PROTOCOL_INCOMPLETE` because four draft inputs were conflated with six readiness matrix rows.
- Phase 28.1: **`PHASE28_PROTOCOL_READY_FOR_BOUNDED_OFFLINE_EXECUTION`** following an independent Gate A review. This prompt authorizes **execution of that frozen, bounded, offline protocol only**, conditional on reproducible source and fold checks.
- Source: existing PostgreSQL warehouse, **read-only** for empirical market observations. No providers, external downloads, new ingest, scheduler interactions, warehouse writes, or trading actions.
- Historical PIT, session clocks, provider availability, and independent holdout status remain unverified. Results must be labeled **exploratory development-sample evidence**, even if predictive improvements are observed.
- Phase 21 ledger: preserve original bytes, SHA-256 anchor beginning `657f679a` and ending `d509d72`, chain-head anchor beginning `289edc73` and ending `47cfa63`, three forecasts pending. Phase 24 ledger: absent. Do not open/modify/score/commit either ledger.
- The repository worktree is already dirty. Do **not** discard or overwrite existing changes, commit, reset, clean, or rewrite prior reports/protocols.

## Critical authoritative artifacts (read before coding or querying)

1. `EDA_MISSION.md` — only shared agent memory; **chief-of-staff is sole writer**.
2. `EDA/Final_Report/Phase27_Feature_Readiness.md` and associated Phase 27 source artifacts.
3. `EDA/Final_Report/Phase28_GSPC_Variance_Offline_Study.md` — previous stopped Gate A and mismatch audit.
4. `EDA/Final_Report/Phase28_1_Protocol_Reconciliation.md`.
5. `reports/figures/2026-11-09_09-55-25_phase28_1_protocol_reconciliation/` — exact approved protocol, signed/reviewed Gate A record, source fingerprint algorithm, schema check specification, full fold dates/counts/purge/embargo, manifests, and hashes.
6. Existing study code and existing tests under `src/quant/eda/` and `src/quant/models/`.

If documents disagree, do not silently choose one. Treat the **approved Phase 28.1 machine-readable frozen contract and its verified hashes** as execution authority; list inconsistencies and stop if they affect empirical execution. Do not invent missing fields, thresholds, split dates, baselines, model configurations, tuning grids, CI procedures, or adjudication rules. If an approved element is absent or underspecified, return `BLOCKED_PROTOCOL_INCOMPLETE`.

## Non-negotiable frozen definitions

### Asset / feature panel

Asset: `^GSPC` only; native ordered observations, not naive calendar-day stepping.

Exactly four approved input feature IDs:

1. `squared_return`
2. `realized_variance_5`
3. `realized_variance_20`
4. `volatility_of_variance_20`

Use **exact formulas, strictly available lags, window inclusion rules, fill rules, and causal alignment from Phase 28.1**. Never replace definitions with approximate textbook interpretations. Six Phase 27 readiness rows mean **two feature families × three horizons**, not six distinct features. Do not add VIX, cross-asset, macro/COT, price-action, experimental regimes, or extra features to this execution. If protocol contains any source-specific strict-prior validation, implement and test it only as written.

### Target

For h ∈ {1, 5, 20} subsequent *native* observations:

`RV[t,h] = Σ_{j=1}^{h} [ln(C[t+j] / C[t+j-1])]^2`.

This is cumulative **realized variance**, not square-root realized volatility. Target values are not known at forecast origin. Compute targets only **after the entire source verification gate passes**. Ensure positive predictions for QLIKE in the exact frozen manner; do not silently clip or stabilize in a way not permitted by protocol.

### Source fingerprint anchors

- Metadata-only Phase 28.1 repeatable-read snapshot reference: `777:777:`. **Do not mistake this transient PostgreSQL snapshot identifier for a durable immutable dataset version** or expect a new transaction to reuse it.
- Frozen `^GSPC` ordered date-key SHA-256: `db306fe4d60067d9d00f85968c5cdee9c90dbb904728ad79a90159cd5eb43bf1`.
- Schema, sorting, serialization/canonicalization, and **ordered close-value digest procedure**: read the approved Phase 28.1 contract. A close-value digest expected value, if documented, must be compared verbatim; if the approved reference procedure specifies a newly computed digest as a pre-execution freeze, compute it **before** deriving features or targets, persist and seal its value alongside the approved contract, and obtain a separate independent check. Do not assert that matching dates alone proves identical prices.
- Use one consistent read-only, repeatable-read snapshot for verification and all permitted downstream calculations; log transaction/snapshot identity and data provenance accurately. If a fresh read-only transaction cannot reproduce frozen source keys/schema/close values, **stop** and report `BLOCKED_SOURCE_FINGERPRINT_MISMATCH`.
- Do not expose raw market rows in unrestricted logs or reports; record controlled aggregate metrics, approved hashes, counts, and minimal evidence instead.

## Execution plan: strict sequential gates

### Gate B — Protocol/source integrity (NO targets, fits, losses)

- Inventory exact Phase 28.1 approved contract, hash, review sign-off, feature IDs, target/horizon definitions, baselines, candidate family, fold specification, bootstrap/uncertainty specification, metric aggregation, decision thresholds, and all sample eligibility rules.
- Confirm no conflict between prose and machine-readable sources. Verify all prerequisite files' SHA-256 and original manifests.
- Read the PostgreSQL schema and input ordering **read-only**; validate expected columns, symbol identity/provider/interval metadata, uniqueness, ordering, OHLC integrity where specified, ordered date-key SHA, and ordered-close digest using the **specified canonical algorithm**.
- Materialize no target or test-label data yet. Verify all phase-specific dataset hashes and store the current run's source identity evidence without changing the preexisting contract.
- Independently audit Gate B (reviewer separate from implementer). Emit explicit `GATE_B_PASS` or `GATE_B_BLOCKED` with reason codes.
- If blocked, stop all empirical work and produce an evidence-indexed blocked report.

### Gate C — Causal dataset / fold realization

Only after Gate B passes:

- Construct fixed four-feature input matrix with strict feature information cutoff at each origin. Recompute causally from approved source values; verify lookbacks and absence of future information in each row.
- Construct target `RV[t,h]` for each approved horizon only when the h future native observations exist. Do not use those targets for feature tuning, discovery, or redefinition.
- Realize **exact frozen outer and inner fold date boundaries, observation counts, purges, embargo, eligibility criteria**. Do not silently adjust boundaries to fit the changed data; stop on mismatch.
- Distinguish `feature availability at t`, `forecast origin t`, future target interval and fold boundary. Prove no overlap/purge violation or training leakage across each h.
- Any preprocessing, standardization, numerical selection, imputation and hyperparameter decisions must occur **inside the training partition only**, using the preapproved plan. If design details are missing, stop before fit.
- Produce a fold-level evidence table: dates, rows, label maturity, purges, missingness, dropped rows with predefined reasons, and input/target checksums.
- Independent auditor approval required before fitting.

### Gate D — Frozen baseline and candidate training

Only after Gates B and C pass:

- Fit **only** the baseline and candidate models explicitly listed in the approved Phase 28.1 protocol; do not presume Ridge, ElasticNet, GARCH, or any model unless present in its frozen machine-readable contract. If EWMA(0.94) is the documented reference, reproduce it exactly, with the same origin cutoff as candidates.
- Use only the preregistered training windows, hyperparameters or inner-fold selection grids, seeds, variance positivity floors and horizon-specific treatment. Keep feature set unchanged.
- Capture deterministic runtime/library version, config hashes, seeds, model parameter logs, warnings, failures, and out-of-fold forecast checksums. Preserve negative and unstable results; do not quietly suppress outliers or exclude shocks.
- No fitting on outer test labels, no cross-fold refit using future labels, no global normalization, no manual post-hoc tuning, no model-family search.

### Gate E — Statistical evaluation and decision

- Compare models on **exactly paired** origins within each horizon; audit target equality, information set equality, and baseline denominators.
- Calculate QLIKE using the exact preapproved convention, scale, positivity handling, and aggregation. Lower QLIKE is better **within comparable target/horizon definitions**; do not compare raw QLIKE across different horizons as a ranking.
- Provide fold-level and pooled paired differences, preregistered uncertainty/CI procedure, familywise/multiplicity adjustment, effective observation counts, and prespecified outlier/tail sensitivity checks if listed. Do not choose a favorable test after observing results.
- Label all findings exploratory. Report `NEGATIVE`, `INCONCLUSIVE`, or `BOUNDED_DEVELOPMENT_IMPROVEMENT` using only frozen thresholds; the latter is **not** predictive validation or promotion. If preregistered criteria cannot be evaluated, say why and use a blocked/inconclusive decision rather than inventing thresholds.
- No live trading recommendation, no deployment, no new prospective forecast, no Phase 21 maturity calculation, and no later-source target reading beyond explicit approved scope.

### Gate F — Preservation, verification and reporting

- Complete focused regression/adversarial tests plus full repository suite if feasible; include actual pass/fail/skip counts (never assume previous Phase 27 numbers apply).
- Run Python compilation, CLI help checks, `git diff --check`, deterministic rerun where prescribed, manifest hash/size verification, schema/fold/label leakage checks, reproducibility checks, and artifact/figure visual inspection if figures generated.
- Check Phase 21 **file SHA without mutating SQLite**; verify expected historical anchor. Confirm Phase 24 ledger remains absent and no ledger writes occurred.
- Record `git status --short` and `git diff --stat` before and after; leave unrelated dirty worktree content intact. Do not commit without request.
- Write run artifacts to `reports/figures/YYYY-MM-DD_HH-mm-ss_phase28_2_gspc_variance_execution/`: frozen protocol copy/hash, source verification, causal dataset/fold audit, model configs, paired forecast/evaluation tables, figure outputs (if meaningful), provenance & environment, manifest, reviewer decision.
- Write a standalone `EDA/Final_Report/Phase28_2_GSPC_Variance_Execution.md`, and have **only the chief** update `EDA_MISSION.md` with decision, core findings, files, reproducibility and next action. Preserve previous reports and manifests.

## Multi-agent coordination

Use `$chief-of-staff` as principal orchestrator with focused, independently bounded roles:

- **Protocol/Provenance Agent:** verify Phase 28.1 contract, hashes, schema and source digests.
- **Temporal Dataset Agent:** implement and audit causal features/targets, native index and fold contract.
- **Model Execution Agent:** train only frozen models and log determinism.
- **Statistical Audit Agent:** paired QLIKE, uncertainty, sample alignment, negative evidence.
- **Independent Reviewer:** separately recheck Gates B/C and final conclusions; reviewer must not quietly author a new protocol.
- **Chief:** owns gate decisions, controls ordering, merges artifacts, writes sole shared `EDA_MISSION.md` and final report.

Parallelize **read-only protocol inspection and synthetic test preparation** only. Actual source-gated execution must remain sequential B → C → D → E → F. Subagents should communicate results via their task outputs; do not create competing shared-memory markdown documents.

## Stop / decision taxonomy

Choose exactly one primary final decision (and retain detailed reason codes):

- `BLOCKED_PROTOCOL_INCOMPLETE` — required frozen definitions or approvals missing/contradictory.
- `BLOCKED_SOURCE_FINGERPRINT_MISMATCH` — schema/date keys/ordered close values or provenance do not reproduce.
- `BLOCKED_FOLD_OR_LEAKAGE_INTEGRITY` — chronology, purge, embargo, info cutoff, counts or label window contract fails.
- `BLOCKED_EXECUTION_INTEGRITY` — frozen model/evaluator cannot run correctly or audit/reproducibility fails.
- `BOUNDED_OFFLINE_NEGATIVE_RESULT` — valid bounded offline execution, candidate not supported by preregistered improvement gates.
- `BOUNDED_OFFLINE_INCONCLUSIVE` — valid execution, evidence too uncertain for the preregistered improvement gate.
- `BOUNDED_OFFLINE_DEVELOPMENT_IMPROVEMENT` — valid execution, prespecified improvement gates pass **only on development evidence**; no promotion to independent validation.

A blocked state is an acceptable outcome; **do not work around a gate to produce a model score**.

## Required final response to operator

Provide a succinct evidence-based table with gate states B/C/D/E/F, exact run directory, frozen protocol hash, verified source/schema/date/close digests, model configurations actually run, per-horizon matched OOF sample counts, QLIKE and paired uncertainty (only if genuinely evaluated), all verification/test counts, Phase 21/24 preservation anchors, worktree status, primary decision, and the smallest actionable next step. Explicitly say if no target construction, model fit, or QLIKE occurred. Never describe this offline exercise as an independent holdout, PIT-verified, live/prospective, or trading-ready result.

**Begin with Gate B. Do not ask to expand scope.**
