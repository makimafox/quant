# CODEX QUANT — PHASE 33: DXY FROZEN OFFLINE MODEL EXECUTION

## Authority and mission

Use `$chief-of-staff` as the orchestrator for a **single bounded, exploratory offline DXY realized-variance experiment**, based exclusively on the **reviewed Phase 32 frozen protocol**, plus an independent skeptical reviewer. The Chief is the **sole writer** of `EDA_MISSION.md` (the only shared Markdown agent memory). Subagents may produce scoped artifacts/code but must not concurrently edit that checkpoint.

**Execution authorization:** This prompt authorizes this *one* Phase 33 offline attempt, **only if** the Phase 32 Gate A fingerprint and frozen protocol checks pass. It does not authorize online/prospective forecasts, deployment, ingestion/scheduler work, arbitrary model/feature search, trading, or changing earlier results. A conditional Phase 32 review is not a license to improvise missing details.

### Ground truth known from the Phase 32 completion

- Intended source: PostgreSQL `market_prices`, instrument label `DX-Y.NYB`; Phase 32 inspected **2,514 rows**, dated **2016-11-07 through 2026-11-05**. These are **expected checks**, not permission to accept a changed source.
- Four-feature panel, target mapping, purged chronological outer/inner folds, and Ridge-versus-EWMA baseline comparison were frozen and conditionally reviewed in Phase 32. **Do not infer or invent their exact feature IDs, mathematical definitions, alpha grid, split dates, loss variants, or uncertainty method from this prompt. Read the actual Phase 32 artifacts.**
- Phase 32 artifacts: `EDA/Final_Report/Phase32_DXY_Offline_Research_Readiness.md` and `reports/figures/2026-11-09_15-36-00_phase32_dxy_offline_readiness/`.
- Source/provider/product identity, session completion, historical availability/PIT, and independent untouched holdout are unauthenticated. A clean offline study must remain classified **exploratory development-sample evidence**.
- Phase 28.2 ^GSPC historical decision stays `BOUNDED_OFFLINE_NEGATIVE_RESULT`; Phase 29.2 independently certified saved QLIKE calculations; Phase 30 is descriptive attribution. Do not reuse results as DXY validation or open the archived ledgers.
- Airflow/scheduler and ingestion remediation are paused. Do not access or modify those systems.

## Research integrity invariants

1. **Preflight first, fail closed.** Before any feature or forward-label construction, model fit, prediction, scoring, or target-based inspection, validate protocol identity, source schema and **ordered keys and close-value fingerprint** against the exact Phase 32 specification.
2. The live source is queried **read-only**, in a coherent `REPEATABLE READ, READ ONLY` transaction/snapshot. No DDL/DML, no writes to warehouse, no provider fetch or alternative empirical source. Keep raw market observations out of artifacts unless the already-frozen contract explicitly requires a privacy-safe derivative. Retain only permitted hashes, metadata, and vetted forecasts/results.
3. **Never silently substitute** a changed row count, date range, snapshot ID, asset symbol, feature definition, cutoff, fold, model, seed, baseline, clipping rule, comparison gate, or metric. If incompatible or underspecified, stop with `BLOCKED_PROTOCOL_OR_SOURCE_MISMATCH` and produce a read-only forensic report.
4. Predictions at origin `t` may use information available through the explicitly frozen information cutoff only. Future realized variance uses subsequent native observations per frozen formula. A date label is *not* authenticated availability: report this limitation, and enforce all strict-prior joins/lag rules that the protocol actually contains.
5. Exactly the **four frozen feature identities** and only frozen baseline/candidate models. No added features, candidate families, post-hoc hyperparameters, selective fold deletion, alternative target definitions, or early-stop tuning in response to observed results.
6. Precompute **no global scalers, imputers, rank transforms or feature selectors** using evaluation data. All learned transformations fit within the relevant training fold; nested model tuning is strictly inside the outer training window, with horizon-sensitive purge/embargo as frozen.
7. Compute variance predictions on a **positive, common horizon-specific scale**, with exactly the frozen epsilon and permitted transformations. No ad hoc target changes or hand-adjusted clipping to improve QLIKE.
8. Preserve Phase 21 and Phase 24 ledger state **without opening or writing SQLite**. If the protocol requires a preservation check, use read-only file metadata/hash against recorded anchors and explicitly distinguish byte hash from logical ledger certification.
9. Original studies, reports, manifests, forecasts and original source code copies are immutable; new Phase 33 outputs belong in a new timestamped folder. The worktree may be dirty: do not clean, reset, commit, or overwrite unrelated changes.
10. Do not claim independent holdout validation, causal predictive effects, source authentication, live-trading performance, or general superiority from exploratory development data.

## Mandatory orchestration

Chief may delegate parallel **non-mutating** preflight tasks: (a) Phase 32 protocol extractor, (b) source/fingerprint contract auditor, (c) split/time-leakage reviewer, (d) statistical and QLIKE protocol reviewer, (e) preservation/reproducibility auditor. Ensure strict separation between the **execution producer** and the **independent numerical reviewer**. No agent may begin labels/models before Gate B PASS.

Establish an explicit evidence index and decision log in the new run folder, referencing exact original paths, hashes, code lines, reason codes and discrepancies. Update `EDA_MISSION.md` only through the Chief, with a concise terminal checkpoint.

## Gate A — Frozen protocol identification (NO EMPIRICAL FIT)

1. Locate the Phase 32 signed/conditionally approved protocol, schema/source contract, feature registry references, target contract, exact outer and nested fold contract, metric and uncertainty specification, research gates, reviews, and manifests.
2. Verify SHA-256/size of all required source artifacts; distinguish artifact-file hash, embedded canonical protocol digest and dataset fingerprint.
3. Produce `protocol_lock.json` listing exact four feature IDs/formulas/lookbacks and info-set cutoff; forecast horizons; native observation rules; target definitions and units; Ridge transformation/scaling/alpha/selection; EWMA formula/initialization; training and evaluation lengths; fold dates/counts/purge; numerical floors; QLIKE formulation; paired inference/bootstrap/seed/multiplicity and research decision thresholds.
4. If Phase 32 did **not** specify an executable methodological detail, do not adopt Phase 28.2 defaults without authorization. Explain missing detail and block. If Phase 32 contains a reviewer condition, make the required condition explicit and check it now.
5. Independent reviewer signs Gate A from the actual frozen artifacts, not from a reconstructed or newly chosen protocol.

**Output:** `gate_a_protocol_review.json`, protocol lock, dependency hashes. **FAIL => stop.**

## Gate B — Live PostgreSQL source fingerprint (NO FEATURES/TARGETS YET)

Within `REPEATABLE READ, READ ONLY`:

1. Confirm schema/type/uniqueness/nullability relevant to Phase 32, exact source table and instrument row selection; verify count, min/max date, duplicated native keys, missing/nonfinite/nonpositive close values, and applicable native ordering semantics.
2. Recompute **the exact frozen date-key hash** and **ordered-close-value SHA-256** with the same canonical serialization, precision, separator/null policies, and ordering as Phase 32. Include any additional source contract digests Phase 32 requires. Snapshot ID alone (`777:777:` historically) is **not** proof of value equality and need not equal a new connection's snapshot identifier.
3. Compare each digest to **the actual expected digest in the Phase 32 artifact**, with exact (not approximate) equality; do not invent missing expected values. Keep the transaction open for subsequent permitted operations or use a documented snapshot-consistent mechanism that avoids a TOCTOU gap. If cannot maintain a consistent snapshot, stop.
4. Do not compute forward returns, variance targets, feature matrix, model predictions, QLIKE, or look at future label values until every check passes.

**Output:** `gate_b_source_fingerprint.json` with expected/actual hashes and mismatch diagnostics that do not expose unnecessary raw rows. On failure `BLOCKED_PROTOCOL_OR_SOURCE_MISMATCH`; terminate before Gate C.

## Gate C — Causal dataset, target and fold-contract proof

Only after Gate B PASS:

1. Build the four exact frozen causal features, maintaining calculation order, lagging and finite/missingness rules. Validate sample-origin cutoff and source-to-feature lineage; assert feature/target digests if frozen.
2. Build future cumulative realized variance per frozen definition and `h` (do not confuse variance with its square root or annualize without frozen authorization): `RV[t,h] = sum_{j=1..h} (ln(C[t+j]/C[t+j-1]))^2` using the **native sorted observation order**.
3. Materialize (or calculate without persistence) exact outer/inner fold membership and horizon-aware purging. Verify no training label window crosses the corresponding validation/test origin, no scaler is fit beyond its training fold, no overlap leak from nested splits, and consistent baseline/candidate origins.
4. Compare key counts, fold identity ranges, row coverage and all contract hashes with Phase 32. If Phase 32 expected counts/dates are absent, stop rather than derive opportunistic fold dates from observed labels.
5. Preserve only allowed metadata, keyed prediction/target table and result summaries, with sensitivity of future-label reuse documented. Label which data was previously inspected versus prospective (none presumed independently held out).

**Outputs:** `gate_c_causal_contract.json`, fold membership/hash proof, testable feature/target metadata. **FAIL => stop before training.**

## Gate D — One frozen execution

1. Execute only the prescribed Ridge versus EWMA comparison for each of the frozen horizons. Use fold-local fitting and nested tuning **only if specified in the frozen protocol**. Record parameters, chosen alpha per outer fold, scaler provenance, RNG state/seed, fit count, and numerical safeguards. Forecast targets must share exact keys and target values across both models.
2. No additional models or adaptive retries. Infrastructure retries only when necessary and proven not to alter semantics; capture and identify failed attempts.
3. Save a keyed forecast/evaluation table (at minimum: horizon, outer_fold, origin_date, target_end_date, actual_rv, ridge_forecast, ewma_forecast, ridge_qlike, ewma_qlike, paired_delta), using round-trip-safe float formatting and exact composite-key uniqueness. Preserve input hashes and code/runtime environment metadata.
4. Generate no performance claims until arithmetic and the independent review gates complete.

**Outputs:** `paired_forecasts.csv`, `fold_metrics.csv`, `model_results.json`, `gate_d_execution.json` (filenames can match existing conventions if Phase 32 specifies them).

## Gate E — Frozen statistics and conservative interpretation

1. Compute row-level QLIKE using **the frozen formula** and floor; cross-check Ridge versus EWMA on exactly matched keys and equal target values.
2. Aggregate by horizon and outer fold, with frozen pooling/weights. Recompute paired mean loss differences and uncertainty using exact frozen bootstrap/block/seed/multiplicity/inference procedure; report all intervals and their definitions (including which bound a gate uses).
3. Evaluate only the **preregistered** gate(s). State whether candidate improvement is supported, not supported, or indeterminate; don't label a negative mean as sufficient evidence of robust superiority without relevant intervals and protocol rules.
4. Post-hoc diagnostics, if absolutely necessary to explain data integrity, must be separately labeled and must not create a second selection pass. Do not reuse Phase 29 quarantined placeholders as empirical evidence.
5. Differences across horizons are not independent samples; do not pool QLIKE across targets/assets as though they had identical scales.

**Outputs:** `gate_e_statistics.json`, paired statistics, frozen gate verdict.

## Gate F — Executable independent reviewer and final audit

The skeptical reviewer must **actually inspect rows and recompute numeric results**, not merely inspect hashes or assert a review passed:

1. Independently implement QLIKE (do not import the production scorer) and verify every Ridge and EWMA row score and paired delta against saved values at the frozen `1e-12` tolerance **if that is the frozen Phase 32 rule**; otherwise use its exact tolerance. Do not loosen it post hoc.
2. Independently reconstruct fold and pooled means and the frozen bootstrap/inference results. Where exact bootstrap replicate equality cannot be expected because runtime or resampling implementation is not frozen, report precisely whether the recorded method, seeds, bounds, and tolerance support certification; do not claim exact reproduction without evidence.
3. On any mismatch, capture **first mismatching key, expected/actual, absolute/relative difference, sample count, software/code hash, and traceback**; stop dependent analyses. **Never create populated placeholder diagnostic files after a failed gate**.
4. Verify source/contract/code/result hashes, test suite and generated manifest, error-free compile, CLI smoke/help, `git diff --check`, and no unauthorized database writes, ledger access, or historical edits.
5. Record verified artifact count and SHA-256/size; save executable independent reviewer code and environment lock/provenance. If any uncommitted worktree change is required for a legitimate test or implementation, inventory and isolate it; do not mutate or reset unrelated files.

**Outputs:** `gate_f_independent_review.json`, independent replay code, test results, immutable run manifest.

## Required evidence deliverables

Create a timestamped folder:

`reports/figures/YYYY-MM-DD_HH-mm-ss_phase33_dxy_frozen_offline_execution/`

Write a comprehensive final report at:

`EDA/Final_Report/Phase33_DXY_Variance_Offline_Execution.md`

Report sections:

1. Executive decision and exact scope / why execution did or did not happen.
2. Phase 32 protocol identity and any reviewer conditions (all real paths and hashes).
3. Read-only PostgreSQL Gate B expected-vs-actual source fingerprints, transaction/snapshot semantics.
4. Exact four features, target definition, horizons and information cutoff.
5. Fold table with native dates, row counts, embargo/purge and inner/outer tuning proof.
6. Models run, configs, numerical floors, fitting counts and training-local transforms.
7. Matched Ridge/EWMA results by horizon and fold, QLIKE differences, intervals, research gates.
8. Independent row-level QLIKE and bootstrap certification (or precise blocker).
9. Dataset/PIT/timing/selection and multiple-testing limitations.
10. All tests, SHA-256 manifest and preserved ledger status.
11. Explicit research decision and minimal non-adaptive next step.

The Chief alone updates `EDA_MISSION.md` with the protocol IDs, output folder, terminal decision, results or blockers and outstanding limitations. Communicate a concise result in the Codex conversation without forcing a user to open files.

## Decision vocabulary

- `BLOCKED_PROTOCOL_OR_SOURCE_MISMATCH`: Gate A/B fails or required protocol parameter is missing; no feature/target/model evaluation permitted.
- `BLOCKED_CAUSAL_OR_FOLD_INTEGRITY`: Gate C failed; no model fitting permitted.
- `EXECUTION_FAILED_OR_REPRODUCIBILITY_UNCERTIFIED`: execution or Gate E/F did not satisfy frozen verification; report exact evidence, preserve provisional artifacts but never certify them.
- `BOUNDED_OFFLINE_IMPROVEMENT_SUPPORTED`: all gates pass and candidate passes the **actual frozen** improvement criterion; *exploratory only*.
- `BOUNDED_OFFLINE_NEGATIVE_RESULT`: all gates pass and frozen criterion rejects improvement.
- `BOUNDED_OFFLINE_INCONCLUSIVE`: all gates pass but the frozen comparison is indeterminate.

**Do not force one of the final three conclusions when a gate failed. Historical source completeness, source timing/PIT and genuinely untouched holdout remain unverified regardless of the observed offline result.**

## Final instruction

Start with Gate A and Gate B. **Do not derive data or train anything unless both have documented independent PASS results.** Finish the authorized one-shot study if gates permit, or stop and return precise blockers and evidence. No change to earlier phases, no unbounded research loop.
