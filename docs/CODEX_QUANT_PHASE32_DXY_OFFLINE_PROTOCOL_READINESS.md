# Codex Master Goal — Phase 32: DXY Native Variance Offline Research Readiness

> **Invocation:** `$chief-of-staff`  
> **Phase:** 32 — Protocol preparation only, no model execution  
> **Predecessor:** Phase 31 `CONDITIONAL_PROTOCOLS_TIMING_OR_QUALITY_PENDING`  
> **Primary candidate:** `DX-Y.NYB` in PostgreSQL `market_prices`, labelled `yfinance`, 2,514 observations in Phase 31 inventory (re-check live snapshot)  
> **Aim:** Produce one defensible, independently reviewed, *bounded exploratory offline* study protocol, or a precise evidence-backed BLOCKED result. Never force PASS.

## 0. Mission and non-negotiable boundaries

Use `$chief-of-staff` to orchestrate specialized subagents with clearly separated responsibilities. **`EDA_MISSION.md` is the only shared agent memory/checkpoint, and only the chief may write it.** Delegate narrow tasks and collect results back through the chief. Use `src/quant/eda/` and existing code/contracts when possible; do not create duplicate research frameworks.

The scheduled Airflow/ingestion verification remains paused as an independent infrastructure track. Do **not** trigger Airflow, fetch providers, modify PostgreSQL, open/write Phase 21 or Phase 24 forecast ledgers, commit forecasts, mature targets, run feature search, train/refit models, tune hyperparameters, bootstrap model comparisons, or compute predictive QLIKE results in this phase. No new model family may be introduced for execution.

PostgreSQL is the **sole source of real market observations**, in `REPEATABLE READ, READ ONLY` transactions. Synthetic fixtures may test code contracts only; never use synthetic outcomes as empirical findings. Existing reports and artifact files supply *provenance and prior-study context*, not new real observations.

Differentiate:
- **Exploratory offline/date-label study:** can proceed with explicit unverified provider/session/PIT assumptions if the causal ordering and data contracts are internally coherent and reviewers approve those caveats.
- **Prospective, authenticated PIT, independent holdout, production, or trading claims:** remain prohibited until independently verified. Do not silently turn these limitations into a blanket blocker for classroom offline exploration.
- Missing data identity/target mapping, reproducible source fingerprint, or leakage-safe fold definitions **are actual protocol blockers** even for offline work.

## 1. Required inputs and historical reconciliation

Read the **actual** files before changing anything:
- `EDA_MISSION.md`
- `EDA/Final_Report/Phase31_Multi_Asset_Research_Expansion.md` and its run manifest
- `EDA/Final_Report/Phase27_Feature_Readiness.md`
- `EDA/Final_Report/Phase28_1_Protocol_Reconciliation.md`
- `EDA/Final_Report/Phase28_2_GSPC_Variance_Execution.md`
- `EDA/Final_Report/Phase29_2_Independent_Evidence_Certification.md`
- `EDA/Final_Report/Phase30_Model_Failure_Attribution.md`
- Existing feature registry, causal dataset, target, calendar, and fold helper modules, plus any already-frozen protocols.

Reconcile exactly which feature families were previously tried, including XAUUSD and ^GSPC negative results; distinguish a new **asset-specific estimand** from repackaged model/feature searches. Preserve historical decisions. Do not reuse Phase 28.1's misleading 'six feature panel' interpretation; six readiness rows were two families × three horizons while the actual ^GSPC panel contained four named inputs. DXY panel must have exact *unique* feature IDs, not matrix-row counts.

## 2. Agents / division of responsibilities

1. **Source and identity agent:** live schema, provider labels, symbol alias, frequency/date semantics, nulls, OHLC coherence, duplicates, lineage and assumptions.
2. **Target/feature agent:** minimal target and feature contract; exactly prior-observation-safe definitions and lookbacks.
3. **Chronology/fold agent:** native observation sequence, complete folds, purge/embargo, timestamps, and cutoff feasibility.
4. **Evidence/dedup agent:** compare Phase 9–31 negative results, feasible scientific questions, multiplicity and candidate eligibility.
5. **Skeptical independent reviewer:** receives frozen artifacts, independently checks math and split/key consistency, does not author the protocol; report conflicts explicitly.
6. **Chief/integration:** sole writer of `EDA_MISSION.md`, preserves worktree, creates versioned outputs, adjudicates PASS/BLOCKED.

Agents may inspect disjoint files concurrently but **all database queries must be strictly read-only**; coordinate a consistent snapshot strategy for comparisons and record whether metadata and any actual-price reads share one repeatable-read transaction. No agent writes into shared reports from another agent.

## 3. Gate A — Source identity, quality and snapshot preflight

Before any derived target or features are constructed:

- Inspect live PostgreSQL schema and relevant non-target metadata using read-only SQL. Verify source table, asset-id value `DX-Y.NYB`, reported provider, stored provider symbol/interval (if any), timezone/date label type, duplicated dates, price basis/adjustments (if knowable), row count, start/end date, missingness, nonpositive/invalid/OHLC-incoherent values, gaps, observed changes, and ingestion timestamp *semantics*.
- Distinguish **observed labels** from authenticated identity. The Phase 31 inventory says the Yahoo-style DXY label lacks verified provider symbol, interval, session, completion and availability clocks; do not invent `DXY`, `DX-Y.NYB` equivalence, ICE index identity, UTC closes, 1d provider interval, or certified release times.
- Use one bounded frozen `REPEATABLE READ, READ ONLY` PostgreSQL snapshot for eligible schema/key/close-data checks. Capture `txid_current_snapshot()` or appropriate transaction-snapshot identifier, query timestamp and UTC wall clock, row count, ordered date-key SHA-256 and *canonical ordered close-value SHA-256*. Document canonical serialization (date normalization, numeric format, null policy, ordering, encoding and digest procedure) with a reproducible verification script. A PostgreSQL snapshot ID alone is **not** a durable historical dataset fingerprint.
- Recheck any existing raw/provider identity metadata from repository without a new provider fetch; identify missing source identity fields as `OBSERVED_UNVERIFIED` rather than filling them with guesses.
- Do not leak or persist unnecessary raw OHLC rows into reports/artifacts. Record aggregates, hashes, sample-count contracts, and code only, consistent with user-provided academic warehouse permissions.
- Gate A must fail closed on schema/identity ambiguity that prevents consistent *internal instrument mapping*, duplicate date keys not deterministically resolvable, incoherent observed prices, or non-reproducible snapshot fingerprint. Unverified external provider/time provenance can remain a **limitation** for exploratory date-label research.

**Deliverable:** `source_contract.json`, `source_fingerprint.json`, concise `source_quality_audit.json`, exact SQL or SQL hashes, query/run evidence and unresolved-assumption ledger.

## 4. Gate B — Define exactly ONE primary research question and targets

Default candidate: **Can a fixed, causal OHLC-only panel improve forecasts of DXY close-to-close cumulative realized variance over a frozen fixed reference baseline on this historical development snapshot?** Treat it as an *unverified hypothesis*, not an implied positive finding. If pre-existing assets/feature restrictions make this scientifically or computationally incoherent, document why; do not invent a signal.

Define precisely:
- Native ordered observation index `t`, where `C[t]` is the observed close at the forecast origin and `r[t] = ln(C[t]/C[t-1])`.
- Primary target `RV[t,h] = sum_{j=1..h} r[t+j]^2` for predeclared horizons **h = 1, 5, 20** only if each has sufficient fold support (else record infeasibility, do not silently change).
- RV is **cumulative variance**, not its square-root volatility or annualized estimator. State units and why h=1/5/20 are comparable *within* but not naively *across* horizon.
- Date label is an assumed native bar ordering, not proof of verified close time, completed-bar release or provider PIT.
- Define the forecast origin information set (only observations up through `t`, or strictly prior `t-1` when the feature contract says so). For multi-step forward targets, enforce `t+h` existence, no mixing with current/past observations, no overlap contamination across train/test splits.
- Define a fixed positive prediction floor and exact QLIKE formula **before** any model execution, with target support, zero handling, finite checks, and per-horizon metrics. Borrow a historical numeric convention only if the target scale and protocol justify it; clearly identify reuse, not automated optimization.

**Deliverable:** machine-readable `target_contract.json` and a human-readable mathematical statement with edge cases and explicit information-cutoff semantics.

## 5. Gate C — Fixed feature panel, not feature search

Audit the real feature registry and select **the smallest defensible OHLC-only feature set** available from the source snapshot and causal feature engine. Consider the prior `squared_return`, `realized_variance_5`, `realized_variance_20`, `volatility_of_variance_20` contracts solely as initial candidates, not automatically approved DXY identities. Use 0–4 **unique** named inputs; if no internally valid panel exists, BLOCK instead of inventing new feature families.

For every proposed feature, specify:
- Stable unique feature ID and formula; exact source columns and code pointer.
- Information available at forecast time, strict-prior or same-completed-bar assumption, lag/lookback/warm-up, missingness, imputation/normalization policy.
- Feature-to-target leakage guard, day-label versus session assumption, fold-local transformations, numerical finite checks and identity hash.
- Degree of overlap with historic XAUUSD/^GSPC trials and why it represents a distinct asset-specific protocol, not positive selection from repeated data mining.

Any standardization/imputation must be **fit within training folds only**. Disallow VIX, other assets, CPI, yields and COT as predictors for this initial DXY-only protocol because publication, session and cross-market timing is unresolved. Use no target-derived future statistics as input.

**Deliverables:** `feature_panel_contract.json`, `feature_readiness_matrix.csv`, `feature_lineage.json`, and tests for perturbing *future* rows while keeping origin features invariant.

## 6. Gate D — Freeze folds, baselines, and a bounded model protocol

Design, record and verify **exact** outer and inner chronological fold boundaries based on the frozen observed date keys (not just percentages). For each horizon provide:
- first/last eligible origin, warm-up count, total available origins, target-end eligibility;
- precise outer train/test origin start/end date+index, test row counts, inner tuning folds if any;
- purge requirement preventing training targets from overlapping a later test origin or evaluation period, embargo only where causally justified;
- informative row counts, missing-feature exclusions and why each fold remains feasible;
- deterministic ordering and no random shuffling or post-hoc adjustment.

Freeze at most **one simple candidate** already supported by repository code (e.g. Ridge) and reference baselines such as training mean, rolling variance and fixed EWMA(0.94) *only if the actual existing protocol supports them*. Do not treat EWMA(0.94) as previously validated for DXY. No performance measurement or parameter search in Phase 32. If tuning is allowed later, freeze alpha grid, tie-breaking, inner-fold scoring, forecast positivity transformation and compute budget beforehand.

Specify exact sample alignment across models, metrics (QLIKE and optional prespecified secondary diagnostics), paired loss comparison, fold aggregation, block-bootstrap specification including deterministic RNG/block length/seed/multiplicity and a single preregistered decision gate. Count the number of candidate-versus-baseline hypotheses before execution; do not retrofit significance thresholds to observed performance. Record limits of no untouched holdout and repeat development-data inspection.

**Deliverables:** `fold_contract.json`, `model_comparison_contract.json`, `experiment_budget.json`, all with canonical hashes. Never perform a fit, estimate predictive effects, score targets or calculate QLIKE in Phase 32.

## 7. Gate E — Independent adversarial protocol review

Once all drafts and contracts are frozen, assign a separate reviewer to rederive target alignment, cross-validation leakage protection, panel identity and exact counts from the contracts and safe snapshot metadata, without copying the chief's gate result.

The reviewer MUST check:
1. Source key and canonical close digest methods are reproducible and immutable within the declared snapshot.
2. Observed label is not misrepresented as verified DXY provider/venue/interval or PIT.
3. The target uses h *subsequent* native observations and requires sufficient future rows only at **offline execution**, not at forecast origin.
4. Features cannot incorporate future or test-fold information; fitted transforms remain train-local.
5. Purge, embargo and train/test dates/counts are exact and consistent with target-end indices.
6. `feature ID count != feature × horizon readiness row count`; verify true IDs and formulas.
7. Negative historical studies are preserved and are not presented as independent evidence of this asset's effect.
8. Model/baseline comparison and multiple-testing rules are frozen before labels/results are inspected.
9. Source and fold contracts can be validated independently from preserved evidence.
10. No unauthorized changes to ledgers, Airflow, historical artifacts or repository state.

If review fails, allow **one bounded correction cycle for contract inconsistencies only**, then independent re-review. Do not relax thresholds or manufacture additional features to force PASS.

**Deliverable:** `independent_gate_a_review.json` with testable pass/fail conditions, exact evidence references, reviewer limitations and signature/hash of reviewed protocol.

## 8. Synthetic verification and reproducible run artifacts

Implement focused **synthetic-only** tests where coverage is missing:
- Unique keys, shuffled order and duplicated dates fail closed.
- Native observation target indexing for h=1/5/20; boundary and warm-up conditions.
- Future close perturbation leaves historical origin features unchanged.
- Train/test purge prevents overlapping target windows; exact fold-date/count invariants.
- Missing or nonfinite features/targets; zero/negative/NaN price validation.
- Canonical snapshot SHA procedure stable across repeat reads/serialization.
- Mismatch in source schema/date-key/close-value fingerprint stops any subsequent study.
- Dry-run CLI/protocol review never fits a model or queries labels unintentionally.

Run the focused test suite, appropriate existing regression tests, compilation, CLI help and `git diff --check`. Run the full suite if practical and report exact executed counts; never claim tests that were not run. Capture original Git HEAD, dirty-worktree summary and added/modified file list without reverting or overwriting pre-existing work.

Use one timestamped directory:
`reports/figures/YYYY-MM-DD_HH-mm-ss_phase32_dxy_offline_readiness/`

Store report-supporting, non-raw-data artifacts, each with SHA-256, byte-size, schema/version and source-code identity. Add a `run_manifest.json` verified by an independent pass. Record read-only SQL executed, even if zero. If source fingerprints cannot be computed safely, mark them missing rather than replacing with an assumed value.

## 9. Mandatory final deliverables and verdict

Write the comprehensive report:
`EDA/Final_Report/Phase32_DXY_Offline_Research_Readiness.md`

Report sections:
1. Executive decision (specific PASS/BLOCKED reason)
2. Evidence provenance and Phase 31 issue reconciliation
3. Live DXY source identity/data quality and snapshot digests
4. Target formula, eligible row counts and native-order assumptions
5. Fixed feature panel with exact formulas/IDs and readiness matrix
6. Outer/inner fold table with exact index/date/count/purge
7. Frozen model, baseline, metric, multiplicity, stop and training budget contract
8. Assumptions and limitations (PIT, provider symbol, interval, close clocks, untouched holdout)
9. Independent reviewer evidence and disagreements
10. Synthetic/regression verification and manifest
11. Risks, missing evidence, separate infrastructure track, and bounded Phase 33 option
12. Explicit machine-readable stop/go decision, with file/hash references.

Allowed terminal decisions:
- `DXY_OFFLINE_PROTOCOL_READY_FOR_SEPARATE_EXECUTION` — internally consistent source/target/features/folds/model-evaluation protocol, independently reviewed, with exploratory limitations explicitly stated; **not** authorization to fit in Phase 32.
- `BLOCKED_DXY_SOURCE_OR_ALIGNMENT_CONTRACT` — actual identity, keys, source fingerprint or causal information mapping cannot be made coherent.
- `BLOCKED_DXY_FEATURE_OR_FOLD_FEASIBILITY` — no causal fixed panel or viable purged folds under frozen constraints.
- `BLOCKED_INDEPENDENT_PROTOCOL_REVIEW` — reviewer cannot certify internally consistent methodology.
- `RESEARCH_INTEGRITY_FAILURE` — artifact/protocol preservation or verification is compromised.

If PASS, Phase 33 requires **separate explicit authorization**, begins with strict snapshot/schema/key/ordered-close digest validation, and stays labelled *exploratory offline development*. Historical PIT and source clocks remain unverified and prospective commits forbidden. If BLOCKED, report the narrowest missing evidence and do not initiate any new feature search.

## 10. Final response to owner

In your final Codex message, give the terminal decision first, then exact selected **unique** DXY feature IDs, target horizons, fold sample counts/dates, frozen hashes, reviewer verdict, tests, worktree preservation, and whether anything was trained or forecast. Explicitly answer:
- Can a bounded offline DXY variance study be run without authenticated historical PIT, with caveats?
- What assumptions stop it being prospective or independently validated?
- What precise prerequisite must Phase 33 check first?

Do not claim that a draft is a result, a model is fitted, or an improvement was observed.
