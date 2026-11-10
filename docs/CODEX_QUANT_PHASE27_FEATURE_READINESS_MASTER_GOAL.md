# CODEX / $chief-of-staff — PHASE 27 MASTER GOAL
## Multi-Asset Feature Engineering, Target–Feature Contracts & Model-Development Readiness

> **Mission:** Decide, from reproducible evidence, which already-available and narrowly justified new *feature definitions* are engineering-ready and experiment-ready for a future bounded multi-asset offline modeling study. **Do not claim predictive validation, do not perform model selection, and do not launch Phase 28.** This is an implementation + forensic audit + protocol-design phase, not an open-ended alpha search.

## 0. Read this first — inherited decisions and constraints

Project: `quant`. Orchestrate through `$chief-of-staff`, delegating bounded work to specialized subagents when available. **`EDA_MISSION.md` is the sole shared agent-memory Markdown file, and only the chief may edit it**. Subagents return structured findings to chief; do not create competing agent-memory docs. Normal code, tests, experiment reports, manifests and output artifacts are allowed.

- Phases 9–20: extensive XAUUSD daily-return/variance feature exploration repeatedly produced negative/inconclusive results. Phase 15.3 froze the XAUUSD development sample at 2,076 observations through **2024-11-19**, exclusive cutoff **2024-11-20**; the freeze is not a cleaning exclusion. EWMA(0.94) was the strongest pooled QLIKE reference across h=1/5/20 in the evaluated volatility baseline comparison; results are development-history evidence, not independent validation.
- Phase 19.5/19.6: for 54 gap/range candidate identities, 24 were non-comparable due to constant/zero-variance vectors in early folds; 30 were comparable, but none passed continuation gates. The undefined-correlation=1 bug was fixed. Avoid repeating these trials without a genuinely new, preregistered question.
- Phase 20 decision `STOP_NO_NEW_EVIDENCE`. Phase 22/23 PostgreSQL-only multi-asset descriptive EDA did not justify a frozen predictive study. A same-date XAUUSD–XAGUSD change correlation (~0.783) and S&P–VIX (~−0.728) are **descriptive, not established lead/lag predictability**. XAGUSD has unresolved source anomaly on **2026-01-29** with approximately −0.305 log-return; preserve and quarantine. Macro/COT have observation dates but not verified publication/vintage availability.
- Live warehouse inventory at last documented snapshot: `market_prices`: XAUUSD 2,582; XAGUSD 2,582; `^GSPC` 2,513; `^VIX` 2,515; `DX-Y.NYB` 2,514. `macro_indicators`: CPIAUCSL 118 (1 null), DFF 3,653, DFII10 2,609 (110 null). GOLD COT 522 weekly. `quant_daily_features` 2,068 is **derived**; `view_gold_eda_daily` is **a view**, not an independent sample. Re-inventory current live counts, never hardcode historical counts as current fact.
- Phase 21 XAUUSD SQLite ledger has three pending h=1/5/20 forecasts; six chain records; preserve bytes/hash and append-only audit. They were committed after the labeled origin date and must not be relabeled as proven on-time prospective. Phase 24 implemented a versioned multi-asset identity contract, fixed EWMA(.94), SQLite v2 ledger scaffolding, maturity evaluator and CLI, but **no Phase 24 ledger was created** and no new forecast committed. None of the five source completion clocks is independently verified; XAGUSD remains quarantined.
- Phase 25 fixed a cleaner bug: shared XAUUSD end-date previously removed three available Nov 6 yfinance rows. Corrected code uses **per-symbol windows**. Phase 26 and follow-up goal check: fix visible in scheduler bind mount, but no confirmed post-fix scheduled ingestion/warehouse recovery. Decision remains `FIX_INGESTION_BUG_PENDING_VERIFICATION`. **Scheduler work is explicitly paused and NOT a Phase 27 task.**
- Owner authorizes academic/classroom analysis of genuine warehouse observations. PostgreSQL is the **sole source of empirical market observations** for this research phase, accessed **read-only**. It does not imply independently authenticated provider rights, PIT feed, completed-bar/session clocks, or untouched holdout. Synthetic data exclusively for deterministic software testing and stress tests, never empirical research conclusions.

## 1. Non-negotiable execution boundaries

1. **No model fitting, retraining, model-family comparison, hyperparameter search, cross-validated feature ranking, predictive feature selection, or hidden feature optimization.** Existing baselines/results may be read and summarized, never rerun as a search. Implementation-only unit tests may invoke toy estimators on synthetic fixtures if required to verify transforms, explicitly tagged synthetic.
2. **No real forecast commitment or scoring**, no Phase 21/24 ledger edits, no maturity/target queries for protected future forecast outcomes, no trading integration, no deployment, no scheduler triggering, no ingestion writes.
3. `market_prices`, macro, COT and other observed rows originate exclusively from read-only PostgreSQL. Do not quietly substitute downloaded data, vendor APIs, CSV archives, generated returns or synthetic features as empirical evidence. Derived features calculated deterministically from genuine read-only observations are acceptable; note missing clock verification.
4. No external lookup, provider fetch, cloud model calls for market data or new licensing gates. Do not misrepresent observed `ingested_at` fetcher wall-clock as provider release or DB commit time.
5. Treat **lack of PIT or independent validation as a limitation of causal/prospective claims**, not as an automatic blocker to offline descriptive engineering/readiness audits. Conversely **never manufacture availability metadata**, no implicit forward fills across publication boundaries, no same-day cross-asset joins labeled timely without session proof.
6. Preserve all historical negative results and active decisions; do not silently promote rejected families or change frozen XAUUSD Phase 15.3 definitions. Feature engineering is not synonymous with evidence of forecasting skill.
7. Be efficient: prefer static inspection of repo/artifacts/registries; run bounded, read-only data checks only when they answer a predefined audit question. Avoid repetitive aggregate EDA already completed in Phases 22–23.

## 2. Deliverables — one complete Phase 27 run

Create a timestamped run folder under:
`reports/figures/YYYY-MM-DD_HH-mm-ss_phase27_feature_readiness/`

Required:

- `EDA/Final_Report/Phase27_Feature_Readiness.md`: executive decision, evidence-indexed audit, per-asset target/feature status, defects and fixes, limitations, **Phase 28 entry contract** or explicit reasons for NO-GO.
- `feature_inventory.json` and `feature_inventory.csv`: every relevant historical/current feature definition, formula/lineage, source table, provenance, timing assumptions, parameters, code path, owner, historical status (tested-negative, inconclusive, redundant, untested, implementation-only), source evidence reference.
- `target_contracts.json`: per-asset candidate target specifications; h=1/5/20 only where mathematically justified; formulas, indexing, ordering, missingness, target maturity, protected label policy, volatility units and QLIKE semantics. A *specification is not permission to materialize protected forward labels*.
- `feature_contracts.json`: stable identities and SHA-256 formula/config hashes, types, availability-cutoff rules, per-asset applicability, past lookbacks, transform fitting boundaries, undefined-state handling, missingness, comparability definitions, provenance and status.
- `feature_readiness_matrix.csv`: one row per asset × feature family × target (or clear not-applicable), with independent `engineering_ready`, `experiment_ready`, `predictively_validated` flags; individual blocking reason codes.
- `feature_lineage_graph.json` (or reproducible equivalent): DAG edges from source fields → derived transforms → target-relevant feature panel; explicitly identify leakage paths and contaminated derived sources.
- `historical_dedup_audit.json`: map every proposed family to earlier Phase 9–23 trials; no silently renamed duplicates.
- `timing_and_alignment_audit.json`: per-asset source calendar/session assumptions, date-label semantics, provider-known vs unverified fields, cross-asset same-date availability uncertainty, macro/COT publication/vintage gaps.
- `contracts_test_report.json`: tests and scenario outcomes, especially negative/adversarial cases.
- `phase28_preregistration_candidate.md` **only if a defensible experiment-ready protocol exists**; otherwise `phase28_blockers.md` with specific achievable next evidence/actions. This is a protocol draft and must not initiate Phase 28 execution.
- `manifest.json`: paths, byte sizes, SHA-256, code revision, runtime/tool versions when available, read-only access attestations, source snapshot watermark, protocol hashes, test commands/results and uncertainties.
- Chief updates `EDA_MISSION.md` once with concise phase outcome, cross-references and next action. Avoid burying contradictory notes.

## 3. Agent organization and ownership

Use `$chief-of-staff` as orchestrator, integrated decision maker, test coordinator and **sole editor of `EDA_MISSION.md`**. Parallelize independent read-only investigations, and serialize only shared-file code modifications. Suggested roles:

- **A — Repository & Research-History Archaeology:** feature registry, source/test mapping, Phase 9–23 dedup, negative evidence, Phase 15.3 freeze.
- **B — Target & Forecast-Time Contract:** per-asset targets/horizons, information cutoff, native observation indexing, target maturity, non-leakage invariants.
- **C — Feature Engineering Audit:** formulas, lookbacks, fold-local transforms, nil/constant/zero-variance handling, numeric safety, code quality, deterministic identity/hash.
- **D — Temporal & Cross-Asset Integrity:** session/calendar mismatch, publication/vintage uncertainty, causal joins, macro/COT release lag, source-versus-derived lineage.
- **E — Adversarial Verification:** property/invariant tests, code-level leakage probes, train/validation split boundaries, reproducibility, ledger safety anchors.
- **F — Integration/Reporting:** contracts, CLI/read-only reporting (only if minimal), manifests, detailed Phase 28 readiness decision.

Every agent must report: observation, evidence path or SQL summary, exact assumption, possible confounder, proposed minimal edit, tests, and confidence. Chief resolves conflicts and writes a single consolidated report.

## 4. Bounded autonomous research loop

**Pass 0 — Freeze questions and budgets BEFORE reading fresh research statistics.** Record a feature-family taxonomy, auditable sources, definitions of engineering-ready / experiment-ready / validated, clear exclusion rules, numerical tolerance, and stop conditions. Research budget: **no performance-driven candidate testing**, **no expanding model zoo**, and maximum **2 targeted forensic follow-up loops** per unresolved contract issue. Passes must not be used to manufacture a new alpha candidate.

**Pass 1 — Inventory & dedup.** Inspect current repo, `EDA_MISSION.md`, Phase 9–26 reports, feature registry, raw/derived schema and code. Index exact formulas and past verdicts. Distinguish `derived observation` from independent external evidence. Identify existing reliable transforms vs unused scaffolds. Compare registered feature names/formulas/configs semantically, not string matching only. Verify earlier zero-variance and correlation-gate fixes remain intact.

**Pass 2 — Target feasibility *as a contract*.** For each asset, document potential close-return and realized-variance targets in native observation index. Use explicit formulas: `r_t = log(C_t/C_{t-1})` and `RV_{t,h} = sum_{j=1}^h r_{t+j}^2` if that indexing is chosen. Do not confuse expected/forecasted variance with realized future variance. For QLIKE, document `L(y, f)= y/f + log(f)` (where `y` is realized variance, `f > 0` forecast variance) and precise numerical floor policy; QLIKE level may be negative and comparisons are meaningful only for matched target/horizon/sample. Do not compute QLIKE on protected future forecasts. State whether VIX is treated as an *index level / predictor* vs a return/variance target; do not assume a VIX level is directly commensurate with daily realized variance. Explain horizon meaning for closed sessions, native bars and gaps.

**Pass 3 — Feature contract and reproducible implementation audit.** Audit only existing or tightly justified, predeclared transforms:
- Own-asset: lagged log returns, rolling nonforward statistics, EWMA-like volatility state, standardized momentum with training-fitted scales, OHLC body/range/wicks, downside asymmetry, long-run/short-run volatility measures.
- Cross-asset: returns and lagged volatility/correlations as *availability-uncertain until clocks verified*. Same-date joining is descriptive-only unless explicitly deferred to a later native observation with conservative, labeled assumptions. Never fabricate timezone/cutoff proof.
- Macro/COT: map date-label timestamps, revision/vintage limitations, release lags, missingness; publish only **descriptive-only or unverified-availability** contracts until release evidence exists. No historical as-of guarantee from observation dates alone.
- Optional regime representations: pure causal statistics as representations; **no HMM fit or discovered regime labels from full history** in this phase.
- XAGUSD: keep raw event, quarantine predictive eligibility; investigate contract robustness on synthetic extreme fixtures, not automatic real-data outlier removal.

For each feature, define minimum lookback, timestamp cutoffs, exact calculation and NaN/inf/zero-variance behavior. Fold-local scaling, imputation, winsorization, PCA/HMM fits, selection and hyperparameters **must never be trained globally**. A declared transform that requires fit parameters is a *template* until fit exclusively inside a future training fold. Include deterministic feature IDs and hashes, with versioned definitions, not unstable Python object fingerprints.

**Pass 4 — Controlled technical validation.** Use repository unit/property/integration tests; may run read-only, non-target aggregate checks for feature availability and deterministic construction on development observations, but do not optimize thresholds based on outcomes. Test train-only fit boundaries, shifting errors, off-by-one target alignment, multi-horizon purge/embargo interfaces, index mismatches, day/week gaps, split-point boundary, duplicate timestamps, inf/NaN, constant vectors, outliers, negative/zero prices, field/version changes, schema drift, source ID conflicts, and unverified session clocks. Synthetic fixtures explicitly labeled. Detect `undefined Pearson correlation` separately from perfect correlation and leave comparison not-estimable where appropriate. Ensure no future target label access, score calculation or protected ledger mutation.

**Pass 5 — Feature-readiness decision, no model search.** For every target × asset, determine:
- `ENGINEERING_READY`: deterministic, reproducible, past-only transform with explicit coverage, lineage, tests and stable identity; can be true even if feature had a negative prediction result.
- `EXPERIMENT_READY`: full offline experiment design is sufficiently specified (target, baseline, chronological native bars, train-only fit, valid horizon purge, fold plan, sample comparability, research budget, prior trial exclusions, leakage audit, known assumptions). May be `true` under **explicit exploratory timing assumptions** even without authenticated external PIT, but must not imply independent validation or on-time live eligibility.
- `PREDICTIVELY_VALIDATED`: should remain `false` unless truly independent out-of-sample evidence already exists and is demonstrably untouched; do not manufacture this state.

If engineering-ready but experiment-ready is not: name the smallest missing facts/engineering tasks. If experiment-ready, preregister exactly **one primary asset × target × fixed feature panel × fixed baseline × horizon(s)** with clear multiple-testing budget and decision gates. A pre-registered plan is allowed; executing it is not. Do not choose a panel based on its observed predictive score during this phase.

**Pass 6 — Minimum justified repairs + repeat checks.** Fix only demonstrable defects within feature/target contract scope, ensure compatibility with existing APIs and frozen historic artifacts. No unbounded refactor, new ML architecture, UI, or scheduler work. At most **two evidence-triggered targeted follow-up loops**, each documenting precise unresolved question and whether new information emerged. If not, stop.

## 5. Acceptance and adversarial gates

A) **Data and lineage:** PostgreSQL read-only; no invented raw rows; derived tables/views tagged as derived; per-source identity and timing uncertainty transparent; no protected label read.

B) **Temporal correctness:** no positive shifts into features, no future-looking rolling windows, no same-date cross-provider predictive join assumed PIT-correct, explicit horizons in native bars, no global fitting leakage, purged overlapping labels in future protocol.

C) **Feature controls:** historical negative families not revived as new; no ranking by held-out performance; constant/unavailable vectors handled as not-comparable; numeric and missingness paths covered.

D) **Ledger integrity:** compare Phase 21 file SHA-256 `657f679a5f9380b6643669a954674d9cc6937deb0a1e22585953b124cd509d72` and chain head `289edc7321db52a1bea2c53cfc97596ab27bc807f21d07ee82e70218547cfa63` against source-backed anchors when available. Do not open with write intent. Phase 24 ledger remains absent unless independently observed already existing; **never create it merely to test status**.

E) **Verification:** run focused feature/contract/leakage tests plus full suite if feasible; compile or static import checks, `git diff --check`, CLI-help smoke checks for changed code, artifact-manifest hash/size verification. Report numbers accurately, and any skipped/failed test without hiding it.

F) **Research rigor:** archive exact phase decisions, reject unjustified new predictive claims, state sampling and observed vs assumed times, include a reproducible negative result. A green test suite is not evidence of alpha.

## 6. Final decision taxonomy (choose exactly one)

- `FEATURE_PROTOCOL_READY_FOR_BOUNDED_OFFLINE_STUDY`: preregistered single study with explicit assumptions; **NOT** independently validated and **NOT** permission to commit live forecasts.
- `ENGINEERING_READY_EXPERIMENT_BLOCKED`: features/contracts implemented, but concrete experiment design not supportable yet; blockers and narrow remedial plan explicit.
- `FEATURE_CONTRACT_DEFECTS_REMAIN`: reproducibility, causality or identity defects remain, so engineering readiness not established.
- `STOP_DUPLICATIVE_RESEARCH_NO_NEW_QUESTION`: no new defensible research question after semantic dedup, while retaining usable existing engineering; do not invent search to force progress.

Independent of decision, set `prospective_forecast_readiness=BLOCKED_UNVERIFIED_CLOCKS` unless supported new verified evidence exists (not expected in Phase 27). Keep Phase 26 ingestion decision unchanged. Report separately: (1) feature engineering, (2) offline exploratory experiment readiness, (3) verified forecasting readiness.

## 7. Completion format

Return a concise human-readable summary:
1. Exact final decision plus justification.
2. Asset × target × feature-family readiness table and which definitions are actually frozen (if any).
3. **What code or tests changed**, hashes, artifact paths and counts; what did **not** change.
4. Evidence of Phase 21/24 ledger safety and no prospective mislabeling.
5. One actionable, bounded next milestone for Phase 28 (or explicit hold), with **zero promises to work in the background**.

Execute as much of this mission as the current repo/environment permits now. If a source is inaccessible, mark it inaccessible and provide the strongest bounded evidence possible, rather than inventing the missing result. Continue the authorized engineering/readiness audit even when external PIT clocks are unavailable; do not convert missing vendor clocks into a blanket ban on classroom offline research.
