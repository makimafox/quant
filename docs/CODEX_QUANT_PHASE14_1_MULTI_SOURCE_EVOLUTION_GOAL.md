# Codex Master Goal — Phase 14.1: Multi-Source Autonomous Quant EDA & Evolutionary Feature Research

> **Invoke:** `$chief-of-staff` — lead a long-horizon, parallel-agent, implementation-first research mission.
>
> **Operational state:** `RESEARCH_ACTIVE`
>
> **Real-data classification:** `UNVERIFIED_EXPLORATORY_REAL` / `NOT VALIDATED — NOT FOR TRADING`
>
> **Core change from Phase 14:** **Do not limit the feature set to XAUUSD. Inventory and assess every relevant locally available scraped/cleaned dataset, then research multi-source feature families, with XAUUSD as the primary prediction target.** Do not assume any source exists just because it is named below.

## 1. Mission and non-negotiable objective

Build, run, and verify an **end-to-end multi-source quant research pipeline**:

**Discover all project data and knowledge → quality/coverage EDA → define explicit decision-time scenarios → align heterogeneous sources → formulate economic hypotheses → generate/evolve features → train benchmark models → chronological evaluation and ablation → EDA/knowledge fallback or evidence-based stop.**

Use the repository's scraped real data for **exploratory** EDA, feature engineering, training, and internal development evaluation, even if vendor-backed historical point-in-time (PIT) metadata is unavailable. **Missing external evidence must NOT block this exploratory workflow.** Keep the limitations explicit and do not change or weaken any separate verified-mode gate.

Success means an honest, reproducible system and a reasoned conclusion, **not** finding a winning feature. Do not search indefinitely for statistical significance. Carry forward Phase 9–13's adaptive research history, Phase 12's `STOP_NO_EVIDENCE`, and Phase 13's verified-data `BLOCKED_EXTERNAL_EVIDENCE`; those historical outcomes remain valid for their scopes.

## 2. Repository contract

- **Read first:** `EDA_MISSION.md`; inspect the current code, tests, feature registry, past Phase 9–14 research runs, and the complete repository data tree before designing the research protocol.
- **Knowledge:** `output/pdf/Complete_EDA_Compendium.pdf`, relevant `docs/`, project scripts/configuration, dataset dictionaries, existing research records. Read actual resources and cite section/page/path in findings when available; do not invent contents or references.
- **Data:** discover under `src/quant/data/` **and** other actual project source/ingestion locations. `src/quant/data/cleaned/cleaned_market_prices.csv` is one known input, not the exclusive source.
- **Code:** extend `src/quant/eda/`, `src/quant/models/` and existing data adapter/loader locations if needed. Reuse and integrate existing functionality instead of building a separate disconnected engine.
- **Only shared memory / coordination markdown:** `EDA_MISSION.md` at repository root. It is the sole agent-to-agent communication, ongoing summary and checkpoint document; do not create additional mission/planning/memory `.md` files. Existing docs and read-only sources are not prohibited, nor are code, JSON/CSV reports, plots, manifests or model cards generated as structured artifacts.
- **Run root:** `reports/figures/YYYY-MM-DD_HH-mm-ss_xauusd_phase14_1_multisource_exploratory/`, with collision-safe suffixes; never overwrite prior runs.
- **No automatic live execution, orders, or trading integrations.** Do not require paid API upgrades, new vendor evidence, or network fetching unless explicitly authorized and permitted.

## 3. Source inventory is mandatory before feature design

Have a Data Discovery agent scan **all** accessible local datasets, including raw and cleaned data, existing connectors, source metadata, caches, and manifests. Look for (only where actually present):

| Source group | Example instruments/series | Candidate research directions |
| --- | --- | --- |
| Precious metals | XAUUSD OHLC, XAGUSD/silver | gold/silver relative value, lagged spread, lead-lag, metal volatility |
| FX and USD | DXY, relevant FX pairs | dollar momentum, USD risk regime, FX shocks |
| Equities | S&P 500, other broad indexes | lagged risk-on/off, cross-market trend and drawdown |
| Volatility / stress | VIX and related indexes | lagged stress state, stress changes, conditional features |
| Rates and yields | DFF, DGS2, DGS10, DFII10 where available | yield slope, rate differential, real-yield movements |
| Macro | CPI, PCE, M2, unemployment, macro surveys | release-aware scenario features, inflation/monetary state |
| COT / positioning | CFTC commitments of traders | report-to-release lagged positioning, percentile, change |
| Commodities | oil, copper, natural gas, other metals | relative strength, inflation and cyclical risk proxies |
| Other local inputs | any actual table/feed in the repository | classify and assess without inventing data |

For every source: record exact discovered path, file format, source/provider label, instrument ID, raw/cleaned status, units, OHLC versus observations, frequency, timezone and timestamp parsing, temporal coverage, row count, duplicate rate, missingness, update cadence if known, potential revisions, trading session, release/observation date fields, provenance confidence, usage/license caveats, and fingerprint. Explicitly mark unknowns as `UNKNOWN`.

Create machine-readable `data_inventory.json`, `data_capability_matrix.csv`, `coverage_matrix.csv` or equivalent, plus descriptive coverage/missingness plots. Distinguish **unavailable**, **present but excluded**, **descriptive-only**, and **eligible under an explicit exploratory assumption**. No source is automatically eligible merely because its CSV exists. Never silently reduce the analysis to XAUUSD-only; if no cross-source series is usable, explain why with data-backed diagnostics and continue the permissible single-series baseline.

## 4. Two-layer data policy (do not confuse exploratory assumptions with evidence)

**Exploratory research lane (allowed):** scraped/locally cleaned real observations; explicit timing assumptions; lag sensitivity and matched-row comparisons; internal development-only model training. No requirement to authenticate historical vendor feed identity or exact publish time in order to execute the lane.

**Verified lane (unchanged NO-GO):** requires independent source/timing/revisions/holdout evidence and the existing verified gates. Do not claim verified PIT, independent model validation, or executable trading profitability; never promote a status by changing CLI flags, a manifest field or a label.

### Temporal alignment rules

1. Define and freeze a **forecast-origin convention** for each target/horizon. For daily scraped data with unknown real completion time, explicitly choose a previous-completed-observation convention and make that limitation visible everywhere.
2. Normalize timezones safely; preserve raw timestamps and session identifiers; distinguish observation date, close date, declared release date, assumed usable date and actual known-at date (which may remain unknown).
3. Build a source-specific **availability assumption profile**, not one blanket `shift(1)` for all assets. For asynchronous markets require an explicit conservative cutoff and lag sensitivity; if ambiguous, keep the source descriptive-only.
4. For macro and COT, **reference period is not the publication date**. If actual release/vintage metadata exists locally, use it. Otherwise, an exploratory-only conservative scenario may be researched **only when release/calendar assumptions are explicit, documented, and sensitivity-tested**. Mark such outputs `ASSUMED_AVAILABILITY`, never `VERIFIED_PIT`; if the assumptions cannot rule out obvious hindsight use, exclude from predictive training and report the blocker. Do not forward-fill revised present-day values into hypothetical historical knowledge without labeling the bias risk.
5. For every training row, require that *assumed usable observation time* precedes the decision origin. Reject same-row future close, centered rolling windows, full-dataset normalization, whole-series regime labels, and target-contaminated joins.
6. Test plausible lags e.g. 1/2/3 daily bars for market covariates; source-specific delayed release scenarios for macro/COT. These are sensitivity assumptions, **not proof of historical availability**.
7. Coverage/overlap, resampling and missing data must be reported. As-of joins should be backward looking and tolerance-bounded; never silently interpolate future data.

## 5. `$chief-of-staff` operating model

Chief owns the mission, freezes experiment protocol, integrates code, verifies work and **is the sole writer of `EDA_MISSION.md`**. Delegate independent scopes to available subagents; if subagents are unavailable, execute serially and say so. Do not claim parallel execution that did not happen.

Recommended disjoint agents (adjust names/count to actual capability and dependency graph):

- **A — Data Discovery & Provenance Scout:** local inventory, schema, frequency, source labels, coverage, availability, known data caveats. Own data-inventory component.
- **B — Knowledge & Hypothesis Researcher:** read PDF/docs/prior run artifacts; produce distinct *mechanism-based* multi-source hypotheses and cross-reference already tested failures. Read-only unless given distinct code ownership.
- **C — Multi-Source EDA & Alignment:** descriptive cross-market relationships, missingness, time normalization, conservative as-of join and scenario tests; own alignment/EDA module.
- **D — Feature Evolution & Lineage:** feature registry extension; cross-asset, macro, rates and COT feature definitions only after eligibility checks; own feature module.
- **E — Model & Baseline Benchmark:** time-safe model/train pipelines; horizon/target-specific baselines and same-row ablations; own models/benchmark code.
- **F — Adversarial Validation:** negative controls, deliberate leakage traps, availability shift tests, folds, multiplicity, protected holdout non-access and audit evidence; own separate tests.
- **G — Integration / Artifact Quality:** reproducibility, CLI integration, report/manifest generation, tests, final figure review; chief may own shared integration points.

Explicitly assign non-overlapping files. Chief mediates conflicts; subagents return concise findings via messages, chief records enduring decisions in the one mission file. No shared append-only agent Markdown logs. Maintain dependency gates (inventory → source assumptions/alignment → features → training → evaluation) while parallelizing read-only work and independent implementation.

## 6. Freeze an experiment protocol before new scoring

Treat all existing development metrics as adaptive. Freeze and hash a Phase 14.1 protocol with:

- Primary target: XAUUSD, with explicit horizon definitions (default h=1/5/20 only if data supports it).
- Targets: forward log return and, when justified, forward realized volatility or direction (at most three target families).
- Definition of baseline models and metrics for each target; compare on identical fold rows.
- Calendar/session conventions and source-specific lag profiles.
- Train/validation/test chronology, label overlap, purging and embargo.
- Feature families, independent hypotheses, evolutionary operators, pruning and ablation plan.
- Fixed random seed, preprocessing rules, hyperparameter search budget, uncertainty estimation, multiple testing and stopping thresholds.

**Starting bound:** max 3 generations, max 18 *new feature definitions* across all sources, max 3 target families, max 3 horizons and max 2 additional nonlinear model families, with a cap on total evaluated feature × target × horizon × model combinations set in the frozen protocol based on runtime/sample size. Include pruned, failed and aborted trials in ledger. Do not expand the budget after seeing poor results. Treat source/lag choices and target transformations as tested hypotheses too. Never claim independent confirmation on previously inspected segments.

## 7. Research loop — execute, learn, or stop

### Stage 1 — Data audit and multi-source EDA

Profile each dataset individually and cross-market pairs on **descriptive-only** common observations: return behavior, autocorrelation, missingness patterns, calendar/session effects, volatility clustering, rolling relationships and lead-lag ambiguity. Identify coverage overlap and effective sample size after plausible assumed-availability lags; do not imply that exploratory correlation establishes predictive causality.

Compare gold-only vs eligible multi-source coverage before designing training. Look for problematic structural discontinuities, frequency mismatches, stale values, survivorship/selection risks and vendor mapping ambiguity. Plot aligned observation coverage and source lags.

### Stage 2 — Hypothesis-led multi-source feature creation

Examples to consider **only when supported by discovered data and defensible exploratory timing assumptions**:

- Gold–silver: rolling ratio and ratio changes, relative momentum and lagged realized cross-metal volatility.
- Gold–DXY: lagged currency strength and interactions with gold volatility/trend.
- Equity/VIX: lagged equity drawdown, VIX change, risk-regime features inferred on training data only.
- Rates: yield curve slope/changes, lagged real-yield proxies and conditional gold response.
- Macro: inflation/rates changes **only from release-scenario eligible vintages**, with mandatory sensitivity and revision caveats.
- COT: lagged known-publication positioning changes, concentration/percentiles **only under explicit release/vintage assumptions**.
- Cross-source covariance: rolling correlations, dispersion and lead-lag hypotheses constructed with past-only windows and source-aware joins.
- OHLC standalone parents retained as control groups; do not mutate repeatedly tested weak close-derived variants without a new mechanism.

For every candidate: ID, economic mechanism, parent lineage, source files and hashes, units, exact formula, expected signal sign, target/horizon, decision cutoff, availability-assumption profile, warmup/lag, tests, potential leakage/revision risks, hypothesized incremental value versus the **gold-only and simple** baselines. Prune on training folds only; favor simple interpretable families and feature-group ablations.

### Stage 3 — Model research and rigorous comparison

- Matched-row **gold-only parent vs multi-source model vs zero/mean/persistence baselines**: always use the intersection of eligible samples so missingness cannot manufacture an apparent win.
- Chronological nested walk-forward with all preprocessing, imputation, alignment-dependent training decisions, scaling, feature selection and tuning fit only on training partitions. Purge/embargo overlapping forward labels.
- Ridge/ElasticNet primary, optional limited tree or kernel/nonlinear models if sample size supports them and frozen budget permits.
- Report per-fold counts, horizon/target metrics (RMSE, MAE; classification metrics when relevant), baseline deltas, block-resampled uncertainty, fold-to-fold stability, cost-sensitive *illustrations only* where useful.
- Perform source-family ablations: OHLC-only, +silver, +DXY, +equities/VIX, +rates, and eligible macro/COT separately; do not claim benefit from a source that was excluded or had insufficient sample support.
- Test 1/2/3 bar availability sensitivity for applicable market sources, and explicit extra-delay scenarios for releases. Missing clocks prevent verified trading claims even if exploratory improvements appear robust.
- Include shuffled-label negative control, synthetic future-leak trap, feature-timestamp perturbations and test for erroneous full-sample preprocessing.
- Apply multiplicity accounting across *all attempted feature/source/target/horizon/model/lag variants*; fully log rejected and inconclusive results.

### Stage 4 — Autonomous EDA / knowledge fallback

If no multi-source feature family meets the **predeclared development-only** advantage criteria:

1. Ask EDA Agent to diagnose sample attrition, alignment errors, feature redundancy, target noise, horizon dependence, regime drift and whether external covariates add usable information.
2. Ask Knowledge Agent to revisit relevant *unexplored* documentation/PDF and local source schemas, then propose at most one new well-founded mechanism within remaining frozen budget.
3. Evolution Agent may perform a bounded mutation only when mechanism, data prerequisites and time assumptions are defensible; no window-grid fishing or repeated seeds.
4. Stop `STOP_NO_EVIDENCE` if no defensible incremental family or no remaining budget. If source availability makes multi-source training impossible, report `BLOCKED_INPUT` for that subtask and still deliver data audit and safe baseline; do not claim a global PIT/vendor blocker for research.

No endless retries, no retesting repeatedly on the same diagnostic segment to manufacture an edge, and no fabricated robustness or holdout status.

## 8. Implementation and output contract

Build the smallest maintainable extensions to current modules; preserve current verified gates and Phase 9–14 interfaces. Prefer CLI entry point such as `python -m quant.eda.phase14_multisource_run` **only if consistent with the repository**; document the actual executable command. Support `--seed`, `--output-root`, and project-local dataset roots or discovered input manifests without hard-coded assumed datasets.

Run outputs in timestamped `reports/figures/..._xauusd_phase14_1_multisource_exploratory/` with:

- `run_summary.json` — primary target, actual sources used/excluded, assumption profiles, final decision, classification and limitations.
- `data_inventory.json`, `data_capability_matrix.csv`, `coverage_matrix.csv`, `alignment_audit.json` — actual source metadata, justified eligibility and missingness/clock findings.
- `protocol.json` + checksum — frozen before candidate scoring.
- `feature_catalog.json`, `feature_lineage.json` and `experiment_ledger.json` — sources, transformations, hypotheses, generations, pruned/failed trials and cumulative adaptive tests.
- `fold_metrics.csv`, `source_ablation.csv`, `baseline_comparison.csv`, `lag_sensitivity.csv` — matched-row, fold-level evaluation where available.
- `model_cards/` — research status, data assumptions, source/coverage limitations, baselines, model specs, uncertainties.
- `plots/` — source coverage, aligned data gaps, gold–other asset descriptive links, target distribution, grouped feature redundancy, baseline delta, ablations, per-fold metrics, lag sensitivity. Label plots `UNVERIFIED_EXPLORATORY_REAL — NOT VALIDATED / NOT FOR TRADING`.
- `manifest.json` — canonical relative paths, file sizes, SHA-256 hashes, input/protocol fingerprints and reproducibility metadata.

A defensible **no eligible multi-source rows** report is a valid outcome; don't create empty misleading performance charts or fake scores. Keep the manifest accurate and figures visually inspectable. Avoid storing unnecessary raw data copies in report directories, and avoid exposing keys/secrets.

## 9. Testing and audit gates

Add focused tests for:

1. Multi-source schema discovery, identity tracking, data deduplication, timezones and mixed-frequency alignment.
2. Backward/as-of joins and delayed-publication scenario logic, including malformed clocks and revisions.
3. Deliberate future-row perturbation: no prior prediction changes; label and forecast-origin consistency.
4. Cross-source missingness and matched-sample ablation fairness; training-only imputation/scaling and no feature-selection peeking.
5. Purging/embargo/overlapping horizons, source-specific lag sensitivity, negative controls and synthetic leak traps.
6. Evolution budget + lineage + experiment ledger, including failures; early stop and no forced winners.
7. No accessed/probed protected holdout; verified PIT gates unchanged; every real-data artifact has exploratory classification.
8. Manifest hash/size validation, timestamp collision safety, repeat-seed equivalence of core arrays/splits/metrics/plots.

Run focused tests, entire repo suite, compilation/static checks, and `git diff --check`. Independently check every manifest-listed checksum and figure count; inspect key figures if tooling allows. Say precisely what ran and what did not. No claims of test success without execution.

## 10. Single shared context: `EDA_MISSION.md`

Chief alone maintains it throughout long-horizon work. Required compact sections:

- Active mission/status and explicit **exploratory evidence exemption** (verified/trading NO-GO).
- Agent allocation, owned files, dependencies, completions and integration notes.
- Data inventory summary (actual local paths, fingerprints, overlap, missing clocks, eligibility, excluded data).
- Frozen protocol, generation/candidate budget, target/decision-time and source lag assumptions.
- Hypothesis/evolution ledger summary, cumulative adaptive selection risk and previously failed feature families.
- Significant findings, negative results, decision rationale, failure modes and uncertainty.
- Implementation, run commands, artifact folders, tests and reproducibility evidence.
- Next action and exact restart conditions for a new Codex context/session.

Update before context compaction and after each major completed workstream. Preserve Phase 9–14 history without rewriting past failures as successes. **Do not create a second coordination Markdown file.** All agents should recover current state by reading this single file first.

## 11. Final decision rules

- `COMPLETED_EXPLORATORY`: implemented, tested, auditable research with a fully documented development-only outcome, even if no predictive feature is selected.
- `STOP_NO_EVIDENCE`: bounded trials exhausted or no defensible next mechanism, without stable incremental evidence.
- `BLOCKED_INPUT`: required local file/schema/source assumption is absent for a specific planned branch; report the branch and finish any other possible work.
- **Never `BLOCKED_EXTERNAL_EVIDENCE` solely for missing historical PIT/vendor metadata in the exploratory lane.** Separate verified-model and trading claims remain NO-GO.

No required model win or positive feature count. Do not transform exploratory CV results into an independently validated holdout claim. For macro/COT and asynchronous markets, keep source families descriptive/excluded when no defensible availability assumption can be specified rather than fabricating a release clock.

## 12. Execute now

Invoke `$chief-of-staff`. Read `EDA_MISSION.md`, inspect every locally available relevant dataset and knowledge source, delegate disjoint investigations in parallel, freeze source-specific assumptions and experiment budget, implement a **multi-source** EDA/alignment/feature evolution pipeline, run real-data exploratory benchmarks when eligible, verify all artifacts/tests, and checkpoint the single mission file. Prioritize actual cross-asset and macro data discovery over making more XAUUSD-only feature variants. If the results do not beat appropriate baselines, stop with evidence and do not overclaim.
