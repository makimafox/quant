# Codex Master Goal — Phase 23: Comprehensive Multi-Asset EDA Loop, Data Quality & Forecast Readiness

> **Execution mode:** Long-horizon, multi-agent, diagnostic-first implementation
>
> **Orchestrator:** `$chief-of-staff`
>
> **Single shared Markdown checkpoint:** `EDA_MISSION.md` (Chief is sole writer)
>
> **Current empirical source:** Owner-authorized PostgreSQL warehouse, read-only
>
> **Current decision:** Phase 22 `STOP_NO_NEW_EVIDENCE`; Phase 21 forward ledger has three pending XAUUSD EWMA forecasts
>
> **Research classification:** `ACADEMIC_RESEARCH_ACTIVE` / `UNVERIFIED_EXPLORATORY_REAL`; no independent validation or trading claims

## 0. Mission and non-negotiable scope

Implement and execute **one comprehensive, bounded, evidence-driven multi-asset EDA campaign**. Answer all outstanding data, temporal, statistical, target, feature, and forecast-readiness questions in one integrated run so the owner does not have to launch a new phase for every missing diagnostic.

The campaign must cover **every actual empirical dataset in PostgreSQL**—not only XAUUSD—while distinguishing descriptive associations, plausible hypotheses, and validated predictive evidence. Reuse the repository's existing code and reports. Prefer fixing important diagnostic gaps over adding redundant modules.

This is **not a mandate to discover a profitable model**. A fully substantiated negative result is successful completion. Avoid replaying the previous XAUUSD adaptive feature search under new names.

### Hard rules

1. **PostgreSQL is the sole source of empirical observations.** Use a repeatable-read, read-only transaction where practical. Never mutate warehouse source tables. No API scraping, CSV imports, internet acquisition or synthetic observations in empirical analysis. Existing saved research artifacts may be used as *documentary evidence*, not substituted for fresh SQL empirical samples.
2. The owner confirms authorization for academic ML use of this warehouse. Record as **owner-provided**, not vendor-verified; do not repeatedly block exploratory work on a missing external permission document. Keep any explicitly known source-use restrictions visible.
3. Historical publication, availability, revisions, session synchronization, and PIT may be **unverified**. Do not claim verified PIT. Allow descriptive single-asset EDA and permitted exploratory research with explicitly recorded assumptions; do not silently align same-date cross-market values into a causally valid signal.
4. **Preserve the Phase 21 SQLite ledger untouched**, including committed forecast values, identities, hash-chain, and pending status. Never reclassify retrospective/delayed-origin forecasts as authenticated prospective forecasts, backfill model predictions, unseal protected labels, or score immature horizons.
5. Do **not** perform open-ended feature search, target selection, model fitting or tuning on the repeatedly inspected XAUUSD development sample. New empirical model fitting requires an explicitly frozen and separately justified future protocol; Phase 23 itself is primarily comprehensive EDA and readiness, not a model hunt.
6. Chief must read `EDA_MISSION.md`, relevant `EDA/Final_Report/`, `docs/`, and `output/pdf/Complete_EDA_Compendium.pdf` before assigning experiments. The last PDF is background knowledge, not empirical evidence.
7. `EDA_MISSION.md` is the **only shared Markdown for communication, summaries, decisions, handoffs, and persistent agent memory**. Chief alone writes it. Agents return structured findings through the orchestration channel; outputs such as JSON/CSV/parquet/figures/tests and the required final report are research artifacts, not extra agent memory files.
8. Do not claim new datasets merely because a view or derived feature table duplicates source rows. Distinguish observation date, source session, ingestion timestamp, forecast commit time, and knowledge time.
9. Every plot/table must carry the universe, date range, effective sample count, frequency, units, treatment of missing values, and classification as descriptive/exploratory. Never fabricate figures, test results, timestamps, eligibility, or source metadata.

## 1. Starting evidence — verify, do not assume

The latest user-supplied Phase 22 inventory reports:

| PostgreSQL object | Reported contents |
|---|---|
| `market_prices` | 12,706 total: XAUUSD 2,582; XAGUSD 2,582; `^GSPC` 2,513; `^VIX` 2,515; `DX-Y.NYB` 2,514 |
| `macro_indicators` | 6,380 total: CPIAUCSL 118 (1 null); DFF 3,653 (0 null); DFII10 2,609 (110 nulls) |
| `cot_positioning` | 522 weekly GOLD rows |
| `quant_daily_features` | 2,068 derived rows, 45 complete columns |
| `view_gold_eda_daily` | View of derived rows, not independent evidence |

Historical results to preserve:

- Phase 15.3 used a frozen 2,076-row XAUUSD development snapshot through 2024-11-19; seven models / 5,322 matched forecasts; fixed EWMA(0.94) lowest pooled QLIKE at h=1,5,20, without universal familywise significance.
- Phases 19.3–19.6: 54 G1 identities; after gate repair 30 comparable, 24 constant-vector non-comparable, no continuation candidate; stop that feature family on the inspected sample.
- Phase 20: `STOP_NO_NEW_EVIDENCE` for existing XAUUSD development features/targets.
- Phase 21: three EWMA forecasts, origin bar 2026-11-05, ledger commit later; all pending, no mature real QLIKE.
- Phase 22: descriptive same-date change correlations XAU/XAG ~ +0.783, S&P/VIX ~ -0.728; XAGUSD one extreme close-log-change ~ -30.5%; these are not causal or predictive validation.

First cross-check these statements against repository records and the live warehouse. Record discrepancies rather than forcing agreement.

## 2. Chief-of-staff plan and agent ownership

Delegate **parallel read-only or disjoint-file workstreams**, with a named owner for each; prefer reuse over proliferation. Some agents can run simultaneously; the integration/audit agent runs after dependencies complete.

| Agent | Responsibility | Output responsibility |
|---|---|---|
| A — Warehouse & Lineage | SQL schema, counts, date ranges, frequencies, duplicate keys, provenance and snapshot fingerprints | `warehouse_inventory.json`, data quality tables |
| B — Asset EDA | Full per-asset distributions, tails, seasonality, volatility, rolling diagnostics, regime robustness | Asset figures and statistics |
| C — Silver Forensics | XAGUSD -30.5% event: source, nearby rows, ratio, OHLC, transformations, sensitivity | Outlier event diagnostics |
| D — Temporal & Cross-Asset | Session calendars, missing dates, pair alignments, contemporaneous vs lagged links, bounded sensitivity | Alignment matrix, pairwise diagnostic figures |
| E — Macro/COT | Frequencies, missingness, revision/release limitations, descriptive coverage and assumed-delay matrix | Macro/COT capability and blocker report |
| F — Targets & Hypotheses | Per-asset target feasibility, leakage map, prior-research dedup, hypothesis triage | Target cards, proposal/not-eligible matrix |
| G — Ledger/Forecast Engineering | Asset identity contract, preservation and safe prospective multi-asset extension plan | Versioned contract, isolated synthetic tests |
| H — Adversarial & Integration | Test coverage, independent metric recomputation, deterministic artifacts, manifest and full-suite verification | Audit outcome, consolidated report |

If fewer agents are available, combine workstreams without skipping objectives. Chief must prevent simultaneous edits of shared modules and update `EDA_MISSION.md` at each major checkpoint.

## 3. Comprehensive EDA questions — answer every category

For each question, record: **answer**, **dataset and exact SQL/source evidence**, **method**, **sample size**, **limitations**, **implication**, and **next decision**. A confirmed 'unknown' with exact missing evidence counts as an answer.

### Q1 — Warehouse identity and provenance

- What base tables, views, schemas, instruments, provider labels, intervals and metadata actually exist now?
- Are there duplicate or conflicting instrument aliases or provider-symbol pairs? What are the primary/unique keys?
- What is each asset's first/last observation, row count, source fingerprint, missing bars, duplicates and overlapping calendar coverage?
- Does the later-than-2024 XAU/XAG history differ from previously studied 2024–2026 history? Has it already been inspected for research decisions?
- Which data is raw versus derived versus a non-independent view? Where do SQL/source docs disagree?
- Does the warehouse preserve `observed_at`, `ingested_at`, completed-bar evidence, revision metadata, timezone/session label or source-access logs? Report absent fields explicitly.

### Q2 — Data integrity for all assets

- Are OHLC values finite/positive/consistent (high >= open/close/low, low <= open/close/high)? What about gaps, zeros, impossible units, suspicious repeats, splits and discrete jumps?
- How do observations per calendar month/year change? What is the actual frequency versus claimed interval? Are weekends/holidays treated appropriately by asset?
- Are there any changes in schema, source naming, timestamp conventions, price precision or reporting unit over the range?
- Which anomalies change return, variance, correlation or autocorrelation estimates materially?
- Keep raw warehouse values unchanged; use **labeled sensitivity views**, not silent deletion or winsorization.

### Q3 — XAGUSD extreme-event forensics (mandatory P0)

Investigate the approximate -30.5% close-log-change without presuming it is an error.

- Determine exact date, neighboring bars and OHLC integrity; use only actual available warehouse fields.
- Compare close-to-close simple and log return calculation, gold/silver ratio before and after, previous close/current open gap, intrabar high–low and following-bar behavior.
- Examine whether a timezone/session jump, bad tick, adjustment, stale quote or market event is *consistent* with evidence; do **not assert a cause** unless independently grounded.
- Report before/after diagnostic metrics **with the observation included**, **excluded as sensitivity only**, and optionally a predeclared robust estimator; never overwrite the original.
- Assess influence on silver heavy tails, variance, EWMA, cross-market correlation and candidate target feasibility; indicate whether decisions are sensitive to the event.
- If it cannot be authenticated, retain `UNRESOLVED_SOURCE_OUTLIER` rather than declaring the row invalid.

### Q4 — Full per-asset EDA

For XAUUSD, XAGUSD, S&P 500, VIX and DXY separately:

- Describe level and change distributions, log-vs-simple transformations and any nonpositive-value constraints (especially VIX).
- Calculate returns where meaningful; robust center/scale, quantiles, skewness, excess kurtosis, extreme tail counts and distribution plots.
- Compare autocorrelation of returns, absolute returns and squared returns across predeclared lags; rolling variability, drawdown/drawup, volatility clustering and episodic changes.
- Diagnostic stationarity tests only where assumptions allow; explain potential sensitivity to breaks and sample size.
- Seasonality: weekday/month summaries **descriptive**, with counts/uncertainty and caution about multiple comparisons.
- Split descriptive behavior by fixed calendar subperiods; do not pick the most favorable period ex post.
- Test robustness to extreme observations and sampling choices; include visual diagnostics with interpretation.
- Do not assume VIX level can be modeled as a normal price-return asset or that S&P trading days match 24h precious-metal dates.

### Q5 — Cross-asset overlap, contemporaneous links, lead–lag

- Construct a **pairwise date-coverage matrix** of intersections, unmatched dates, missingness and possible non-trading days.
- Distinguish **same-date association** from **forecast-useable information**; date labels alone do not authenticate same-time access.
- Report XAU/XAG, XAU/DXY, XAU/S&P, XAU/VIX, S&P/VIX and other defensible pairs as descriptive correlation, rolling correlation and regime/time variation.
- Perform **bounded, explicitly hypothetical lag sensitivity** (e.g., prior 1/2/3 *available asset observations*) only to assess fragility; do not call the output PIT safe or a discovered edge.
- Avoid forward fill across sessions without justified cutoff; document as-of join semantics and calendar mapping.
- Control the number of pair/lag tests; distinguish exploratory plots from inferential claim. No new predictive feature selection in this phase.

### Q6 — Macro and COT capability

- Inventory CPIAUCSL, DFF, DFII10 and COT GOLD field completeness, release-date vs observation-date ambiguity, vintage/revision fields, frequencies and local lag coverage.
- Calculate *descriptive* economic-state summaries where justified; do not label date-only macro/COT data as point-in-time predictive features.
- Identify exact fields/evidence needed for future as-of joins; provide a compatibility matrix with `DESCRIPTIVE_ONLY`, `ASSUMPTION_ONLY` or `VERIFIED_FOR_FORECAST` (last only when evidence genuinely supports it).
- Explain frequency mismatch, stale values, observation-period leakage and vintage risk.

### Q7 — Target feasibility by asset

Without fitting a new model, assess each asset's ability to support:

- Forward log return and/or direction where appropriate;
- Cumulative forward squared close-log returns for h=1/5/20;
- Volatility state/risk event targets with clearly fixed thresholds derived only from training observations if later modeled;
- Variance scale, positivity, zero/near-zero target behavior, outlier sensitivity and horizon overlap.

For every asset × target × horizon candidate: effective chronological sample size, missing/invalid share, fold feasibility, maximum label overlap, comparator baseline appropriateness, source/timing assumptions and previous-adaptive-research contamination.

Classify `FEASIBLE_EXPLORATORY`, `DESCRIPTIVE_ONLY`, `NOT_FEASIBLE`, or `NEEDS_EXTERNAL_EVIDENCE`. **Feasibility does not authorize training or imply predictive value.** No fabricated forward holdout.

### Q8 — Prior hypothesis dedup and scientific gaps

- Read Phase 9–20 research history and Phase 22, including `feature_definition_index` and `EDA_MISSION.md`.
- Build one deduplicated map of already tested/rejected/unevaluable features, targets and transformations. Show exact evidence and reasons for stopping.
- Identify which *new* questions, if any, follow from Phase 23 descriptive findings and are actually different from prior searches.
- For any proposed hypothesis, document mechanism, causal information requirements, target/horizon, expected baselines, minimum fold support, sample size, primary metric and falsification criteria.
- **Do not freeze or execute a new predictive protocol unless a genuinely independent rationale and acceptable data scope exist.** The correct outcome can be `NO_NEW_HYPOTHESIS`.

### Q9 — Forward ledger and asset-identity readiness

- Audit Phase 21's three immutable XAU forecasts without changing them. Verify origin bar, commit timestamp, pending status, ledger chain and unchanged hashes.
- Determine required identity key: e.g., canonical symbol, provider/source, provider symbol, market/instrument type, interval, calendar/session semantics, currency, price/return convention, model ID/version, protocol ID, forecast-origin key, horizon and forecast creation timestamp.
- Define versioned identity compatibility and collision rules. No two assets or provider streams may share ambiguous forecast keys.
- Assess whether maturity requires observation count, valid session sequence and authenticated availability; explicitly distinguish operational assumption from proved PIT.
- Build an **isolated synthetic-only proof of contract** if implementation is justified. Do not accidentally commit real forecasts for other assets, score pending forecasts or mutate the Phase 21 ledger.
- Decide whether new forecast logging is technically ready, and exactly which external / operational conditions remain.

### Q10 — Model architecture and infrastructure state

- Which offline training, tuning, purged chronological split, model-card, evaluation and inference components actually run with known inputs?
- Which are only prototypes, synthetic fixtures or code skeletons? Is there persistent model registry, scheduler, running service or forecast logger?
- What would be the minimal safe next engineering unit after Phase 23? Prefer infrastructure that supports new prospective evidence rather than another adaptive backtest.
- Verify benchmark definitions and the fair cutoff of Phase 15.3; no silent reuse of stale or unfair Ridge/EWMA comparisons.

## 4. Bounded autonomous EDA loop

The Chief may iterate **across the above EDA questions** within one execution session to resolve dependencies, but this is **not unrestricted feature evolution**.

### Loop contract

```
Load mission + historical protocols
  -> Inventory & evidence graph
  -> Per-asset EDA + silver forensics
  -> Pairwise temporal alignment + macro/COT audit
  -> Target/data feasibility + historical dedup
  -> Independent adversarial review
  -> Identify unresolved diagnostic gaps
       -> if fixable from existing PostgreSQL and within budget: targeted EDA follow-up
       -> if requires nonexistent metadata or causes adaptive fishing: record limitation and stop
  -> Ledger identity readiness + artifact verification
  -> Final research decision + update EDA_MISSION.md
```

- **Pass 1:** answer all categories Q1–Q10 with as much evidence as exists; allow parallel independent EDA.
- **Pass 2:** at most **two targeted diagnostic follow-up cycles** to resolve *specific, recorded discrepancies or sensitivity questions* identified in Pass 1.
- No new feature-generation/model-fitting generations, no outcome-driven threshold/window changes, no repeated exploration until a favorable score appears.
- Predeclare any additional diagnostic comparison in the checkpoint *before computing it*; track attempts and negative results.
- For every loop record: question ID, prior evidence, new measurement, reason to continue, risk of multiple testing, and stopping rationale.
- Early stop if data source is absent, missing information cannot be reconstructed, results merely repeat prior findings, or the expected information value is too low.
- Agent failure or conflicting estimates trigger independent recomputation/audit; do not silently average or overwrite them.

## 5. Build, interfaces, artifacts

- Reuse code in `src/quant/eda/`, `src/quant/models/`, and existing data contracts; add small, testable modules only where necessary.
- Make a deterministic, read-only **Phase 23 CLI** using existing project conventions. Inspect actual entry points before choosing names; optionally support `--inventory-only`, `--outlier-audit`, `--eda-all`, `--ledger-contract-dry-run` and `--output-root` where consistent with the codebase. Do not invent an interface without implementing it.
- Required timestamped output directory:

  `reports/figures/YYYY-MM-DD_HH-mm-ss_phase23_comprehensive_multiasset_eda/`

- Output structured audit artifacts such as:
  - `run_summary.json`, `protocol.json`, `warehouse_inventory.json`, `source_lineage.json`
  - `data_quality_by_asset.csv`, `xagusd_extreme_event.json`, `outlier_sensitivity.csv`
  - `asset_eda_summary.csv`, `pairwise_alignment_matrix.csv`, `cross_asset_descriptive.csv`
  - `macro_cot_capability.json`, `target_feasibility.json`, `hypothesis_dedup.json`
  - `forecast_identity_contract.json`, `phase21_ledger_integrity.json`
  - `research_questions_answered.json`, `experiment_ledger.json`, `manifest.json`
  - interpretable figures under `plots/` organized by asset/topic
- These names are target outputs, not permission to fabricate unsupported findings or create empty placeholders. If absent, document why.
- Create one consolidated human-readable final report at `EDA/Final_Report/Phase23_Comprehensive_MultiAsset_EDA.md`. This is a report artifact, **not** an agent message or second shared memory.
- Every output file in the manifest must include deterministic SHA-256 and byte size. Include warehouse snapshot digest, code/protocol hash, seed (if applicable), timestamp convention, and read-only proof; do not persist raw warehouse rows, proprietary raw market data, unnecessary PII or per-origin forecasts in diagnostic artifacts.
- All plots must be generated from actual observations and visually inspected where possible, including extreme-event figures and alignment heatmaps.

## 6. Adversarial checks and acceptance criteria

**Before accepting conclusions** independently test at least:

1. Read-only PostgreSQL and stable snapshot identity; no writes.
2. Sorting, duplicate timestamps, null/nonfinite prices, impossible OHLC, gaps and round-trip return math.
3. Silver anomaly date/return reconstruction from adjacent observations and sensitivity without source modification.
4. Asset calendar mismatches, asynchronous sessions, no spurious causal same-date joins, no hidden forward-fill.
5. Macro/COT observation/release/revision leakage guard; missing historical timestamps remain clearly unknown.
6. Horizon target calculation and no future data in prospective feature availability at an assumed origin.
7. Constant-vector/undefined correlation behavior (regression from Phase 19.4) and no false `corr=1` fallback.
8. Known historical Phase 15.3/19.6 research conclusions are not reclassified as independent validation.
9. Phase 21 ledger immutability, deterministic hash chain, no duplicate asset key, no retrospective promotion, no pending score.
10. Determinism: same PostgreSQL snapshot + protocol reproduces tables, diagnostics and plots (allow only documented run timestamps/paths to differ).
11. Focused tests + full repository test suite (if safe; explicitly document any skipped suite and why), Python compilation, CLI help, `git diff --check`, artifact hashes and manifest consistency.

If a critical correctness condition fails, stop dependent analyses, repair it in isolated code/tests, rerun affected diagnostics and preserve an audit trail. Do not erase historical runs.

## 7. Completion and decision tree

The Chief must issue exactly one Phase 23 final decision:

- `EDA_COMPLETE_FORWARD_INFRA_READY` — all mandatory EDA questions answered or classified with explicit unknowns, critical data-quality issues characterized, and multi-asset ledger identity proven via isolated fixtures; **does not imply source/PIT or model validation**.
- `EDA_COMPLETE_RESEARCH_PROTOCOL_PROPOSED` — EDA complete and a truly distinct, falsifiable **proposed** protocol is justified; no model search was executed or protocol promoted to independent validation.
- `STOP_NO_NEW_EVIDENCE` — EDA comprehensive, but no defensible new predictive hypothesis or operationally useful next inference emerged; record negative findings.
- `FIX_DATA_OR_ALIGNMENT_BUG` — a demonstrated material bug needs repair/replay; do not interpret affected statistics as evidence.
- `INSUFFICIENT_DATA_OR_METADATA` — an essential descriptive/engineering requirement cannot be answered and blocks that scoped deliverable; do not let missing PIT alone block permitted *descriptive* EDA.

These are mutually exclusive *mission decisions*, not assertions of trading eligibility. Record sub-statuses separately for silver anomaly, pair alignment, target feasibility, PIT, and forward-ledger readiness.

### Final report must answer, in plain English (Thai short executive summary optional)

1. What empirical assets and data quality exist **today**?
2. What caused the silver extreme and what can/cannot be established?
3. Which descriptive findings survive outlier and calendar sensitivity?
4. How much of cross-asset/macro/COT information is usable under declared assumptions, and what is not PIT verified?
5. Which assets/targets/horizons are feasible, and why?
6. Which prior hypotheses already failed or are duplicates?
7. What is the **single next highest-impact step**, with evidence and prerequisites?
8. Which data/infrastructure gaps cannot be solved without additional time or inputs?
9. Were *any* new models fitted, new forecasts committed, holdouts accessed or protected labels scored? Report exact counts (expected zero).
10. What source snapshot, test results, run path, hashes and reproducibility checks support the conclusion?

## 8. Final chief-of-staff instructions

Start with repository inspection and `EDA_MISSION.md`. Delegate the independent data, EDA and forensics streams immediately. Run the complete bounded diagnostic loop, perform integration/adversarial checks, and update `EDA_MISSION.md` at key checkpoints. Do not stop after merely writing a plan unless a concrete blocker prevents execution. Do not ask the owner a series of questions that can be answered from PostgreSQL or existing docs.

Preserve all Phase 9–22 historical findings and the Phase 21 ledger. **No fabricated predictive win, no new feature fishing, no trading-performance claim.**

At the end, deliver the consolidated report, evidence-indexed Q1–Q10 answers, artifact directory, tests, residual unknowns, and the one final research decision.
