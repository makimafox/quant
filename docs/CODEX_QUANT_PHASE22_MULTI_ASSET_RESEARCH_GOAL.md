# Codex Goal — Phase 22: Multi-Asset EDA, Target Discovery & Controlled Forecast Research

> **Execution mode:** Long-horizon, multi-agent, evidence-driven academic research  
> **Orchestrator:** `$chief-of-staff`  
> **Empirical source:** Existing PostgreSQL warehouse only, read-only  
> **Shared agent memory:** `EDA_MISSION.md` only; Chief of Staff is the sole writer  
> **Starting state:** Phase 21 `FORWARD_LEDGER_READY_PENDING_NEW_OBSERVATIONS`; Phase 20 `STOP_NO_NEW_EVIDENCE` for the repeatedly inspected XAUUSD development sample.

## 0. Mission

Expand research beyond the XAUUSD-only trajectory by inventorying and diagnosing **all available PostgreSQL financial datasets**, developing **asset-specific and carefully aligned cross-asset hypotheses**, and determining whether any genuinely distinct, methodologically defensible new research protocol should be frozen. Reuse the existing EDA, feature, validation, and Phase 21 forward-ledger infrastructure. **Do not force feature selection, train unrestricted model grids, or mislabel historical backtests as prospective evaluations.**

This is a classroom/academic research project. The owner confirms authorization for use of the existing warehouse data for this work; record that as **owner-provided authorization**, not as independently authenticated vendor documentation. Missing historical PIT proof is a limitation, not a blocker to clearly labeled exploratory work. Do not claim validated PIT, independent predictive performance, or trading readiness.

### Concrete success criteria

1. A reproducible PostgreSQL-only inventory and multi-asset EDA with asset-level data capability cards.
2. A precise study of calendar/session, frequency, missingness, and time-availability assumptions before any cross-source predictive join.
3. Target feasibility assessments per asset and a deduplicated hypothesis ledger linked to Phase 9–21 findings.
4. At most one **new frozen, bounded empirical protocol** if a genuinely new and sufficiently supported question emerges; otherwise stop with an explicit reason.
5. A design and, where justified, tested implementation to extend the Phase 21 **forecast ledger** to multiple assets without modifying historical committed forecasts.
6. Full verification, tests, reproducible artifacts and a clear readiness/limitations report.

## 1. Initial facts — verify, do not assume

The prior read-only PostgreSQL diagnostic reported:

| Source | Reported rows | Reported coverage / notes |
|---|---:|---|
| `market_prices` | 12,706 | XAUUSD 2,582; XAGUSD 2,582; `^GSPC` 2,513; `^VIX` 2,515; `DX-Y.NYB` 2,514 |
| `macro_indicators` | 6,380 | CPIAUCSL 118; DFF 3,653; DFII10 2,609; some missing values |
| `cot_positioning` | 522 | Weekly GOLD/CFTC |
| `quant_daily_features` | 2,068 | Derived rows; **not** an independent dataset |
| `view_gold_eda_daily` | 2,068 | View of derived data, **not** a second independent source |

Coverage was approximately 2016–2026, but exact dates, database schema, source labels, time zones, and freshness must be inspected from the live warehouse and existing project evidence. Never claim that date-only labels prove feature availability.

**Critical prior findings:** Phase 15.3's 2,076-row XAUUSD sample was bounded by an intentional 2024-11-20 exclusive cutoff; EWMA(0.94) had the lowest pooled development QLIKE at h=1/5/20 in a matched-cutoff comparison, with some familywise intervals crossing zero. Phase 19.6 concluded the OHLC gap/range-asymmetry family did not pass the continuation gates; Phase 20 found no justified new XAUUSD hypothesis on that same inspected sample. Phase 21 recorded three EWMA forecasts for origin 2026-11-05 in a separate append-only SQLite ledger, with zero matured outcomes. **Preserve all these conclusions and artifacts.**

## 2. Non-negotiable constraints

- **PostgreSQL is the only empirical market/macro/COT source.** Do not fetch from TradingView, Yahoo, FRED, CFTC, CSV mirrors, or any other external provider. Read queries only; never write to warehouse tables or mutate source observations.
- Read code, `docs/`, `output/pdf/Complete_EDA_Compendium.pdf`, existing reports, manifests, and `EDA_MISSION.md` before implementation. The PDF and docs supply methodological knowledge, not substitute market data.
- Build under existing modules in `src/quant/eda/` and `src/quant/models/`; inspect their actual structure first. Avoid duplicate pipelines.
- New run-specific figures, metrics, protocols, and manifests go under `reports/figures/YYYY-MM-DD_HH-mm-ss_phase22_multi_asset/` (collision safe). No raw warehouse rows, sensitive configuration, credentials, or per-origin protected labels in artifacts.
- `EDA_MISSION.md` is the **only shared Markdown used for agent communication, decisions, progress and long-term memory**. Only Chief edits it; preserve history. Code/reports/artifacts are normal deliverables, not additional agent memory files.
- Keep **historical research**, **newly proposed historical experiments**, and **prospectively committed forecasts** strictly separate. Do not reuse Phase 21 committed forecasts, change their timestamps or backfill a prospective status.
- Use train-only transformations; explicit forecast origin; safe target horizon alignment; chronological splits, label purging/embargo where appropriate; negative controls; repeated-run checks; multiple-hypothesis correction; and an immutable experiment ledger.
- No live execution or financial trading system. No claims of verified source timing, causal relationships, profitability, or independent model validation.
- No permission-verification loop solely because provenance metadata is missing: owner-provided authorization supports the academic workflow, but do not fabricate source evidence.

## 3. `$chief-of-staff` agent plan

Delegate independent read-only analyses in parallel, with isolated code ownership. The Chief coordinates dependencies, integrates work, and alone updates `EDA_MISSION.md`.

### Agent A — Warehouse Inventory & Data Contract

Inspect actual PostgreSQL schemas, instruments, columns, time representations, units, duplicates, OHLC coherence, missingness, coverage by instrument, source labels, derived view lineage and recent arrivals. Report query assumptions and an **observed** date/frequency capability matrix. Distinguish price levels, return series, rates, volatility-index levels, and positioning series. Preserve a non-sensitive schema/provenance fingerprint, not raw rows.

### Agent B — Multi-Asset EDA

Perform asset-specific descriptive EDA: log returns where valid, missing-observation calendar, heavy tails, outliers, rolling variance, volatility clustering, volatility-of-volatility, autocorrelation, regime behavior and measurement differences. For `^VIX`, do not blindly treat the index level as an asset price or implied volatility of gold. For CPI, DFF, DFII10 and COT, honor series frequency/units and missingness. Charts must say **descriptive**, not predictive.

### Agent C — Cross-Market Calendar & Alignment

Construct an explicit, configurable alignment contract for XAUUSD/XAGUSD/equity/VIX/DXY data. Identify exchange calendars, gaps, weekends, timezone and close-time ambiguity, and same-date lookahead risks. Default cross-series same-day signals to **descriptive only** unless a conservative predeclared lag/availability assumption is implemented and tested. Do not forward-fill unknown announcements across dates as though they were historically known. For macro/COT, make release/vintage limitations explicit; non-verifiable predictive uses should be excluded or labeled assumption-based exploratory with stronger lag sensitivity tests. Include leading/lagging direction checks and calendar-perturbation tests.

### Agent D — Target & Hypothesis Design

Read the deduplicated Phase 9–20 registry and negative results before proposing any new target or feature. Evaluate per-asset feasibility for return, cumulative future realized variance (h=1/5/20), risk/exceedance and volatility regime targets. Consider genuinely distinct questions such as **silver's own variance**, **equity volatility**, or **cross-asset relationships**, rather than relabeling repeatedly tested XAUUSD transformations. Report usable sample sizes, label overlap, class imbalance, missingness, baseline suitability and expected evaluation power. Do not claim feasibility solely from row counts.

### Agent E — Modeling & Statistical Protocol

Reuse approved baseline methods: training mean, rolling variance, fixed EWMA(0.94) where applicable, and a justified asset-specific baseline. Verify any model's variance unit, horizon aggregation and nonnegativity. If model research is warranted, freeze the target, origin and cutoff convention, model/feature set, splits, hyperparameters, baselines, primary metric, negative controls and multiple-testing family **before** fitting. QLIKE applies to positive variance forecasts and target variance; other targets need suitable prespecified losses (e.g. Brier score for binary outcomes). No unbounded model/feature evolution. Preserve EWMA's XAUUSD status as historical development evidence, not automatically the winning baseline for other assets.

### Agent F — Forward Ledger & Adversarial QA

Audit Phase 21's existing SQLite append-only forecast ledger. Design asset-scoped identity keys: `source/instrument/symbol`, frequency, information cutoff, origin, created/committed timestamps, horizon, forecast units, model/version/protocol hash and input snapshot hash. Ensure no collisions across assets and no duplicate commitments; isolate model artifacts, keep prior ledger hash chain intact, and never mutate Phase 21 records. Add focused tests using synthetic fixtures and, if safe, bounded read-only warehouse data. No new prospective forecast must be committed for historical origins or already-known target outcomes. New ledger entries are allowed only when their data-origin timing and maturity policy pass; otherwise produce a readiness report.

## 4. Bounded stages and decision gates

### Stage 0 — Repository preflight

Identify actual modules, CLI entrypoints, migration practices, existing frozen protocols, current Phase 21 ledger records, test-safety profile, and Phase 20 history index. Take a read-only warehouse snapshot. Confirm there is no unexpected DB write pathway. Freeze the inventory protocol and initial output schema.

**Gate 0:** If database reads or tests could mutate source tables/ledgers, isolate and fix the safety issue before proceeding.

### Stage 1 — Multi-asset EDA (mandatory)

Produce a compact inventory, data capability cards, distribution and volatility plots, session-calendar/missingness matrix, and descriptive cross-asset relationship map with alignment caveats. Show per-asset target feasibility. Use multiple agents in parallel where safe.

**Gate 1:** No predictive cross-source join may be called causal/PIT-safe just because timestamps share a calendar date.

### Stage 2 — Hypothesis review (mandatory)

Deduplicate against the prior registry. For each candidate research question record: target asset, target formula, source and measurement semantics, forecast origin, timing assumptions, new information content, independent baseline, required observations, failure modes and novelty relative to previous phases. Recommend **no more than two hypothesis families for consideration**, and do not automatically test them.

**Gate 2:** If no sufficiently distinct, credible hypothesis is found, record `STOP_NO_NEW_EVIDENCE`. Continue engineering only if it directly supports safe forward logging.

### Stage 3 — Protocol freeze (conditional)

Only after a positive novelty and feasibility review, freeze **one bounded** protocol for a subsequent Phase 22.1 (default: plan/protocol only, no empirical search in Phase 22). Define model candidates, at most three horizons, at most three feature definitions, chronological folds, train-only tuning, uncertainty method, missing-data rules, and total trial counting. Note that any new historical analysis on familiar samples is **adaptive development research**, not an independent holdout.

**Gate 3:** No post-hoc threshold changes or ad hoc extension of the search budget to obtain a favorable finding.

### Stage 4 — Multi-asset forward readiness (mandatory)

Validate the Phase 21 ledger contract and extension, generate a safe idempotent multi-asset design, and tests for origin/commit-time semantics, maturation, duplicate identities, invalid horizons, missing rows, clock regressions and append-only immutability. Where no genuinely new data exists, do not create fake forecasts or claim evaluation progress. Prefer not to commit any real new forecasts in Phase 22 without an explicit independently frozen origin/commit policy.

### Stage 5 — Verification, reporting and handover

Run targeted suites, available safe full-repository tests, compilation, CLI smoke checks, `git diff --check`, manifest size/SHA-256 validation, and a same-seed reproduction. If full tests cannot be safely run, explicitly state scope and why; never silently claim full coverage. Visually inspect charts. Write final findings to report artifacts and succinctly checkpoint the status and next action in `EDA_MISSION.md`.

## 5. Failure-prevention checklist

- Ensure prices, returns, variances, volatility indices, macro rates and COT positions are not treated as interchangeable units.
- Avoid comparing QLIKE scores across horizons with different cumulative target scales.
- Do not calculate rolling statistics using future observations; fit imputation, scaling, centering and feature transforms on training folds only when model-dependent.
- Do not use date-only market labels as authenticated release timestamps; enforce sensitivity analyses when exploratory lag assumptions are used.
- Cross-asset holiday mismatch, stale forward fills, missing bars and different intraday closes must not silently create zero returns or leakage.
- Count all proposed/tested hypotheses for multiplicity control. Never present highly correlated or reused samples as independent confirmations.
- QLIKE must handle strictly positive forecast variances with documented numerical floor; audit extreme loss contributions and finite results.
- Historical predictions recomputed today are not prospective commitments. Record origin date distinct from actual system `committed_at`.
- Do not overwrite Phase 21 SQLite ledger, hashes, run metadata or saved negative results.
- Repeatable software outputs, verified checksums and green tests do not establish predictive power.

## 6. Expected artifacts

Within timestamped `reports/figures/` run folder, produce, as appropriate:

- `warehouse_inventory.json` and `asset_capability_matrix.json`
- `eda_summary.json`, descriptive multi-asset figures and plots index
- `alignment_contract.json` and `timing_assumptions.json`
- `target_feasibility.json` and `hypothesis_novelty_review.json`
- `phase22_1_protocol.json` **only if justified and frozen**
- `forecast_ledger_readiness.json` (without copying protected ledger contents)
- `run_summary.json`, source/code digest, tests summary and `manifest.json` with SHA-256/size checks

Research report may follow existing `EDA/Final_Report/` naming, e.g. `Phase22_Multi_Asset_Research.md`. **This is a report deliverable, not another agent memory file**. `EDA_MISSION.md` remains the only shared checkpoint.

## 7. Final decision contract

Return exactly one primary decision:

- `READY_FOR_BOUNDED_PHASE22_1` — new nonduplicative hypothesis and pre-registered protocol, **not** a model-performance claim.
- `MULTI_ASSET_FORWARD_LEDGER_READY` — no new historical hypothesis, but safe extension of forecast logging is verified; actual commitments may still be pending new observations.
- `STOP_NO_NEW_EVIDENCE` — no justifiable new hypothesis or safe new forecast opportunity.
- `FIX_DATA_ALIGNMENT_OR_LEDGER_BUG` — material integrity defect found; do not proceed until corrected.

Always report separately:

1. Engineering/test readiness.
2. Empirical descriptive EDA findings.
3. Whether any **new model fitting was actually run** (default: none for Phase 22).
4. Whether **real prospective forecasts were actually committed/matured/scored**.
5. Unverified historical PIT/independent validation limitations.

## 8. End-of-task response

The Chief of Staff must report: datasets examined; factual inventory and descriptive findings; exact cross-asset timing assumptions; new hypothesis novelty and gate decisions; forward-ledger compatibility and whether any actual commitments occurred; tests/reproducibility/manifests; final decision; paths to artifacts and `EDA_MISSION.md` checkpoint.

**Start now.** Inspect the repository and the mission checkpoint first. Delegate independent agents. Implement the bounded diagnostic and infrastructure work; do not just write another plan. If a stop condition is reached, stop responsibly with a reproducible negative result rather than forcing a feature or model selection.
