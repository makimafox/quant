# Phase 20 — Evidence-Driven Research Reset

**Decision: `STOP_NO_NEW_EVIDENCE`**  
**Scope:** continuity audit, read-only PostgreSQL capability inventory, descriptive target feasibility, hypothesis de-duplication. No models were fitted, no features were searched or scored, no holdout partition was accessed, and no future experiment protocol was approved.  
**Status:** `UNVERIFIED_EXPLORATORY_REAL` · not independently validated · not for trading.

## Decision

No genuinely distinct and adequately supported hypothesis survived the Phase 20 review. The warehouse contains real daily XAUUSD observations and the frozen Phase 19 window remains data-quality clean. That confirms descriptive capability; it does not create new evidence. The XAUUSD history has already been repeatedly inspected, no sealed access-logged holdout is documented, and the new candidate directions either duplicate prior work, merely re-express the existing target, or lack enough independent evidence to justify a fresh search. We therefore stop without freezing a Phase 20.1 model protocol.

Phase 19.6 remains the canonical decision for the old gap/range family: `G1_DIAGNOSTICS_NEGATIVE`, no selection, and no G2/G3 or outer candidate scoring. None of the historical results or thresholds was changed.

## Continuity and sample reuse

The machine-readable [research history index](../../reports/figures/2026-11-08_16-46-29_xauusd_phase20_research_reset/research_history_index.json) maps Phases 9–19.6 to their reports, goals, protocols, targets, families, models, and outcomes. In summary:

- Phases 9–12 covered forward returns/volatility, close-derived predictors, OHLC range/body estimators, redundancy screens and Ridge baselines.
- Phases 13–14.1 examined cross-source readiness and XAUUSD/VIX-type combinations; eligibility/timing problems remain.
- Phase 15.3 tested cumulative forward realized variance at h=1/5/20 against training-mean, rolling, EWMA(0.94), GARCH(1,1), fixed-panel Ridge and daily HAR-style Ridge. EWMA had the lowest pooled QLIKE on that matched but reused development sample; intervals and tail sensitivity limit the interpretation.
- Phases 19.2–19.6 tested the frozen OHLC downside gap/body/range family with Ridge/ElasticNet. Phase 19.6 found 24 non-comparable identities due to constant vectors and zero of 30 comparable identities passing all continuation gates.
- Phase 18's intraday co-jump mechanism is distinct in concept, but the warehouse has date-grain bars and no intraday/event table; a daily proxy would not test that claim.

Phase 17 records repeated earlier XAUUSD exploration through 2026-11-04. The canonical 2,076-row window from 2016-11-06 through 2024-11-19 is therefore adaptive reuse. The warehouse now reaches 2026-11-05, but a later label and current max date do not prove an untouched sample. The repository does not document a protected, sealed real-data holdout or complete access ledger.

## Read-only warehouse capability

The audit used the existing PostgreSQL connector in a `REPEATABLE READ, READ ONLY` transaction. The final audit matched the canonical snapshot hash exactly. The four public base tables are `market_prices`, `macro_indicators`, `cot_positioning`, and `quant_daily_features`.

| Source | Current aggregate coverage | Predictive timing limitation |
|---|---|---|
| XAUUSD, XAGUSD | TradingView-labeled, daily, through 2026-11-05 | date labels do not authenticate feed identity, bar completion, revisions, or availability |
| DX-Y.NYB, ^GSPC, ^VIX | yfinance-labeled; interval metadata not supplied | daily labels do not establish a common session cutoff |
| DFII10, DFF, CPIAUCSL | FRED rows present; 110 DFII10 and 1 CPI value null in current inventory | observation date does not prove release time or historical vintage |
| GOLD COT | 522 weekly report-date rows, current through 2026-11-03 | report date does not prove public release time or vintage |
| `quant_daily_features` | 2,068 rows through 2026-11-05 | wide-table alignment/carry does not authenticate historical PIT |

In the exact frozen XAU study window, 2,076 rows and 2,076 distinct dates run from 2016-11-06 to 2024-11-19. The source identity is `tradingview` / `OANDA:XAUUSD` / `1d`; the SHA-256 is `0e3488d253902f3dde22d898d68abdef498277b3f01db46c9785388ee097d350`. Duplicate dates, null OHLC, invalid OHLC flags, nonpositive prices and incoherent OHLC rows were all zero. Calendar gaps were 1 day (1,653), 2 days (3), 3 days (400), and 4 days (19). Without an authenticated trading calendar, those are date spacings only, not counts of missing sessions.

Pairwise counts of macro/COT/market dates coinciding with XAU dates were restricted to the frozen study window and saved in `warehouse_capability.json`. These are calendar-date intersections only; none establishes that a predictor was known at an after-close forecast origin. The aggregate availability figure is [here](../../reports/figures/2026-11-08_16-46-29_xauusd_phase20_research_reset/final_audit_03/warehouse_availability.png).

## Target feasibility (descriptive only)

The existing target is cumulative forward realized variance
\[RV_{t,h}=\sum_{j=1}^{h}(\log C_{t+j}-\log C_{t+j-1})^2,\quad h\in\{1,5,20\}.\]
The origin is assumed to be after the labeled close at t; availability is unauthenticated. Only labels ending strictly before 2024-11-20 were counted.

| Horizon | Usable labels | floor(n/h), geometric only | Median RV | p95 RV | Maximum RV | Largest 1% share of target sum |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2,075 | 2,075 | 0.0000214 | 0.0003090 | 0.003450 | 17.44% |
| 5 | 2,071 | 414 | 0.0002446 | 0.001007 | 0.004629 | 8.95% |
| 20 | 2,056 | 102 | 0.001132 | 0.003460 | 0.010329 | 6.04% |

All measured cumulative variance labels were positive. Daily log returns had standard deviation 0.8548%, excess kurtosis 3.32 and lag-one autocorrelation of squared returns 0.070. Target distributions are right-tailed, especially at h=1 (excess kurtosis 115.18); the largest 5% of absolute target values account for 40.51%, 24.91% and 18.95% of h=1/5/20 target sums. Calendar-year return SDs are descriptive; 2020 was 1.20% versus 0.61% in 2017, but no formal structural-break date was estimated. The [target plot](../../reports/figures/2026-11-08_16-46-29_xauusd_phase20_research_reset/final_audit_03/target_descriptives.png) shows quantiles only.

`floor(n/h)` is a maximum geometric count of disjoint horizon origins, not effective sample size or independent event count. Overlap and serial dependence remain. These descriptive results do not select a target by score, and no target model was fit.

The target design audit separately evaluates cumulative variance, normalized variance, tail exceedance, regime state/transition, future volatility-of-volatility, conditional shock magnitude, and future close drawdown depth. Each card gives the formula, units, timing, label availability, appropriate baseline, falsifier and reuse/ESS limits. No candidate is approved: normalized variance is a rescaling; regime slices and downside/tail questions overlap existing work; volatility-of-volatility has an earlier feature analogue and uncertain novelty; shock magnitude and drawdown overlap prior return/tail features; no independent evidence sample exists.

## Source-to-hypothesis map

| Evidence | Location | Meaning for Phase 20 |
|---|---|---|
| Heavy tails, squared-return dependence, changing volatility | Compendium pp. 13–18, synthesized in `Phase16_Research_Synthesis.md` “Stylized facts” | Descriptive motivation, not a new predictive result |
| EWMA, GARCH, rolling and HAR-style comparisons | `Phase16_Research_Synthesis.md` “Phase 15.3 fair-cutoff result”; Phase15.3 frozen protocol and outputs | Persistence families already tested on reused data |
| Regime-state and tail-risk coverage | Phase15.3 `fold_metrics.json`; Phase16 risk-state section; Phase17 “Research-question assessment” | Regime/tail concepts are not new enough to restart by themselves |
| Daily OHLC gap/range failure | `Phase19_6_Failure_Attribution.md` “Findings” | Closed negative family; no reopening |
| Intraday co-jump infeasibility | `Phase18_CoJump_Feature_Research.md` “Decision” and warehouse inventory | Daily bars cannot measure the proposed intraday mechanism |
| Macro/COT release and vintage unknowns | `Forecasting_Handover.md` §§4–6; Phase18 report | Calendar matching does not establish causal-time alignment |

The repository's exploratory knowledge PDF reports heavy tails, volatility clustering and changing rolling volatility; these are established descriptive properties of examined data, not evidence that any proposed feature improves a forecast. Possible economic mechanisms remain conjectures and are labeled separately in `hypothesis_catalog.json`.

## Engineering, audit trail and verification

A small reproducible descriptive runner was added at `src/quant/eda/phase20_research_reset.py`. It opens an explicit PostgreSQL repeatable-read read-only transaction, validates the frozen snapshot hash, keeps row values and per-origin targets in memory, and writes aggregate JSON/figures only. Five focused synthetic-software tests cover aggregation determinism/nonfinite handling, chronology and duplicate rejection, strict cutoff label exclusion and calendar-spacing aggregation. No synthetic fixture enters empirical artifacts.

One initial run reached aggregate JSON writes and failed during plotting (`p50` versus `median`). A1 records the narrow plotting correction. A2 adds the required calendar-date overlap and spacing aggregates. A3 restricts intersections to the frozen development window. Failed and superseded runs remain in the run directory, clearly labeled in `run_summary.json`; final amended runs 03/04 reproduce byte-identical output JSON and PNGs. No raw warehouse rows, target rows, forecasts, losses, or credentials were written.

Verification: an independent adversarial review passed the target coverage, history index, no-go rationale, and aggregate-only artifact scope. The full repository suite `PYTHONPATH=src ./.venv/bin/python -m unittest discover -s tests -v` passed **419 tests, 1 skipped**. The Phase20 focused suite passed **5/5**. Module compilation, CLI help, deterministic second-run comparison, manifest hashing, and `git diff --check` passed. The one skip is retained from the repository's conditional integration coverage; no Phase20 model-run integration is required.

## Next action

Stop new feature evolution on the current evidence. Reopen only with a separately approved research question and materially new evidence: a documented immutable source/version, an access ledger proving the sample was not previously inspected, an appropriate event/release clock for the claim, and enough post-cutoff observations for the chosen horizon. Preserve `UNVERIFIED_EXPLORATORY_REAL`, no independent-validation status, and no-trading status until those requirements are met.
