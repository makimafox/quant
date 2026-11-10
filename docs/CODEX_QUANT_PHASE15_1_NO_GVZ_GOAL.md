# Codex Goal — Phase 15.1: Autonomous Daily Gold Volatility Research (No GVZ)

## Mission

Invoke `$chief-of-staff` to orchestrate a long-horizon, evidence-driven research and engineering mission. Continue the existing quant project without requiring GVZ, Cboe permissions, licensed intraday feeds, or authenticated historical PIT evidence **for exploratory work only**. Use already available, lawfully usable daily OHLC data, primarily XAUUSD. Discover other eligible project data, but do not invent fields, data sources, or timestamps.

**Research status:** `RESEARCH_ACTIVE` / `UNVERIFIED_EXPLORATORY_REAL`.
**Verified PIT / independently validated performance / trading-readiness claims:** `NO-GO`.
**Primary deliverable:** reproducible daily volatility and risk forecasting research with causal features, rigorous development-only evaluation, diagnostics, controlled evolution, and clearly recorded negative findings.

## Ground truth and continuity

1. First inspect `EDA_MISSION.md`, `src/quant/eda/`, `src/quant/models/`, the available project data inventory, `docs/`, and `output/pdf/Complete_EDA_Compendium.pdf` if present.
2. Preserve the Phase 9–15.0 experiment history and prior `STOP_NO_EVIDENCE` decisions. Do not rebrand previously tried ideas as novel independent evidence.
3. The previous proposed intraday co-jump / GVZ study is **parked**: no fetching, storing, reconstructing, or inferring GVZ. Do not make it a blocking dependency. Do not fabricate intraday information from daily candles.
4. Respect applicable licenses/terms for all other sources. If a source is restricted or ambiguous, skip that source and continue with eligible daily XAUUSD data.
5. No external PIT verification is required for `UNVERIFIED_EXPLORATORY_REAL`; preserve the existing strict verified-PIT gate and never alter an exploratory label to `VERIFIED_PIT`.

## Agent orchestration

Use `$chief-of-staff` as coordinator, delegating independent tasks in parallel where supported. Assign disjoint code ownership and integrate only after tests:

- **Knowledge & Source Agent:** inspect existing knowledge/PDF/docs/data, map available OHLC fields, session semantics, missingness, source restrictions, and prior negative results.
- **EDA & Target Agent:** examine realized volatility distributions, volatility clustering, tails, zero/irregular ranges, gaps and regimes; formulate exact forecast origins and volatility/risk targets.
- **Feature Evolution Agent:** develop causal lagged daily OHLC features from stated hypotheses; maintain feature lineage and redundancy checks.
- **Model Agent:** implement and benchmark strong volatility-specific baselines and limited transparent models using only the development data.
- **Validation & Adversarial Agent:** challenge timestamp assumptions, horizon overlap, leakage, purging, embargo, preprocessing, fold consistency, multiple comparisons, and suspicious performance.
- **Integration Agent:** CLI, tests, deterministic artifacts, checksums, summaries, figure inspection.

**One shared communication/memory Markdown:** `EDA_MISSION.md` only. The chief is its sole writer; subagents communicate via delegated task results rather than concurrently editing this file. Preserve completed milestones, research decisions, tested hypothesis registry, budget, blockers, next steps, and resumption instructions. Ordinary structured run artifacts (JSON/CSV/model cards/figures) are allowed; do not create additional shared agent-memory Markdown files.

## Workstream A — Data audit and target definitions

- Inventory all project market/macro/COT inputs, but start with usable daily XAUUSD OHLC. Check units, nonpositive/invalid OHLC, `low <= min(open, close) <= max(open, close) <= high`, duplicates, gaps, frequency and session ambiguity.
- Define prediction origin explicitly (e.g. after the last fully observed daily candle, with an assumed conservative bar lag); record this as an **assumption**, never historical proof of availability.
- Explore volatility-focused targets, with formulas, units and horizon semantics fixed before scoring:
  - next-horizon realized variance / realized volatility from **future** close-to-close log returns (targets only);
  - optionally next-day absolute return and a predeclared large-move indicator (threshold determined from training only).
- For h=1/5/20, document whether targets are daily average, sum, or annualized; avoid confusing cumulative return with volatility. Ensure a model cannot view any overlapping future returns in input features.
- Investigate target persistence, zero/low variance, heavy tails and sample sizes per fold. If target definition is invalid or data inadequate, stop that branch and document why.

## Workstream B — No-GVZ feature families

Create only features calculable from **previously completed** daily bars and with explicit rolling-window warmup/shift rules. Start with a small hypothesis-led set:

1. Close-to-close historical volatility: rolling standard deviation of log returns; multiple precommitted windows.
2. EWMA variance/volatility, with initial state and decay parameters estimated on training data or frozen before evaluation.
3. Parkinson range variance: squared log(high/low), aggregated over historical windows; note assumptions and sensitivity to market structure.
4. Garman–Klass OHLC variance using log(high/low) and log(close/open); note potential drift/jump sensitivity.
5. Rogers–Satchell OHLC estimator as a robustness alternative when appropriate.
6. Range, true range / ATR-like measures, high–low relative range, open–close body, and gap proxies (clearly distinguish market gaps from feed/session artifacts).
7. Historical volatility-of-volatility, normalized range, lagged realized variance, and regime indicators computed with trailing data only.
8. Optional cross-asset *descriptive* or exploratory predictors only if documented session/lag assumptions are sufficient for a conservative sensitivity analysis; missing publication-time metadata must not be silently treated as same-day availability. Macro/COT need explicit publication and revision-lag assumptions or remain excluded.

Avoid feature explosion. Every candidate must have: ID, economic/statistical rationale, formula, source fields, past-only availability contract, horizon relevance, parent IDs, parameter budget, and test outcomes. Use train-fold correlation clustering / ablations to prune highly redundant candidates.

## Workstream C — Model comparisons

Use suitable targets and baselines for volatility rather than returning automatically to Ridge return prediction:

- Train-only constant mean/median variance (as appropriate), last-observed volatility, historical rolling variance, and EWMA forecasts.
- Optionally GARCH(1,1) if dependencies, optimizer behavior and convergence tests are supported; handle failed fits explicitly rather than inventing output.
- Simple regularized regressions with nonnegative target handling (e.g. log variance with inverse transform and correct bias caveat), plus one interpretable nonlinear competitor only if justified.
- Compare matched target units and identical folds; use RMSE/MAE, and suitable variance forecast losses (e.g. QLIKE with safe positive floors), plus uncertainty intervals from time-series-aware resampling.
- Report horizon-level baseline deltas, fold-level error distributions, ablations, regime slices, calibration and computational cost.
- Baseline beating is not sufficient for a trading claim, and no benchmark is an independent holdout.

## Workstream D — Evaluation and evolution

1. Freeze a protocol **before** each experiment batch: hypothesis family, features, targets, chronological folds, train-only transforms, metrics, baselines, lag scenarios, selection and stopping rules, seed, and evaluation budget.
2. Use chronological nested walk-forward splits. Purge overlapping h-step labels at boundaries; embargo when required by feature/target construction. Keep the previously inspected later segment labeled `ADAPTIVE_DEVELOPMENT`, not untouched holdout.
3. Fit all transformations, scaling, regime thresholds, imputers, hyperparameters, feature selectors and redundancy filters only within the relevant training folds.
4. Run conservative lag-sensitivity checks (at minimum 1/2/3 completed-bar delays) and document how prediction origin and target stay aligned. A lag test is not proof of PIT.
5. Use appropriate family-wise correction / false discovery controls and a cumulative experiment ledger across earlier phases; do not reset the historical search count to manufacture significance.
6. Check shuffled-label / time-shift negative controls where valid; passing is only a sanity check.
7. **Evolution loop**: `READ KNOWLEDGE & HISTORY -> EDA -> HYPOTHESIS -> CAUSAL FEATURE/TARGET -> EVALUATE -> ADVERSARIAL REVIEW -> RETAIN / REVISE / REJECT / STOP`.
8. If progress stalls, delegate one fresh EDA/knowledge review to propose a genuinely different, pre-specified hypothesis using existing legitimate data. Do not mutate rolling windows at random or rerun the same segment until a positive metric appears.
9. No overall lifetime generation cap is required, but **each execution session must declare a bounded budget before testing** (default <= 3 generations, <= 12 new feature definitions, <= 2 target families, <= 2 new model families). A next session needs an explicit rationale and budget recorded by chief. Stop early on repeated null results, insufficient samples, unresolved rights, or no material new information.
10. Retain negative results and exact `STOP_NO_EVIDENCE` / `STOP_NO_NEW_HYPOTHESIS` / `BLOCKED_SOURCE_RIGHTS` reason codes. Never force feature selection.

## Workstream E — Code organization and run outputs

- Keep EDA and feature logic in `src/quant/eda/`, modeling in `src/quant/models/`, and relevant tests in `tests/`; reuse the existing CLI/config/contracts rather than duplicating pipelines.
- Store each run under `reports/figures/YYYY-MM-DD_HH-mm-ss_xauusd_phase15_1_daily_volatility/`, with collision-safe suffixing.
- Save diagnostic figures, fold coverage, target distributions, volatility panels, baseline comparisons, feature clusters, per-regime errors, and lag sensitivity when supported by data.
- Save frozen protocol, dataset/feature provenance, experiment ledger, fold-by-fold predictions/metrics, model cards, run summary, warnings, and SHA-256 + byte-size manifest. Distinguish figure outputs from other machine-readable artifacts.
- Ensure deterministic reruns where expected, robust errors, isolated train/test transformations, and no overwrite of existing run folders.
- Run focused tests and full repository tests, `git diff --check`, and visually inspect key plots. Verify manifest hashes/sizes.

## Acceptance criteria

- [ ] No GVZ or unlicensed intraday dependency, no fabricated intraday candles.
- [ ] A validated-by-code (not verified-PIT) daily volatility target/feature pipeline with exact origins, shifts, units, and data checks.
- [ ] Reproducible nested walk-forward baseline comparisons, fold-wise metrics and bounded evolution ledger.
- [ ] Causal-feature and leakage tests, including boundary/overlap and lag sensitivity.
- [ ] Timestamped figures, frozen protocol and checksummed manifest.
- [ ] `EDA_MISSION.md` updated by chief with negative results, decisions and resume state.
- [ ] Output clearly says `UNVERIFIED_EXPLORATORY_REAL`, `NOT INDEPENDENTLY VALIDATED`, `NOT FOR TRADING`.

## Final response contract

Report: what was implemented; exact inputs; target/horizon definitions; features and baselines; per-fold and aggregate comparisons; what improved or failed; which assumptions could change conclusions; tests/checks; paths to retained artifacts; and one of `CONTINUE_WITH_NEW_HYPOTHESIS`, `STOP_NO_EVIDENCE`, `STOP_NO_NEW_HYPOTHESIS`, or `BLOCKED_SOURCE_RIGHTS`.

Do not make profitability, verified PIT, independent holdout, or production trading claims. If daily OHLC is not legally usable, report the rights blocker and use synthetic data solely to test engineering.

**Start now:** inspect `EDA_MISSION.md` and repository reality, invoke `$chief-of-staff`, delegate independent tasks, freeze the first protocol, implement and test the highest-value no-GVZ daily-volatility experiment. Do not ask to obtain GVZ or intraday data as a prerequisite.
