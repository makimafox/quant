# Phase 28 Preregistration Candidate — Fixed ^GSPC Variance Panel

**Status: DRAFT ONLY — not executed.** Phase 27 decision candidate: `FEATURE_PROTOCOL_READY_FOR_BOUNDED_OFFLINE_STUDY`. This design is exploratory development on previously inspected PostgreSQL history. It is not independent validation, verified PIT, live forecast permission, or a trading study.

## Primary question and scope

On the native row order of PostgreSQL `market_prices` `^GSPC`, does one fixed Ridge model using a fixed four-feature own-series variance panel reduce cumulative realized-variance QLIKE versus fixed EWMA(0.94), at native horizons h=1, 5, and 20? The asset and variance target were identified as an exploratory candidate in Phase 23 target-feasibility review. This does not search or rank feature families.

- **Source:** PostgreSQL `public.market_prices` only; stable key `(symbol, trade_date)`. Phase 27 metadata snapshot had 2,513 `^GSPC` rows labeled 2016-11-07 through 2026-11-05. Future execution must capture a repeatable-read/read-only input snapshot and freeze its exact digest before calculations; if the snapshot differs, freeze a new protocol before any fit. Do not use local CSVs as empirical input.
- **Timing:** use the same asset’s native stored row order. Forecast origin t is explicitly an assumed after-close origin; `trade_date` is ordering only. No claim about provider completion, source identity, sessions, or historical availability. Horizons count subsequent stored observations, not calendar days.
- **Target:** `RV[t,h] = sum(j=1..h, (log(C[t+j]/C[t+j-1]))^2)`. Cumulative, unannualized squared log-return units. Labels mature only after h later native observations; this protocol does not establish live known-at times.
- **Target protection:** build labels only within a later Phase28 isolated offline run after this draft has been reviewed/frozen. Never inspect future forecast-ledger labels or touch Phase21/24 ledgers. No Phase28 model training or target materialization is authorized by this draft itself.

## Fixed panel and baseline

The panel is exactly four definitions, all from ^GSPC close and available through origin t under the stated exploratory after-close assumption:

1. `squared_return`: `r[t]^2`, where `r[t]=log(C[t]/C[t-1])`.
2. `realized_variance_5`: `mean(r[i]^2, i=t-4..t)`.
3. `realized_variance_20`: `mean(r[i]^2, i=t-19..t)`.
4. `volatility_of_variance_20`: population standard deviation of `r[i]^2`, i=t-19..t.

These are a fixed panel with no feature selection, deletions, interactions, or additions. Preserve the initial 20-row warmup as missing; use common complete feature rows for the candidate and baseline. Do not impute, winsorize, clip inputs, or fit transforms globally. Fold-local standardization is fitted on each training fold only.

- **Candidate:** Ridge regression on `log(max(RV[t,h], 1e-12))`; exponentiate to variance units, then apply the inherited fixed `[1e-12, exp(10)]` forecast bounds. For each horizon independently, select alpha from `{0.1, 1, 10}` by pooling only the matched inner-fold QLIKE rows for that same horizon; choose smaller alpha on exact ties. Never pool QLIKE levels across horizons. No other model family or grid.
- **Baseline:** EWMA(0.94) of `r[t]^2`, initialized by the first finite squared return and updated only through t; h-step variance forecast is `max(h * ewma_t, 1e-12)`. The recurrence is calculated in chronological order, never from later rows.
- **QLIKE:** `L(y,f)=log(max(f,1e-12)) + y/max(f,1e-12)`. Here y is cumulative realized variance and f is positive forecast variance. Do not compare QLIKE across different target/horizon/sample keys.

## Evaluation and decision gates

- Three expanding chronological outer validation folds on the frozen ^GSPC row sequence, using boundaries `b0=floor(.50*N)`, `b1=floor(.67*N)`, `b2=floor(.84*N)`, and `b3=N` over eligible chronological origins. Fold 1 trains on `[0,b0)` and validates `[b0,b1)`; fold 2 trains on `[0,b1)` and validates `[b1,b2)`; fold 3 trains on `[0,b2)` and validates `[b2,b3)`. For each outer training prefix of length M, alpha tuning uses exactly two expanding splits: fit `[0,floor(.60*M))`, validate `[floor(.60*M),floor(.80*M))`; then fit `[0,floor(.80*M))`, validate `[floor(.80*M),M)`. Apply the same horizon-specific label-interval purge to every inner and outer split.
- For each horizon h, purge every training origin whose closed target interval `[t+1,t+h]` intersects a validation target interval. Purge h native rows at a boundary; no extra calendar-day embargo is inferred from date spacing. Keep matched origin/target-end keys between Ridge and EWMA within each h.
- All three horizons are co-primary. Paired delta is Ridge QLIKE minus EWMA QLIKE; positive means Ridge is worse. Within each outer fold, generate 10,000 circular moving-block bootstrap replicates of the paired delta sequence, using fixed seed `2701` and block length `min(n_validation_fold, max(h, ceil(n_validation_fold^(1/3))))`; concatenate sampled blocks until the replicate has the original fold length. Independently resample each fold, then combine fold means weighted by that fold's matched-origin count. For each horizon report the one-sided `98.333333%` bootstrap upper percentile (Bonferroni alpha `0.05/3`), giving a simultaneous familywise 95% upper-bound procedure across the three co-primary horizons.
- **Continuation gate:** all three horizons must have negative pooled paired mean and a Bonferroni one-sided upper bound below zero. Otherwise retain a negative/inconclusive exploratory result and stop this candidate. Do not select a horizon after observing its result. Report fold losses, paired upper bounds, tail concentration, coverage and all failures.
- **Integrity gates:** unique strictly increasing `(symbol, trade_date)` keys; positive finite close; no silent date deletion or calendar gap repair; exact source snapshot and code hashes; candidate/baseline exact-key match; target endpoints verified against row-index formula; all fitted transforms and alpha choices confined to their declared training/inner partitions. Stop before fitting on any violation or if any outer/inner validation block has fewer than 100 common target origins.
- **Scope budget:** one asset × one target family × one fixed panel × one candidate model family × one baseline × three frozen horizons. One protocol execution; no fallback feature search, reruns, alternate cutoffs, or post-result revisions.

## Limits and status

The 2,513-row source has been inspected descriptively in Phases 22/23, so this is not untouched holdout evidence. A success would be development evidence only. Source/provider identity, interval, session calendar, timezone, bar completion, revision history, and availability clocks remain unverified. `prospective_forecast_readiness` remains `BLOCKED_UNVERIFIED_CLOCKS`. XAUUSD historical negative results and XAGUSD quarantine are unchanged. Phase 26 remains `FIX_INGESTION_BUG_PENDING_VERIFICATION`.
