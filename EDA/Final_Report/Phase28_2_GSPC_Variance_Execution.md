# Phase 28.2 — Frozen-Protocol ^GSPC Variance Execution

**Decision: `BOUNDED_OFFLINE_NEGATIVE_RESULT`**  
**Status:** valid bounded offline comparison; Ridge did not meet the frozen continuation gate. Results are exploratory development-sample evidence only.

## Gates and source

| Gate | State | Evidence |
|---|---|---|
| A — frozen contract | PASS | Phase28.1 independent review; protocol SHA-256 `a6bdecf41d55ce99dbeb06a177936fd8c785b846269469743a8179fc53b447ef`. |
| B — source integrity | PASS | PostgreSQL read-only RR snapshot; exact schema; 2,513 ordered ^GSPC dates, 2016-11-07–2026-11-05; frozen key SHA `db306fe4d60067d9d00f85968c5cdee9c90dbb904728ad79a90159cd5eb43bf1`; independently matched ordered-close SHA `a8a294ea0cccd4942edf79500d23733c0ac144a45e457859df357c1fd8ffc534`. OHLC null, nonfinite, nonpositive, incoherent and invalid-flag counts were all zero. |
| C — causal data and folds | PASS | Four frozen features, target checksums, exact nested and outer fold dates/counts, purges and label-end checks independently reproduced. |
| D — model run | COMPLETE | One run: Ridge candidate and EWMA(0.94) baseline; 63 Ridge fits total. |
| E — score audit | PASS | Independent QLIKE, paired-key, fold/pooled, bootstrap, tail, alpha-choice and checksum audit matched; no differences. |
| F — preservation and verification | PASS | Full repository tests, focused synthetic tests, compile, help and diff checks passed; ledger anchors preserved; bundle manifest verified. |

The read-only source group is labeled `yfinance`, but provider symbol, exchange and interval are `not_supplied`. Those labels do not authenticate the source. PostgreSQL transaction was `REPEATABLE READ, READ ONLY`, snapshot identifier `777:777:` at `2026-11-09 03:37:03.923722+00`; this identifier is transient, not a durable dataset version. Historical PIT, session/calendar, bar completion, provider availability, revision history and independent holdout status remain unverified.

## Frozen data construction

Inputs were exactly `squared_return`, `realized_variance_5`, `realized_variance_20`, and `volatility_of_variance_20`. They use ^GSPC close returns through origin t: `r[t]^2`; means of squared returns over t−4..t and t−19..t; and population standard deviation of squared returns over t−19..t. The assumed origin is after the close; that clock is not authenticated. The first complete row is 2016-12-06 after a 20-native-return warmup. No missing or nonfinite complete rows were dropped.

The target is cumulative unannualized realized variance over the next h native observations, `RV[t,h]=Σ(j=1..h) r[t+j]^2`, for h=1,5,20. Eligible origins were 2,492 / 2,488 / 2,473 for h1 / h5 / h20. The three outer validation fold counts were h1 423/424/399, h5 422/423/399, and h20 420/421/396; matched OOF totals were 1,246 / 1,244 / 1,237. Every split purged exactly h rows, and independent checks found no training/validation target-interval overlap. The first 20 warmup rows and final h unmatured origins per horizon were excluded by the frozen eligibility rule; no other rows were dropped.

Gate C feature-matrix SHA-256: `c212d4a787b1e74d12eb8ed670374662a7a8a19160b0f9366cd4e90187655588`. Target checksums by horizon and all fold/date details are in `reports/figures/2026-11-09_10-36-00_phase28_2_gspc_variance_execution/dataset_fold_audit.json`.

## Model configurations and results

Ridge used alphas `{0.1, 1, 10}`, chosen independently per horizon by pooled inner-fold QLIKE with smaller-alpha exact ties. Standardization was fit within each training partition; no imputation or winsorization was used. Targets were `log(max(RV,1e-12))`; predictions were exponentiated and clipped to `[1e-12, exp(10)]`. EWMA initialized from the first finite squared return, recursively used λ=0.94 through each origin, and forecast `max(h × state, 1e-12)`. All nine outer-fold selections chose alpha 10. Candidate and baseline used identical origin/target keys.

QLIKE was `log(max(f,1e-12)) + y/max(f,1e-12)`; lower is better. The paired difference is Ridge minus EWMA, so positive favors EWMA. Uncertainty uses 10,000 within-fold circular moving-block resamples, seed 2701, fold-specific length `min(n,max(h,ceil(n^(1/3)))`, row-count-weighted pooled means, and a one-sided 98.333333% Bonferroni upper bound across three horizons.

| Horizon | Matched OOF rows | Ridge QLIKE | EWMA QLIKE | Mean paired delta | Adjusted upper bound | Bootstrap blocks (folds 1/2/3) |
|---|---:|---:|---:|---:|---:|---|
| h1 | 1,246 | −3.629790 | −8.221103 | +4.591313 | +5.554092 | 8 / 8 / 8 |
| h5 | 1,244 | −5.985441 | −6.596357 | +0.610916 | +0.856967 | 8 / 8 / 8 |
| h20 | 1,237 | −4.838797 | −5.139718 | +0.300921 | +0.532930 | 20 / 20 / 20 |

All three means and adjusted upper bounds are positive. Ridge fails both parts of the frozen continuation condition at every horizon. The frozen taxonomy therefore classifies this as a bounded negative result, not an inconclusive result or a development improvement.

| Horizon | Fold | Rows | Ridge QLIKE | EWMA QLIKE | Ridge−EWMA | Selected α |
|---|---:|---:|---:|---:|---:|---:|
| h1 | 1 | 423 | +1.336219 | −7.759940 | +9.096159 | 10 |
| h1 | 2 | 424 | −5.941225 | −8.500235 | +2.559011 | 10 |
| h1 | 3 | 399 | −6.438244 | −8.413384 | +1.975139 | 10 |
| h5 | 1 | 422 | −4.536411 | −6.131182 | +1.594771 | 10 |
| h5 | 2 | 423 | −6.841034 | −6.937749 | +0.096715 | 10 |
| h5 | 3 | 399 | −6.610941 | −6.726419 | +0.115478 | 10 |
| h20 | 1 | 420 | −3.831985 | −4.697703 | +0.865717 | 10 |
| h20 | 2 | 421 | −5.548087 | −5.464804 | −0.083283 | 10 |
| h20 | 3 | 396 | −5.152560 | −5.262915 | +0.110355 | 10 |

The prespecified h1 tail diagnostic is descriptive: the largest positive paired loss gap was 225.339364 at origin 2022-11-09; removing it changes mean delta from 4.591313 to 4.414006. The largest row contributes 3.50% and the top five rows 10.35% of total positive gaps. The negative decision is not driven by one dominant h1 row.

## Execution integrity and limits

- The root used one held PostgreSQL RR/RO transaction for source verification and all permitted feature, target, fold and model calculations. Independent reviewers used separate RR/RO transactions and matched the root’s ordered-close digest before verifying Gate B/C; this verifies content equality, not provider identity or PIT.
- No provider fetch, external data, PostgreSQL write, feature search, fallback cutoff, empirical rerun, protected holdout query, forecast commitment, Phase21 maturity, or Phase24 ledger write occurred.
- The controlled `paired_forecasts.csv` contains derived realized-variance targets, forecasts and losses keyed by origin; it contains no OHLC or close prices and is kept in the run bundle, not this report.
- Phase21 SQLite file SHA-256 remains `657f679a5f9380b6643669a954674d9cc6937deb0a1e22585953b124cd509d72`; the file was hash-checked but never opened as a database. Phase24 SQLite ledger remains absent.
- Software checks: four Phase28.2 synthetic tests passed; ten Phase28.1 protocol-contract tests passed; full repository suite **522 passed, 0 failed, 1 skipped (523 total)**; Python compilation, existing project CLI `--help`, and `git diff --check` passed. No Phase28.2 project CLI was added. The frozen empirical run was not repeated because its budget is one run; the independent Gate E audit recomputed metrics from saved paired outputs.
- HEAD remains `9e5454c07abad349c7e9669c8c08474fc9e5a970`. The pre-existing dirty worktree had 435 porcelain entries at Phase28.2 entry; the run bundle is the new run-directory item. No tracked source file was changed by Phase28.2.

Full provenance, code, source/fold checks, reviews, checksums, verification outputs and manifest are in `reports/figures/2026-11-09_10-36-00_phase28_2_gspc_variance_execution/`. This result supports stopping this frozen candidate family. It is not independent validation, verified PIT, a live forecast, or trading evidence.
