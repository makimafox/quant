# Forecasting readiness — Relationships

**UNVERIFIED provenance | TradingView XAUUSD (OANDA-configured) daily close**

## Assessment

| Area | Evidence | Status / required action |
|---|---|---|
| Working instrument | TradingView XAUUSD daily close, OANDA-configured; source unit expected USD/troy oz | Full historical feed, unit and quote basis remain UNVERIFIED |
| Price/return access | 2,581 native bars and 2,580 consecutive gold returns; CSV/SQL reconciled in A | Adequate for descriptive daily research |
| Session mapping | Label date +1 calendar day at 17:00 New York; derived UTC and Bangkok columns | Accepted analytical convention; actual holiday closes and historical dissemination unverified |
| Missing observations | 28 nominal gold-label grid gaps; 111 preserved macro nulls; wide excludes 514 Sunday labels | Verify calendars; preserve missingness, no blanket filling |
| External timings | Timing ledger distinguishes normal scheduled clocks from unknown vendor/release times | None of this snapshot is certified PIT; current schedule is not historical release evidence |
| Frequency mismatch | CPI stays monthly, COT stays weekly; daily changes aggregated only within declared clock windows | Do not count repeated monthly/weekly values as daily independent data |
| Correlations | Returns/changes only, n/carry metadata, native versus wide/shared-row sensitivity, lags 0–5 | Exploratory association; no causal or predictive validation |
| Macro/COT vintages | Per-record releases and revisions missing | Acquire historical vintages and releases before using predictors in a backtest |
| Variance/dependence | B: variance clustering and fat tails; C rolling relationships | Use dependence-aware uncertainty and multiple regimes |
| Clean evaluation | Full historical sample has already been inspected during EDA | Do not describe this whole history as an untouched blind test; reserve a genuinely unseen future sample if needed |

## Horizon discussion — no target selected

| Horizon | Maximum possible origins from 2,581 bars, before lookbacks/timing filters | Implications |
|---|---:|---|
| 1 native trading session | 2,580 | Sensitive to intraday closing differences, spread and exact forecast cutoff; only features released before origin qualify |
| 5 native sessions | 2,576 | Adjacent outcomes overlap; weekly COT timing matters; outcomes crossing validation boundaries must be purged |
| 20 native sessions | 2,561 | Strong overlap, fewer independent outcomes; approximately monthly scale does not make reference-month CPI contemporaneously available |

These counts are upper bounds, not independent sample sizes. A non-overlapping schedule would yield far fewer origins (roughly the usable history divided by the horizon). Do not finalize close, return, direction, loss function or horizon from the largest in-sample correlation. Agree the research objective and forecast-origin clock first. Native gold session count defines a horizon; five retained wide rows are not five native sessions.

## Required evaluation design

1. Use chronological expanding/rolling walk-forward training and validation, followed by a locked evaluation period. Never randomly split time-series rows.
2. At each origin require **actual historical availability timestamp <= origin cutoff**, including vendor delays and vintage status. The Relationships clock proxies are not substitutes for this gate.
3. Refit imputation/scaling, transformation selection, feature selection, lag selection and any tuning within training folds only. Fit no preprocessing on the full sample for evaluation.
4. Purge training outcomes whose measurement windows cross into validation. Set separation from label-window overlap, not an arbitrary fixed wide-row count. State the treatment of overlapping test outcomes and use dependence-aware error intervals.
5. Compare a prespecified simple baseline in future modeling; report results by regime and horizon, including forecast error magnitude and uncertainty. No such model or forward target was built here.
6. Treat choosing features after viewing all EDA charts as exploratory. The inspected sample cannot simultaneously serve as a pristine confirmatory test.

## Decision

Descriptive computations across A/B/C have been executed. **Independent audit clearance is qualified: the critical historical-availability check is NOT TESTABLE and forecasting use is BLOCKED. The EDA is not certified fully complete or leakage-free.** Required missing evidence: qualified historical feed/price specification; true close and dissemination times; DXY vendor close convention; historical rate releases/vintages; CPI and COT release dates; holiday/early-close calendars; agreed forecast origin, horizon and objective. No target or horizon is finalized and no forecasting model is trained.
