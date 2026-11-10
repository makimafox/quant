# Forecasting handover: TradingView XAUUSD daily close

Classroom handout: [XAUUSD Volatility Baselines](../../output/pdf/XAUUSD_Volatility_Baselines_Classroom_Handout.pdf) (nine pages; includes the completed Phase 15.3 fair-cutoff comparison).

## Academic volatility baseline update — 2026-11-07

This section records the latest classroom research run. It supersedes older statements below that no model had yet been fitted; the multi-source descriptive audit that follows is preserved as its own historical handover and uses a different sample window.

### User clarification on empirical versus engineered data

The empirical features X and targets Y are actual observations from the local warehouse. A feature is still real-data-derived when calculated from actual rows, such as lagged returns, OHLC range estimators or rolling realized variance. Synthetic observations or labels do not enter these empirical results; synthetic fixtures are software-only tests. This is a data-provenance statement, not an independent determination of vendor licensing or historical point-in-time availability.

### Completed Phase 15.3 — fair-cutoff comparison

The Phase15.3 experiment is complete and supersedes the earlier proposal later in this handover. It uses the same 2,076 real warehouse rows (2016-11-06 through 2024-11-19; exclusive cutoff 2024-11-20; input SHA-256 `0e3488d253902f3dde22d898d68abdef498277b3f01db46c9785388ee097d350`). Engineered features are transformations of observed OHLC/close rows; no synthetic X or Y enters the empirical scores. The forecast origin assumes the current bar is complete and permits every forecast to use observations through t; targets start at t+1. This is a shared assumed cutoff, not verified historical PIT.

Three expanding folds with h-row label purging scored the same 5,322 origins across seven models (h=1/5/20 counts 1,874/1,802/1,646): training mean, last-daily-variance persistence, rolling-20, fixed EWMA(0.94), Gaussian GARCH(1,1), fixed 12-feature Ridge and daily HAR-style Ridge. The latter is a daily-proxy model, not high-frequency HAR-RV. QLIKE is cumulative-variance-scale and lower is better only within each horizon.

| Forecast | h=1 | h=5 | h=20 |
| --- | ---: | ---: | ---: |
| Training mean variance | -8.375 | -6.780 | -5.321 |
| Last-daily-variance persistence | 2,036.421 | 7,648.166 | 15,264.258 |
| Rolling-20 variance | -8.501 | -6.859 | -5.324 |
| EWMA (0.94) | **-8.554** | **-6.911** | **-5.394** |
| Gaussian GARCH(1,1) | -8.455 | -6.694 | -5.285 |
| Fixed-panel Ridge | 8.918 | -6.467 | -5.052 |
| Daily HAR-style Ridge | 23.721 | -6.107 | -5.127 |

EWMA had the lowest pooled QLIKE at all three horizons. Paired comparisons are candidate-minus-EWMA with 18-comparison Bonferroni familywise intervals; some intervals cross zero, so this is descriptive ranking evidence rather than uniform statistical separation. The h=1 Ridge/HAR result is tail-sensitive: origin 2020-08-10 contributes the largest positive gap, but excluding it leaves positive mean differences of 4.269/10.131. The independent numerical audit reproduced all 30 intervals and verified targets, cutoffs, matched keys and manifest hashes.

Decision: `RESEARCH_NEGATIVE_RESULT`; no evidence here justifies further model evolution. The canonical run and exact artifacts are under `reports/figures/2026-11-07_10-26-13_xauusd_phase15_3_fair_cutoff/`; the artifact-level reproducibility copy has an identical manifest SHA-256. Full paired intervals, tail/floor sensitivity, fold diagnostics, figures and model cards are saved with the run. Status remains `UNVERIFIED_EXPLORATORY_REAL`, `NOT INDEPENDENTLY VALIDATED`, `NOT FOR TRADING`; source feed and historical bar clock are unauthenticated, and the user's academic-use position is not independent source authorization.

### Data and research question

- **Observed data:** 2,076 real daily XAUUSD OHLC observations queried from PostgreSQL `market_prices`, dated 2016-11-06 through 2024-11-19. The run excludes dates on or after 2024-11-20. Source labels are `tradingview` and `OANDA:XAUUSD` (the latter is a provider-symbol label, not independent feed authentication).
- **No synthetic X or Y:** the volatility features and forward realized-variance targets are computed from those actual OHLC/close observations. No simulated rows or targets enter this empirical benchmark. Synthetic fixtures elsewhere in the repository are software tests only.
- **Question:** how do simple statistical volatility forecasts compare with a training-only GARCH(1,1) model for cumulative realized variance at 1, 5, and 20 future observations?
- **Target:** `sum(log(C[t+j] / C[t+j-1])^2, j=1..h)` for h = 1, 5, and 20. It is cumulative and unannualized. The origin assumes the current daily bar is complete; this clock is not authenticated.
- **Validation:** three expanding chronological outer folds with overlapping label intervals purged from training; training-only GARCH distribution selection by BIC. Bootstrap intervals use 1,000 circular moving-block resamples within each fold and are unadjusted descriptive summaries. Inner-fold scaffolds were not used for tuning.

### Baseline comparison

QLIKE is reported below; lower is better within a horizon. Negative values are valid under the score's normalization. The forecasts are baseline-only development evidence, not a selected or independently validated model.

| Forecast | 1 observation | 5 observations | 20 observations |
| --- | ---: | ---: | ---: |
| Training mean variance | -8.375 | -6.780 | -5.321 |
| Training median variance | -6.377 | -6.504 | -5.173 |
| Last-observation persistence | 2,036.421 | 7,648.166 | 15,264.258 |
| Rolling-20 variance | -8.501 | -6.859 | -5.324 |
| Fixed EWMA (lambda = 0.94) | **-8.554** | **-6.911** | **-5.394** |
| GARCH(1,1), training-only BIC choice | -8.463 | -6.697 | -5.291 |

EWMA has the lowest pooled QLIKE at all three horizons in this run. Its unadjusted bootstrap comparison against the training-mean baseline does not separate at 20 observations; the GARCH comparison intervals cross zero at all horizons. Treat the ranking as exploratory, especially because the same development history has informed prior research decisions.

### Matched Ridge model-family comparison

A bounded follow-up compared one fixed Ridge model using the complete 12-feature lagged OHLC panel against the exact same targets, origins, outer folds, and saved forecasts above. Ridge alpha was selected from {0.1, 1, 10} inside each outer training window using two expanding inner folds and QLIKE. Features were median-imputed and standardized within each fold. Ridge was fitted to log variance and exponentiated to keep forecasts positive. No individual features were screened or selected. Exact row matching succeeded for all 5,322 horizon-origin records (zero unmatched rows and zero target-value differences) against the Phase 15.1 baseline predictions.

| Horizon | Ridge QLIKE | EWMA QLIKE | GARCH QLIKE | Training mean QLIKE | Lowest QLIKE |
| --- | ---: | ---: | ---: | ---: | --- |
| 1 | -4.557 | **-8.554** | -8.463 | -8.375 | EWMA |
| 5 | -6.579 | **-6.911** | -6.697 | -6.780 | EWMA |
| 20 | -5.077 | **-5.394** | -5.291 | -5.321 | EWMA |

Ridge did not beat EWMA at any horizon. Paired, unadjusted moving-block intervals for EWMA-minus-Ridge QLIKE advantage were fully below zero at h=1, 5, and 20. These are development-only descriptive intervals, not confirmation tests. The log-variance Ridge formulation and small alpha grid are a bounded classroom comparator; the result does not establish that all feature models fail.

### Independent QLIKE audit — Phase 15.2

The frozen independent audit re-scored the saved forecasts without fitting models. It matched 5,322 origins by `(horizon, fold, origin_date, target_end_date)`: h=1/5/20 counts were 1,874/1,802/1,646, with no duplicate or unmatched keys and no target-value differences. The independent QLIKE calculation matched saved forecast scores within frozen tolerances. Target units are cumulative, unannualized forward squared log returns. Forecasts were positive and finite; there were no zero actual targets or scored floor/ceiling hits. Fold chronology and label purging passed.

Paired differences are `Ridge QLIKE - EWMA QLIKE`; positive values favor EWMA. The intervals below are Bonferroni simultaneous 95% intervals across horizons using the longest prespecified within-fold circular block length (10,000 replicates, seed 15152):

| Horizon | Origins | Mean difference | Median difference | Block | Simultaneous 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,874 | 3.9965 | -0.2018 | 9 | [1.9475, 9.0707] |
| 5 | 1,802 | 0.3312 | 0.0044 | 10 | [0.1048, 0.7070] |
| 20 | 1,646 | 0.3173 | 0.0082 | 40 | [0.0028, 0.9932] |

These describe the same adaptive development history and do not provide independent confirmation. At h=1, the largest paired loss gap is 2,266.97 on 2020-08-17: a matched shock outcome with actual variance 0.001355, Ridge forecast 0.000000595 and EWMA forecast 0.000269. No row mismatch or floor artifact explains it. The h=1 median paired difference is negative, so a few large losses dominate its positive mean.

**Information-set caveat:** Ridge features use observations only through t-1, while EWMA includes the return through t. They are causal under the assumed after-close origin, but the two forecasts do not use the same information cutoff. The audit verifies row alignment and score arithmetic, but the ranking is not a same-information-set comparison. A next experiment must enforce one common completed-observation cutoff for every candidate.

The saved per-fold metrics file contained `training_rows` as a pseudo-forecast key. This bookkeeping artifact did not affect pooled or actual forecast scores. Independent recomputation confirmed all forecast scores; the runner is corrected to validate full keys and targets and exclude bookkeeping fields. The historical run remains preserved and no models were refit. Floor sensitivity retains the result's sign/ranking through the frozen grid, although the h=1 gap narrows at the largest floor (`1e-6`).

Audit artifacts and its deterministic reproduction are under `reports/figures/2026-11-07_09-38-41_xauusd_phase15_2_audit/`. Two runs had identical semantic artifacts and manifest SHA-256 `98e2442075d2703b24bf453c9ca4d2ae33144e9cbe53dc66fb492ff83bc8bd11`; all 19 files verified. Four figures were visually inspected. Focused tests passed 7/7. Full suite: `PYTHONPATH=src ./.venv/bin/python -m unittest discover -s tests -v` -> 331 tests OK, one provider-data integration class skipped because it would process a source snapshot with unresolved source-use basis.

### Historical Phase 15.3 proposal — superseded by completed comparison above

Retain real warehouse X/Y, the same target horizons and chronological folds/purging, and set one shared completed-observation information cutoff for all models. Compare fixed training-mean, rolling-20, EWMA(0.94), train-only GARCH(1,1), and one daily HAR-style Ridge family using lagged daily variance summaries. Fit transforms and tune only alpha `{0.1, 1, 10}` inside chronological training folds; use QLIKE as primary score and the frozen dependence-aware, multiplicity-controlled paired bootstrap. Daily summaries are a HAR-style proxy, not true high-frequency HAR-RV. No feature search, models, or sources are added in this audit. Further modeling remains gated by the existing source-use checkpoint.

### Real-data feature engineering and interpretation

Twelve one-observation-lagged features were calculated from the real OHLC/close series. The matched Ridge model used them together as a single fixed input set; **zero features were scored individually or selected**. The catalog includes close-return magnitude and square, Parkinson/Garman–Klass/Rogers–Satchell range estimators, log range/body/gap, trailing 5/20-observation variance, variance-of-variance, and fixed-decay EWMA variance. The redundancy check found nearly duplicate pairs: absolute versus squared return (Spearman 1.00), Parkinson versus log range (1.00), and Garman–Klass versus Rogers–Satchell (0.9506). The Ridge result provides a multivariate feature-panel comparison, but does not identify which features help or establish feature novelty.

The main teaching point is that persistence, rolling averages, EWMA, GARCH and Ridge encode different assumptions about how volatility changes. EWMA performed best by pooled QLIKE at all three horizons in the matched comparison. The Ridge panel was worse than EWMA and the mean/rolling baselines, with particularly large h=1 error; treat this as a negative finding about this single configuration.

### Earlier Ridge feature experiment — separate target and run

The prior Phase 12 development experiment did compare an interpretable Ridge model with OHLC-derived feature additions for **forward realized volatility** (the square root of cumulative future squared log returns), scored by RMSE. It used three chronological folds and evaluated a one-bar-lagged, trailing-20-observation Parkinson range feature at h=1; the h=5/h=20 Parkinson candidates were pruned for redundancy before fitting. This is a distinct saved experiment with a different source snapshot/protocol from the 2026-11-07 variance-scale baseline above; its RMSE numbers must not be ranked against the QLIKE numbers above.

| Horizon | Candidate Ridge RMSE | Parent Ridge RMSE | Training-mean RMSE | Historical-volatility RMSE | Recorded outcome |
| --- | ---: | ---: | ---: | ---: | --- |
| 1 | 0.006169 | 0.006352 | 0.006110 | 0.008332 | Inconclusive: Parkinson addition beat parent Ridge slightly but not the training mean |
| 5 | Not fitted (redundancy-pruned) | 0.012197 | 0.009243 | 0.010007 | Rejected |
| 20 | Not fitted (redundancy-pruned) | 0.019677 | 0.015003 | 0.015220 | Rejected |

The h=1 Ridge result did not establish incremental predictive value, and the h=5/h=20 rows are baseline diagnostics, not candidate-model results. Together, the earlier Ridge experiment and the later EWMA/GARCH benchmark show the project's model comparison coverage without pretending the runs have identical targets or inputs. Reproduction artifacts for the retained Phase 12 run are in `reports/figures/2026-11-06_20-09-42_xauusd_phase12_exploratory/` (`frozen_protocol.json`, `research_decisions.json`, `model_metrics.json`, and `manifest.json`).

### Figures and reproducibility

![Observed volatility panel](../../reports/figures/2026-11-07_00-33-40_xauusd_phase15_1_daily_volatility/plots/volatility_panel.png)

![Baseline QLIKE comparison](../../reports/figures/2026-11-07_00-33-40_xauusd_phase15_1_daily_volatility/plots/baseline_qlike.png)

![Feature redundancy](../../reports/figures/2026-11-07_00-33-40_xauusd_phase15_1_daily_volatility/plots/feature_redundancy.png)

![Target distributions](../../reports/figures/2026-11-07_00-33-40_xauusd_phase15_1_daily_volatility/plots/target_distributions.png)

Reproduce from the repository root with the PostgreSQL warehouse configured:

```bash
PYTHONPATH=src ./.venv/bin/python src/quant/eda/phase15_1_real_baseline.py --output-root reports/figures
```

The runner prints the new timestamped run directory. Rebuild the PDF from that output and the retained Phase 12 Ridge run with:

```bash
./.venv/bin/python EDA/Final_Report/build_classroom_handout.py \
  --run-dir reports/figures/YYYY-MM-DD_HH-mm-ss_xauusd_phase15_1_daily_volatility \
  --phase12-dir reports/figures/2026-11-06_20-09-42_xauusd_phase12_exploratory
```

The handout builder reads only saved artifacts, verifies run manifests, and writes `output/pdf/XAUUSD_Volatility_Baselines_Classroom_Handout.pdf`. The statistical-baseline run is `reports/figures/2026-11-07_00-33-40_xauusd_phase15_1_daily_volatility/`; the matched Ridge run is `reports/figures/2026-11-07_01-08-42_xauusd_phase15_2_ridge_variance/`. Both retain protocols, row-level predictions, metrics and hashes. These results do not establish source permission, historical information availability, or trading performance.

Reproduce the matched Ridge comparison from the repository root:

```bash
PYTHONPATH=src ./.venv/bin/python src/quant/eda/phase15_2_real_ridge.py \
  --baseline-run reports/figures/2026-11-07_00-33-40_xauusd_phase15_1_daily_volatility \
  --output-root reports/figures
```

### Current interpretation — Phase 16 synthesis complete

Phase 15.3 is the latest saved empirical comparison and Phase 16 has synthesized its findings with the earlier EDA/model work. See [Phase 16 research synthesis](Phase16_Research_Synthesis.md), the editable [classroom deck](../../output/presentations/Phase16_Quant_Research_Synthesis.pptx), and [PDF handout](../../output/pdf/Phase16_Quant_Research_Synthesis.pdf). No new warehouse query, feature score, model fit, or holdout result was produced during Phase 16.

Classification remains `UNVERIFIED_EXPLORATORY_REAL`; point-in-time availability, independent validation and trading readiness remain unverified/not established. Phase 15.3 found EWMA(0.94) had the lowest pooled QLIKE among the seven tested configurations at h=1/5/20; some adjusted paired intervals cross zero. Treat this as a negative result for these configurations and development sample, not as a deployable forecast or universal model ranking. The source-use basis is the user's stated academic research position, not an independent vendor authorization determination. Continue to preserve the stop on candidate search unless genuinely new evidence motivates a pre-specified hypothesis.

**UNVERIFIED provenance | TradingView XAUUSD (OANDA-configured) daily close**

**MANDATORY GATE: NOT CLEARED FOR FORECASTING.** Historical availability is NOT TESTABLE, one critical issue remains unresolved, and CPI/COT same-reference-period predictive use is FAIL. The final academic report does not certify leakage-free or forecasting-ready data. Labels below distinguish confirmed measurements, accepted conventions, unknowns and suggestions. No forecasting model is trained.

## 1. Target table and price field - confirmed project mapping

Use the native PostgreSQL `market_prices` table, filtered by `symbol = 'XAUUSD'`, with `close` and `trade_date`. Key: `(symbol, trade_date)`. The matching local file is `src/quant/data/cleaned/cleaned_market_prices.csv`. The `quant_daily_features.gold_close` alias is verified, but the wide table is an exploratory comparator rather than the recommended forecasting base. SQL/Python/CSV access is available; credentials remain in local configuration, never in this handover.

```sql
SELECT trade_date, symbol, close, source, source_timestamp_th, ingested_at
FROM market_prices
WHERE symbol = 'XAUUSD'
ORDER BY trade_date;
```

## 2. Actual instrument definition - intended request confirmed; provenance unknown

The code requests TradingView XAUUSD daily bars with OANDA as its default feed. Raw metadata retain `XAUUSD` and `tradingview`, but not the historical qualified feed identity, quote basis or actual finalization time. Do not rename this as an authenticated OANDA spot benchmark, LBMA fixing, COMEX settlement, Thai domestic gold or an ETF. Archived `GC=F` futures are separate and outside this target. COT is positioning, not a price target.

## 3. Currency and unit - expected, not authenticated

USD per troy ounce is the expected convention. Source snapshots do not store a verified currency/unit/quote-basis contract. Do not convert to THB, baht-weight or physical purity without obtaining the missing specification. No conversion or futures roll is applied to the active gold target by this EDA.

## 4. Frequency, coverage and session mapping

Confirmed native sample: 2,581 daily-session gold bars with unchanged labels 2016-11-02 through 2026-11-02; 2,580 returns. Accepted analytical mapping: **label calendar date + following 17:00 America/New_York**. Derived gold closes run 2016-11-03 through 2026-11-03. This is a separate column, not a source-date rewrite or an authenticated historical early-close schedule.

```python
labels = pd.to_datetime(df['trade_date'])
df['derived_session_close_new_york'] = (
    labels + pd.Timedelta(days=1, hours=17)
).dt.tz_localize('America/New_York')
df['derived_session_close_utc'] = df[
    'derived_session_close_new_york'
].dt.tz_convert('UTC')
```

Do not add a fixed 24 UTC hours. Use native consecutive observations for returns and retain elapsed UTC hours. Weekend/holiday gaps are not synthetic daily rows. The 23:00 UTC label on 2024-11-28 is kept; it corresponds to 18:00 New York and its exact cause is unverified.

## 5. Available explanatory variables - existing datasets only

- Native market table: XAGUSD silver, ^GSPC S&P 500, ^VIX, DX-Y.NYB dollar index; OHLCV and quality/provenance fields.
- Native macro table: DFII10 real ten-year yield, DFF effective federal funds rate, CPIAUCSL monthly CPI.
- Native weekly COT table: gold open interest and positioning quantities, including net speculative position.

There is no active oil, THB exchange-rate, nominal Treasury-yield or gold-ETF dataset in the audited scope. A connector example is not an existing dataset. Candidate does not mean approved or historically available predictor.

## 6. Quality issues - confirmed counts and qualified classifications

The macro table preserves 111 null values: 110/2,609 DFII10 observations (4.216%) and 1/118 CPI observations (0.847%). DFF has no value nulls in 3,653 observations. Four native/derived cleaned-table keys are unique and market OHLC consistency checks pass; provider authenticity remains separate.

The existing wide table removes **514 Sunday labels, 19.915% of 2,581 native gold bars**, because no same-label DFII10 source row is eligible. Those labels conventionally close Monday. Prefer native-grain tables; five wide rows are not necessarily five native gold sessions. The wide table's zero-null status does not certify complete data.

Twenty-eight nominal gold-grid gaps remain holiday/unclassified. Level-IQR flags (284 gold rows) are not automatic errors. VIX and DXY volume are constant zero with source-specific semantics; skewness/kurtosis are undefined there. The final raw gold and silver label 2026-11-03 is conditionally unfinished at fetch under the accepted mapping, but it is outside the primary native sample. Verify completed bars if extended raw history is later used.

## 7. Cleaning/preprocessing - suggestions, not executed model preparation

Preserve source data and keep a separate modeling artifact. Authenticate calendars, units and actual bar/release availability first. Retain source-null versus absent-row mechanisms, source dates, age and carry flags. Avoid blanket forward filling, mean imputation, invented zero volumes/positions or automatic outlier removal. Any later imputation/scaling policy must be justified and fitted inside training folds. Use round-trip CSV numeric parsing to preserve ties; distinguish percentages from percentage-point changes. Do not import an initial return from outside a declared window without documenting its seed.

## 8. Feature engineering - proposals requiring approval

Possible candidates include lagged native gold returns/changes, trailing 20/60/252-observation summaries, source-native silver/index returns, VIX point changes and rate percentage-point changes. These are not selected predictive features. Any added CPI inflation transform, COT normalization or interaction is a new proposal, not an already verified forecasting variable. CPI/COT must retain native frequency and actual effective releases/vintages before use at daily origins. Do not count repeated monthly/weekly values as independent daily observations.

See the [Quant Feature Research Catalog](Quant_Feature_Research_Catalog.md) for definitions, sources/grains, EDA motivation, eligibility gates, and a pre-model analyst workflow. It records hypotheses only; all prediction use remains blocked.

## 9. Stationarity and volatility - audited findings

Price/log-price ADF do not reject unit roots; KPSS rejects level/linear-trend stationarity. Log-return ADF statistic is -12.5039 (p approximately 2.77e-23), while KPSS statistic is 0.1894 with p>0.10. These support mean-stationary analysis, not strict-stationarity proof or automatic target differencing. Price ADF reaches its candidate lag cap. Log-return SD is 1.0137% per native observation; excess kurtosis is 6.0328. Squared-return Ljung-Box and ARCH-LM reject at 5/10/20 lags. Volatility varies, and no volatility model or formal structural-break/calendar-effect test is fitted.

## 10. Correlations and prespecified lags - descriptive only

Silver Pearson is 0.7831 contemporaneously (n=2,580), but 0.0153 at one gold-session lag. Real-yield-change Pearson is -0.3554 (n=2,384) under the scheduled-release proxy, falling to -0.0363 at lag one. COT net-position-change Pearson is 0.5159 over 520 same-reference-week pairs, versus -0.0128 at one report lag. CPI monthly change Pearson is -0.1059 over 115 pairs. Causality and predictive skill are not established.

**DXY key finding:** reference-date 23:59 New York gives Pearson +0.0312425 (n=2,513), whereas reference-date 17:00 gives -0.4408829 (n=2,512). On 2,445 shared valid rows the values remain +0.0349705 and -0.4430478. The later proxy enters the next eligible gold cutoff; 17:00 can enter the same cutoff. Neither clock is verified, and futures settlement is not substituted for the Yahoo index close. Do not choose a clock by the desired correlation sign.

All lag diagnostics use the prespecified 0-5 set, shifting on the uncompressed gold/month/report grid before deleting missing pairs. Lag 0 is contemporaneous/reference-period descriptive. Positive lags do not prove historical availability. No lag or feature is selected by this report.

## 11. Leakage and availability - unresolved critical gate

No historical actual-availability timestamp is authenticated for the complete external feature set. Silver uses the accepted gold-like session convention; equality at cutoff is not availability before cutoff. S&P normal 16:00 and VIX 16:15 clocks do not establish historical Yahoo finalization. DXY close is unknown. DFII10 H.15 16:15 and DFF next-weekday 09:00 are schedule proxies; FRED vintages, historical delays and holiday semantics are absent.

CPI reference months publish later; Tuesday COT positions generally publish Friday. Historical exact release dates are unavailable. **Their same-reference-endpoint predictive use is FAIL**, although retrospective EDA is retained as timing-unverified. All feature types are marked prediction-use BLOCKED in Leakage_Eligibility.csv pending historical availability evidence. Neither a one-row shift nor a small p-value repairs a future revision or release-time problem.

## 12. Chronological validation - required future design

Use chronological expanding/rolling walk-forward validation, not random splitting. Apply actual availability <= each origin and use the vintage then available. Fit transforms, imputation, scaling and feature/lag selection only on training data. Purge training outcome windows crossing validation boundaries according to the chosen horizon; address overlapping test outcomes with dependence-aware uncertainty. A documented validation design is not executed performance evidence. The historical EDA sample has already been inspected; reserve a genuinely unseen period for confirmatory claims. No train/test split or model was executed here.

## 13. Horizon alternatives - decision remains open

1 native session allows at most 2,580 origins before filtering and requires precise intraday availability. 5 native sessions allow at most 2,576 origins and create overlapping outcomes with weekly-release relevance. 20 native sessions allow at most 2,561 origins, more overlap and fewer independent cases; monthly scale does not make CPI available in its reference month. These are upper bounds, not constructed targets or independent counts. No horizon or target form is finalized.

## 14. Decisions requiring team approval

1. Authenticate historical instrument/feed, currency/unit, quote basis and actual close/finalization definitions.
2. Approve the forecast objective and target form (future close, change, return or direction), the forecast-origin clock and the 1/5/20-session horizon.
3. Obtain actual release/vintage data and historical calendars; approve a per-feature availability and completed-bar policy.
4. Approve candidate features, missingness/carry rules, transformations and any additional source acquisition; do not assume unlisted data already exist.
5. Approve chronological fold dates, overlap purging, an untouched/prospective evaluation period, baselines and evaluation losses.

Required handover files: report HTML/PDF, final notebook, Figure_Manifest.csv, Data_Dictionary.csv, Data_Quality_Report.csv, Audit_Checks.csv, Leakage_Eligibility.csv and Independent_EDA_Audit_Report.md. Final_Verification.json records final package execution and preservation checks. **No forecasting start is authorized by an unqualified readiness claim in this package.**
