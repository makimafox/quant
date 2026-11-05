# Forecasting handover: TradingView XAUUSD daily close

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
