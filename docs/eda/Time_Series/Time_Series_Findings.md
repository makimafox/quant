# Time Series gold time-series findings

**UNVERIFIED provenance | TradingView XAUUSD (OANDA-configured) daily close**

## Scope and mapping

2,581 native bars, source labels 2016-11-02 to 2026-11-02; 2,580 consecutive-observation returns. No join to the wide table. No deletion, imputation or resampling. Data Quality artifacts and protected data/code are unchanged.

User-approved analytical convention: **Derived analytical convention: source label date + 1 calendar day at 17:00 America/New_York; not verified historical close/availability**. Construct the next local calendar date at 17:00 first, then localize to America/New_York and convert to UTC/Bangkok. Never add a fixed 24 hours in UTC to derive the close. Original source labels remain unchanged. Derived close range: 2016-11-03 17:00:00-04:00 to 2026-11-03 17:00:00-05:00.

The Thanksgiving exception (source label 2024-11-28, 18:00 New York) is retained and mapped to the following 17:00 New York by the same convention; label-to-derived-close duration is 23 hours. It is not repaired. Actual holiday early closes and publication availability are not authenticated. Mapping expresses an accepted analytical session convention, not verified source close timestamps.

## Return construction and elapsed time

Simple return = (current close / previous native close) - 1. Log return = ln(current close / previous native close). Absolute price change = current minus previous native close. The initial row has no return (no presample seed is imported). Neither returns nor gaps are split across missing calendar days. The derived table records prior labels, prior closes, label-date gaps, actual UTC elapsed hours between derived closes, and elapsed hours between stored opening labels.

                                      interval_group    n  percent  min_elapsed_hours  max_elapsed_hours  mean_log_return_pct  median_abs_log_return_pct  mean_abs_log_return_pct  std_log_return_pct  rms_log_return_pct  p95_abs_log_return_pct
extended interval with weekend; holiday/unclassified   21 0.813953                 96                 96             0.596766                   0.626585                 0.813762            0.922624              1.0802                 2.31683
                           one-calendar-day interval 2051  79.4961                 24                 24            0.0480102                   0.523772                 0.717592              1.0141             1.01499                  1.9496
                 three-day interval spanning weekend  501  19.4186                 71                 73           -0.0112257                   0.467123                 0.697651             1.01248             1.01153                 2.10424
                   weekday gap; holiday/unclassified    7 0.271318                 48                 48             0.722894                   0.776621                 0.722894            0.434742            0.827391                 1.25844

Elapsed-time group comparisons are descriptive associations. Weekend-spanning periods include closed-market time, not equivalent hours of trading exposure. Weekday/extended gaps are holiday-or-unclassified candidates, not confirmed lost data. DST can produce 23/25-hour one-day intervals or 71/73-hour weekend intervals. Small extended-gap groups and regime composition limit inference. No duration normalization, automatic gap filling or causal holiday claim is made.

**Observed comparison:** one-day intervals (n=2051) have mean absolute log return 0.7176%, versus 0.6977% for weekend-spanning three-day intervals (n=501). Weekend-spanning returns are not larger by this mean-magnitude measure. The 21 four-day and 7 weekday-gap intervals are too sparse and composition-dependent to establish holiday effects. All one-day intervals in this actual sample are 24 hours; DST changes occur in weekend intervals (71/72/73 hours).

## Distribution and rolling behavior

Mean native log return 0.04281%; sample SD 1.01369%; skewness -0.5783; excess kurtosis 6.0328. See return histogram, normal Q-Q and largest-return table. Extreme observations are retained. Normal Q-Q is descriptive, not a formal normality test.

Negative skew and excess kurtosis of approximately 6.03 indicate asymmetric, heavy-tailed sample returns relative to a normal reference. This matters for uncertainty estimates: mean/SD alone underdescribe extreme outcomes. It does not authenticate extreme source prices or establish a fixed population distribution.

Trailing windows contain 20/60/252 **observations**, not calendar days. Full windows are required; no backfill. Both price mean/SD and return mean/SD are saved. Volatility is sample SD (ddof=1), expressed per native observation and not annualized; unequal elapsed times remain explicit.

 window_native_returns    n  minimum_pct  median_pct  maximum_pct  latest_pct maximum_source_label     maximum_derived_close
                    20 2561     0.272478    0.798751      3.60971     1.37979           2026-02-22 2026-02-23 17:00:00-05:00
                    60 2521     0.469345    0.843123      2.55707     1.48268           2026-04-01 2026-04-02 17:00:00-04:00
                   252 2329     0.571835    0.901356      1.81109     1.75359           2026-09-28 2026-09-29 17:00:00-04:00

## Stationarity evidence

ADF null: a unit root under the specified constant/trend. KPSS null: level stationarity (c), or stationarity around a deterministic linear trend (ct). Constants are primary for all three series; linear-trend versions of price/log price are specification sensitivities. ADF selects lag by AIC from the documented maximum; KPSS uses automatic bandwidth. Threshold is 5%; tests are complementary, not proof of invariance or forecastability.

    series test deterministic  statistic     p_value            p_value_relation  selected_lag  effective_n  critical_1pct  critical_5pct  critical_10pct                   decision_5pct
     close  ADF             c  -0.212706     0.93699                 approximate            27         2553       -3.43291       -2.86267        -2.56737    do not reject unit-root null
     close KPSS             c    6.16707        0.01    less than reported bound            30         2581          0.739          0.463           0.347        reject stationarity null
     close  ADF            ct   -1.69676     0.75229                 approximate            27         2553       -3.96232       -3.41221        -3.12806    do not reject unit-root null
     close KPSS            ct    1.37535        0.01    less than reported bound            30         2581          0.216          0.146           0.119        reject stationarity null
 log_price  ADF             c   0.232786    0.974042                 approximate            20         2560       -3.43291       -2.86267        -2.56737    do not reject unit-root null
 log_price KPSS             c    7.13728        0.01    less than reported bound            30         2581          0.739          0.463           0.347        reject stationarity null
 log_price  ADF            ct    -1.5339    0.817245                 approximate            20         2560       -3.96231       -3.41221        -3.12806    do not reject unit-root null
 log_price KPSS            ct    1.18476        0.01    less than reported bound            30         2581          0.216          0.146           0.119        reject stationarity null
log_return  ADF             c   -12.5039 2.76776e-23                 approximate            19         2560       -3.43291       -2.86267        -2.56737           reject unit-root null
log_return KPSS             c   0.189388         0.1 greater than reported bound             3         2580          0.739          0.463           0.347 do not reject stationarity null

Primary price ADF: do not reject unit-root null (p=0.93699). Primary log-return ADF: reject unit-root null (p=2.76776e-23); KPSS: do not reject stationarity null (reported p=0.1; greater than reported bound). Read the log-price and trend sensitivities above before concluding. KPSS boundary p-values are bounds, not exact probabilities. Failure to reject a null does not prove it. Finite-sample results may be affected by changing variance, outliers, deterministic specification and breaks. No target is automatically differenced or finalized.

**Joint reading:** price and log-price ADF do not reject unit roots, while both level- and linear-trend KPSS reject their stationarity nulls. The evidence argues against treating either level series as stationary under these specifications. Log returns reject the ADF unit-root null and do not reject KPSS level stationarity (p > 0.10), supporting mean-stationary analysis rather than proving strict stationarity. Price ADF selects the maximum candidate lag (27), so its lag specification is a limitation, not evidence that all possible lag choices agree. Unadjusted ADF/KPSS p-values are diagnostic specification checks, not a searched collection of predictive signals.

## Serial dependence and conditional variance

ACF/PACF use native observation order through lag 40, not equal elapsed hours. PACF method is Yule–Walker MLE. Nominal pointwise 95% return-panel bands are not multiple-testing- or heteroskedasticity-robust. Independent audit correction: level-panel confidence bands are omitted because stationarity assumptions are unsupported; function-generated limits retained in CSV are not inferential for levels. Levels can show persistence due to nonstationarity; log-return dependence and squared-return dependence have different interpretations. Numeric CSV inputs use round-trip parsing.

Ljung–Box null: all autocorrelations through the stated lag are zero. Tests use raw log returns and squared raw log returns, lags 5/10/20, model_df=0. Holm adjustment covers the six reported Ljung–Box tests. Classical p-values may be affected by heteroskedasticity; rejection is not evidence of tradable mean predictability.

            series  lag  statistic      p_value  p_value_holm_6_tests                      decision_5pct_holm
        log_return    5    5.14276     0.398708              0.398708 do not reject zero-autocorrelation null
        log_return   10    20.9508     0.021439             0.0428779        reject zero-autocorrelation null
        log_return   20    53.5412  6.76356e-05           0.000202907        reject zero-autocorrelation null
squared_log_return    5    578.269 1.00174e-122          4.00696e-122        reject zero-autocorrelation null
squared_log_return   10    742.025 5.93445e-153          2.96723e-152        reject zero-autocorrelation null
squared_log_return   20    881.017 8.59746e-174          5.15847e-173        reject zero-autocorrelation null

**Observed result:** return Ljung–Box rejects at lags 10, 20, but does not reject at lag 5, after the six-test Holm correction. Squared returns reject at all three reported lags. Return autocorrelations are much smaller than squared-return autocorrelations in the coefficient table/plot. Dependence in return magnitude is more pronounced than linear mean dependence; classical tests do not establish profitable predictability.

ARCH-LM null: no ARCH effects through the stated lag. Returns are multiplied by 100 and demeaned using an intercept-only mean; ddof=1 accounts for that estimated mean. No AR or forecasting model is fitted. This is a diagnostic of variance dependence; unmodeled mean dependence or variance shifts can also affect it. Holm adjustment covers three LM p-values; F results are also retained in CSV.

 lag  lm_statistic     p_value  p_value_holm_3_tests  decision_5pct_holm
   5       326.783 1.73886e-68           5.21659e-68 reject no-ARCH null
  10       341.415 2.64023e-67           5.28046e-67 reject no-ARCH null
  20       354.705 4.77495e-63           4.77495e-63 reject no-ARCH null

Squared-return dependence, ARCH-LM and changing rolling volatility should be read together. Where significant, they support conditional heteroskedasticity/volatility clustering rather than constant unconditional behavior. They do not establish a unique volatility model or verify strict stationarity.

**Observed result:** all three ARCH-LM tests reject no-ARCH after Holm adjustment. Together with persistent squared-return ACF and the rolling SD chart, this supports volatility clustering. Twenty-observation volatility ranges from 0.272% to 3.610% per native return; its maximum occurs at derived close 2026-02-23 17:00:00-05:00. Variance stability should not be assumed merely because log-return stationarity diagnostics support analysis of the mean. No formal structural-break date is inferred from a rolling peak.

## Limits and next step

Formal structural-break tests, block-bootstrap intervals and calendar-effect tests were not run. Rolling changes are descriptive, not estimated break dates or seasonal effects. Stationarity tests index native observations and do not make calendar-time intervals regular. No forward target, train/test split, external relationship screen or forecasting model was constructed. Original instrument provenance, quote basis, unit and historical true bar-close availability remain unverified. Review Time Series before Relationships (relationships and forecasting readiness).

## Method references

- ADF: https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.adfuller.html
- KPSS: https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.kpss.html
- Ljung–Box: https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.acorr_ljungbox.html
- ARCH-LM: https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.het_arch.html
