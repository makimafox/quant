# Relationships executive summary

**UNVERIFIED provenance | TradingView XAUUSD (OANDA-configured) daily close**

Relationships uses the accepted Time Series derived gold close and retains all 2581 native bars. Relationships are descriptive and timing-unverified. Historical availability is not authenticated for any complete pair; assumed event clocks are explicitly documented, not presented as actual release timestamps. **Independent audit: the critical availability gate remains NOT TESTABLE. No leakage-free forecasting clearance or unqualified EDA completion is claimed.** See Leakage_Eligibility.csv and ../Audit/Independent_EDA_Audit_Report.md.

## Main measured associations

       feature             frequency    n   pearson  spearman  carried_pair_count
        silver native gold intervals 2580   0.78308   0.77293                   0
         sp500 native gold intervals 2511   0.10039  0.067165                   0
           vix native gold intervals 2513 -0.062942 -0.046715                   0
           dxy native gold intervals 2513  0.031243  0.056588                   0
    real_yield native gold intervals 2384  -0.35537  -0.38332                   0
     fed_funds native gold intervals 2580 -0.018959 -0.024254                   0
       cpi_mom               monthly  115  -0.10587  -0.10537                   0
cot_net_change                weekly  520    0.5159    0.6205                   0
 cot_oi_change                weekly  520   0.32837   0.37604                   0

These are returns/changes correlations. Daily native samples sum only fresh native changes inside declared gold cutoff intervals. CPI stays monthly and COT stays weekly. All native correlations exclude carried-forward values. The existing wide sensitivity deliberately includes its carried source selections where present; counts and shared-row results are separate.

Silver has a substantial contemporaneous association (Pearson 0.783, Spearman 0.773, n=2580) under the shared session convention. This is co-movement at the same cutoff, not advance knowledge. Real-yield changes have a negative association under the scheduled-release proxy (Pearson -0.355, n=2384), but clock sensitivity limits a predictive interpretation. S&P, VIX, DFF and baseline-proxy DXY coefficients are smaller in magnitude in this sample; no hypothesis test establishes their predictive value.

COT net-position changes are positively associated with same-reference-week gold returns (Pearson 0.516, Spearman 0.621, n=520). Positions may respond to prices, prices may respond to flows, or both may share other drivers; the analysis does not identify causality. Later publication means this contemporaneous association is not an available Tuesday predictor. CPI's monthly coefficient (Pearson -0.106, n=115) is a reference-period retrospective result, not a release-day surprise relationship.

## Alignment sensitivity

   feature                                                          alignment    n    pearson  spearman  carried_pair_count
    silver                    clock-proxy native; fresh additive changes only 2580    0.78308   0.77293                   0
    silver existing wide source-date selection; carried native changes reused 2066    0.79333   0.77842                   0
    silver                                        native on shared valid rows 2066    0.79333   0.77842                   0
    silver                                          wide on shared valid rows 2066    0.79333   0.77842                   0
     sp500                    clock-proxy native; fresh additive changes only 2511    0.10039  0.067165                   0
     sp500 existing wide source-date selection; carried native changes reused 2066   0.027556   0.01242                  79
     sp500                                        native on shared valid rows 2041    0.12739  0.096112                   0
     sp500                                          wide on shared valid rows 2041   0.027932   0.01271                  79
       vix                    clock-proxy native; fresh additive changes only 2513  -0.062942 -0.046715                   0
       vix existing wide source-date selection; carried native changes reused 2066  -0.051282 0.0020509                  77
       vix                                        native on shared valid rows 2041   -0.08251 -0.068094                   0
       vix                                          wide on shared valid rows 2041  -0.051701 0.0020516                  77
       dxy                    clock-proxy native; fresh additive changes only 2513   0.031243  0.056588                   0
       dxy existing wide source-date selection; carried native changes reused 2066   0.051328  0.071456                  77
       dxy                                        native on shared valid rows 2004   0.057024  0.079315                   0
       dxy                                          wide on shared valid rows 2004   0.057024  0.079315                  15
real_yield                    clock-proxy native; fresh additive changes only 2384   -0.35537  -0.38332                   0
real_yield existing wide source-date selection; carried native changes reused 1972 -0.0088707  0.034407                  94
real_yield                                        native on shared valid rows 1849   -0.35388  -0.39114                   0
real_yield                                          wide on shared valid rows 1849 -0.0092158  0.037375                   0
 fed_funds                    clock-proxy native; fresh additive changes only 2580  -0.018959 -0.024254                   0
 fed_funds existing wide source-date selection; carried native changes reused 2066  -0.028157 -0.044411                   0
 fed_funds                                        native on shared valid rows 2066  -0.029551  -0.04784                   0
 fed_funds                                          wide on shared valid rows 2066  -0.028157 -0.044411                   0

Shared-row comparisons control sample membership but do not remove different endpoint windows or fresh-event aggregation. A material coefficient difference is evidence of sensitivity to preparation, not proof that one unknown historical clock is correct. Silver is a useful alignment control because it shares gold's accepted session convention; other instruments can be affected by one-day label-versus-close differences.

Monthly CPI comparison (not a daily expansion):

                                                alignment   n   pearson  spearman  carried_pair_count
                                  native reference months 115  -0.10587  -0.10537                   0
wide monthly endpoints; carried CPI references may repeat 119 -0.090409 -0.092647                   2

The wide monthly CPI series repeats its selected reference month 2 times. The source-null month and delayed or skipped observations require release metadata; a zero change in repeated monthly wide values is not a new observed CPI release. COT is absent from the wide table, so there is no legitimate wide COT comparison.

## Timing-clock sensitivity

   feature           clock_scenario    n   pearson   spearman
       dxy  declared baseline proxy 2513  0.031243   0.056588
       dxy 17:00 same-reference-day 2512  -0.44088   -0.46798
real_yield  declared baseline proxy 2384  -0.35537   -0.38332
real_yield  next-calendar-day 23:59 1862 -0.028904  -0.010183
 fed_funds  declared baseline proxy 2580 -0.018959  -0.024254
 fed_funds  next-calendar-day 23:59 2579 0.0002967 -0.0086215

These are alternative assumptions, not verified availability bounds. In particular, the exact historical Yahoo DXY close is unknown. The data cannot resolve before/after gold close solely from its midnight timestamp. Rate release schedules do not supply historical FRED vintages.

## Combined A/B/C findings

- A: target remains TradingView XAUUSD (OANDA-configured), with historical provenance, unit and quote basis unverified. 99.98% of raw labels support 17:00 New York opening labels; the Thanksgiving exception is retained.
- A: 514 Sunday-labeled bars (19.91%) are excluded by the wide table's real-yield rule. Native alignment retains the conventionally Monday-closing bars.
- B: price/log-price evidence argues against level/trend stationarity under tested specifications; log returns reject an ADF unit root and do not reject KPSS level stationarity. This is not strict-stationarity proof.
- B: heavy-tailed returns and variance clustering matter for inference and evaluation. Rolling-volatility peaks are not formal break-date estimates.
- C: effect sizes, rank agreement, rolling correlation and lag panels describe conditional associations. No claim of significance, causation, alpha or successful prediction is made.
- C: prespecified positive-lag results do not reproduce the strongest same-period associations. Silver Pearson falls from 0.783 at lag 0 to 0.015 at lag 1; real-yield change goes from about -0.355 to -0.036 under the baseline clock; COT net change goes from 0.516 to -0.013 at one report lag. These measured contrasts do not establish absence of nonlinear predictability or validate release timing. The complete 0–5 Pearson/Spearman table includes sample counts; no lag was selected as a forecasting feature.
- C: CPI reference-month and COT report-week values were not generally available at their reference endpoints. These coefficients cannot be used as leakage-safe predictive evidence.

## What remains unresolved

Historical qualified feed and quote basis; vendor completed-bar timing; exact DXY index close; actual FRED releases/vintages; CPI/COT release dates; historical holiday/early-close calendars; forecast origin, target definition and horizon. Forecasting is not point-in-time ready. See Forecasting_Readiness_Report.md for 1/5/20-session implications and chronological evaluation requirements. No horizon was chosen and no forecasting model was trained.

## Verification and next review

Native, monthly and weekly pair files retain alignment metadata and missing values. Per-pair n and carry status, rolling counts, lag sample counts and clock sensitivities are exported. Relationships notebook/report outputs are checked together, and earlier-stage/source hashes are preserved. Relationships descriptive computations have executed; critical leakage clearance remains unresolved. Optional block-bootstrap, structural-break and calendar-effect tests were not run. Independent audit corrections: numeric CSV inputs use round-trip precision; a per-feature leakage gate explicitly blocks predictive reuse of timing-unverified pairs. Contemporaneous CPI/COT cannot satisfy the same-reference-endpoint predictive availability requirement.

## Evidence sources for normal timing conventions

- NYSE normal cash session: https://www.nyse.com/trade/trading-information
- Cboe VIX calculation context: https://www.cboe.com/insights/posts/what-the-vix-and-vix-1-d-indices-attempt-to-measure-and-how-they-differ/
- ICE dollar-index identity (not Yahoo close certification): https://www.ice.com/fixed-income-data-services/index-solutions/currency-indices
- H.15 scheduled publication: https://www.federalreserve.gov/releases/h15/
- NY Fed EFFR publication convention: https://www.newyorkfed.org/markets/reference-rates/effr
- BLS reference-month/release distinction: https://www.bls.gov/news.release/cpi.htm
- CFTC usual Tuesday-reference/Friday-release schedule: https://www.cftc.gov/MarketReports/CommitmentsofTraders/ReleaseSchedule/index.htm

These current general sources do not supply per-record historical availability, vendor delays, holiday exceptions or vintages in this repository.
