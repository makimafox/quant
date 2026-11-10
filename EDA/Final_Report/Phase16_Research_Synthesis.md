# Phase 16 — Research Synthesis & Explainable Quant Analysis

**Classroom synthesis | 7 November 2026**  
**Evidence status:** `UNVERIFIED_EXPLORATORY_REAL` | `NOT INDEPENDENTLY VALIDATED` | `NOT FOR TRADING`

## Purpose and conclusion

This report brings together the saved EDA and model-evaluation work from Phases 9–15.3. It explains how the questions and targets changed, why the resulting scores cannot all be ranked together, and what the latest matched volatility benchmark does and does not show. It uses saved artifacts only. It contains no new data query, feature score, model fit, or holdout result.

The latest fair-cutoff comparison found that fixed EWMA(0.94) had the lowest pooled QLIKE at h=1, 5, and 20. Some paired familywise intervals cross zero. The evidence supports a negative result for the tested model configurations and development sample. It does not establish that EWMA is generally superior or that any forecast is useful for trading.

## Research path by phase

| Phase | Question and target | Method and score | Saved finding | Boundary |
| --- | --- | --- | --- | --- |
| 9 | Can close-derived features improve the next-observation XAUUSD log return? | Fixed Ridge versus zero return; h=1 RMSE on an internal diagnostic segment. | Ridge RMSE 0.0150777, slightly worse than zero return 0.0150679. | The 504-row segment is not a holdout. |
| 10 | Do 14 close-derived features improve forward log-return prediction at h=1/5/20? | Expanding chronological folds with purging; RMSE primary, MAE and directional accuracy secondary; Holm and block-bootstrap controls. | No selected feature; no candidate beat the training-fold mean at every horizon. | Overlapping labels and adaptive history limit independence. |
| 11, feature G1 | Do bounded additions improve parent Ridge on forward returns at h=1/5/20? | Feature additions, redundancy checks, fold-wise RMSE and multiplicity control. | Fifteen of 18 trials were rejected by a predeclared redundancy rule. The only scored feature was inconclusive at every horizon. | The high-volatility refits were underpowered in the first fold. |
| 11, conditional refits | Does a high-volatility regime need a separate Ridge model? | Regime-specific return refits and fold-size gates. | High-volatility tests could not meet the frozen minimum in every fold. The h=5 “other” state Ridge was worse than the shared Ridge. | Exploratory adverse result; no regime model selected. |
| 12 | Do prior-bar OHLC body/range features improve returns or forward realized volatility? | Separate return and realized-volatility targets; RMSE and matched baselines. | Body tests remained inconclusive. Range h=1 remained inconclusive; h=5/20 were rejected for redundancy. `STOP_NO_EVIDENCE`. | Forward realized volatility is the square root of cumulative squared log returns, not variance. |
| 13 | Are local source pairs, clocks and records ready for verified point-in-time work? | Source, alignment, provenance and PIT audit. No predictive target or score. | Ten candidate source pairs, zero eligible comparisons; external evidence remained necessary. | Readiness evidence does not measure forecast skill. |
| 14.1 | Do VIX interactions add value for XAUUSD forward returns or realized volatility under an assumed alignment? | Multi-source exploratory grid; RMSE, paired comparisons and controls. | Zero of 54 development gates passed; zero features selected. | Session alignment and availability were assumptions; this was not confirmation. |
| 15 risk-state cycle | Does downside share improve probability forecasts of elevated next-five-observation risk? | Future risk-state classification; Brier primary, log loss secondary; nested chronological validation. | Downside feature Brier gain over the base model was 0.000616, with interval crossing zero and Holm p=1.0. No feature selected. | The risk label and threshold are distinct from continuous volatility targets. |
| 15.1 | How do statistical volatility baselines forecast cumulative realized variance? | h=1/5/20 QLIKE; mean, median, persistence, rolling, EWMA and GARCH. | EWMA had the lowest pooled QLIKE at all three horizons. | This baseline run preceded the common-cutoff Ridge comparison. |
| 15.2 | Does a fixed 12-feature Ridge panel improve the same variance target? | Ridge versus EWMA/GARCH; QLIKE and paired uncertainty. | Ridge scored worse than EWMA in the saved run. The audit found Ridge features ended at t−1 while EWMA used returns through t. | Unequal information cutoffs mean the ranking does not isolate model quality. |
| 15.3 | How do seven volatility forecasts compare when all share the same assumed cutoff? | Three expanding folds, h-row purge, matched origins, QLIKE and 18 multiplicity-controlled paired comparisons. | EWMA had the lowest pooled QLIKE for h=1/5/20. Some adjusted paired intervals cross zero. Final decision: `RESEARCH_NEGATIVE_RESULT`. | Adaptive development data; source clock and historical bar availability remain unauthenticated. |

The source ledger and run identifiers are preserved in [EDA_MISSION.md](../../EDA_MISSION.md). Phase-specific protocols and metrics remain in the run directories referenced below.

## Targets and metrics answer different questions

The project did not use one fixed prediction problem throughout. For a close series C, log return is `r[t] = log(C[t]/C[t−1])`.

- Forward return asks about the signed price change. RMSE measures squared prediction error in return units.
- Forward realized volatility uses `sqrt(sum(r[t+j]^2, j=1..h))`. Its RMSE is on the square-root variance scale.
- Forward cumulative realized variance uses `sum(r[t+j]^2, j=1..h)`. Phase 15 QLIKE scores forecasts on the variance scale.
- The Phase 15 risk-state question predicts a binary event. Brier score measures squared probability error.

These scores cannot be placed in one ranking. Different units, targets, horizons, evaluation rows and protocols change what the numbers mean. Even raw QLIKE values should only be compared within the same horizon and matched evaluation sample.

## Stylized facts: heavy tails and volatility clustering

Heavy tails mean that extreme returns appear more often than a normal reference would suggest. In the earlier audited EDA sample, the return distribution had negative skew and excess kurtosis near 6; its Q–Q plot showed tail departures from the normal line. The figure and statistics describe that earlier sample, which extends beyond the Phase 15.3 window. They are not Phase 15.3 sample statistics. See the [compendium, p. 13](../../output/pdf/Complete_EDA_Compendium.pdf) and the saved [return distribution figure](../Time_Series/figures/03_return_distribution.png).

Volatility clustering means that large absolute returns tend to occur near other large absolute returns, and quiet periods near quiet periods. It does not mean return direction is predictable. In the earlier EDA, squared-return autocorrelation and ARCH-LM diagnostics supported conditional variance dependence. The report cautions that changing variance, outliers and omitted mean dynamics can affect classical tests. These diagnostics do not establish a profitable forecast or select EWMA, GARCH, or any other model. See the [compendium, pp. 17–18](../../output/pdf/Complete_EDA_Compendium.pdf) and [rolling volatility figure](../Time_Series/figures/05_rolling_return_volatility.png).

## What the volatility models encode

- **Persistence** carries the latest daily variance observation forward. In Phase 15.3 it performed very poorly under QLIKE.
- **Rolling-20 variance** averages recent squared returns over a fixed window.
- **EWMA(0.94)** updates variance recursively, giving recent squared returns more weight than older ones.
- **GARCH(1,1)** models variance using a baseline level, a recent squared shock and prior conditional variance.
- **Fixed-panel Ridge** predicts log variance from a fixed 12-feature panel engineered from real OHLC/close observations.
- **Daily HAR-style Ridge** uses daily trailing variance proxies at multiple windows. It is not high-frequency HAR-RV.

These are different assumptions about how risk evolves. A score compares the saved implementations under a specific protocol; it does not prove a model is the true data-generating process.

## Phase 15.3 fair-cutoff result

The study used 2,076 real warehouse XAUUSD OHLC observations dated 2016-11-06 through 2024-11-19 and excluded dates on or after 2024-11-20. Each forecast at origin t used observations through t under an assumed after-close clock; its target started at t+1. The forecast clock is not historically authenticated. Three expanding chronological folds purged h overlapping label rows. All seven models scored the same 5,322 matched origins: h=1, 1,874; h=5, 1,802; h=20, 1,646.

| Forecast | h = 1 QLIKE | h = 5 QLIKE | h = 20 QLIKE |
| --- | ---: | ---: | ---: |
| Training mean variance | -8.375 | -6.780 | -5.321 |
| Last-daily-variance persistence | 2,036.421 | 7,648.166 | 15,264.258 |
| Rolling-20 variance | -8.501 | -6.859 | -5.324 |
| EWMA (0.94) | **-8.554** | **-6.911** | **-5.394** |
| Gaussian GARCH(1,1) | -8.455 | -6.694 | -5.285 |
| Fixed-panel Ridge | 8.918 | -6.467 | -5.052 |
| Daily HAR-style Ridge | 23.721 | -6.107 | -5.127 |

QLIKE is reported as `log(f) + y/f` for positive forecast f and realized variance y; lower is better within a horizon. Negative values are valid under this normalization. The target scale grows with h, so do not compare values across columns.

The paired comparison is candidate QLIKE minus EWMA QLIKE. A positive difference favors EWMA. The intervals below use the longest prespecified circular block for each horizon: 9 at h=1, 10 at h=5 and 40 at h=20. They are Bonferroni familywise 95% intervals across all 18 model-horizon comparisons, based on 10,000 within-fold resamples with seed 15153.

| Candidate minus EWMA | h=1 mean [95% familywise interval] | h=5 mean [95% familywise interval] | h=20 mean [95% familywise interval] |
| --- | ---: | ---: | ---: |
| Training mean | 0.179 [0.024, 0.418] | 0.130 [-0.008, 0.359] | 0.073 [-0.077, 0.356] |
| Last-daily-variance persistence | 2,044.975 [232.211, 6,232.185] | 7,655.077 [429.424, 23,316.343] | 15,269.652 [293.619, 51,212.162] |
| Rolling-20 variance | 0.053 [0.014, 0.109] | 0.052 [0.014, 0.105] | 0.070 [0.013, 0.177] |
| Gaussian GARCH(1,1) | 0.099 [0.002, 0.212] | 0.217 [-0.003, 0.636] | 0.109 [-0.057, 0.444] |
| Fixed-panel Ridge | 17.472 [2.340, 71.036] | 0.444 [0.074, 1.348] | 0.343 [-0.017, 1.322] |
| Daily HAR-style Ridge | 32.275 [2.820, 126.551] | 0.803 [0.113, 2.781] | 0.267 [-0.015, 0.910] |

Some adjusted intervals cross zero, so the lowest pooled mean does not imply uniform separation under the prespecified uncertainty analysis. At h=1, the largest Ridge and HAR-style paired loss gap is at origin 2020-08-10. Removing that single largest positive gap leaves mean differences of 4.269 and 10.131, respectively. The tail analysis is a sensitivity description, not an alternate selection rule.

## Real-data features, limits and classroom takeaways

No synthetic X or Y enters the empirical runs summarized here. Engineered features such as lagged returns, OHLC range estimators and rolling variance are transformations of observed warehouse rows. Synthetic fixtures in the repository are software tests only.

The source labels TradingView and OANDA:XAUUSD do not authenticate vendor identity, quote definition or historical availability. The Phase 15.3 run is adaptive development evidence. It does not have an untouched independent holdout, verified point-in-time clocks, or a transaction-cost and execution evaluation. The user's stated academic-use position is recorded as their position, not an independent source authorization decision.

Classroom discussion can focus on three questions:

1. Why does a volatility forecast need a different target and loss from a return forecast?
2. What does a shared information cutoff repair, and what source-clock uncertainty remains?
3. How can a best average score coexist with paired intervals that cross zero?

The next project step is synthesis and explanation only. A negative result does not itself justify another feature search.

## Source map

- Current phase evidence and decisions: [EDA_MISSION.md](../../EDA_MISSION.md).
- Full fair-cutoff metrics, intervals, protocols, source fingerprints and model cards: [Phase 15.3 canonical run](../../reports/figures/2026-11-07_10-26-13_xauusd_phase15_3_fair_cutoff/) and [reproducibility copy](../../reports/figures/2026-11-07_10-26-13_xauusd_phase15_3_fair_cutoff_repro/).
- Current methods: [EDA and statistics](../../docs/01_EDA_AND_STATISTICS.md) and [models and trading](../../docs/02_MODELS_AND_TRADING.md).
- Earlier phase findings and target limits: `EDA_MISSION.md`, dated Phase 9–15.2 sections.
- Conceptual heavy-tail and dependence evidence: [Complete EDA Compendium, pp. 13 and 17–18](../../output/pdf/Complete_EDA_Compendium.pdf).

**Decision:** `RESEARCH_NEGATIVE_RESULT`. Classification stays `UNVERIFIED_EXPLORATORY_REAL`; independent validation and trading evidence remain absent.
