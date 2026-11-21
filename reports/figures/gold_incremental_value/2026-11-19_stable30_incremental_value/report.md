# Gold Stable-30 incremental value experiment

## Scope and validity

Result classification: **MIXED_OR_INCONCLUSIVE**.
All results are exploratory: development folds were previously inspected; these are not independent final validation.
Canonical development prefix ends at exclusive row 2064; every label satisfies `origin + horizon < 2064`.
Stable-30 membership and the prior selection procedure were frozen. Pearson `|r| >= 0.90` is descriptive clustering only.
Primary forecasts use identical timestamps within each horizon and fold. `native_complete_features` and `all117_complete_case` are reported as missingness sensitivities.

## Forecast results

| Horizon | AG Stable-30 RMSE | AG Full-117 RMSE | AG Gold-only RMSE | Zero RMSE | Historical-mean RMSE | Stable-30 direction vs always-positive |
|---:|---:|---:|---:|---:|---:|---:|
| H1 | 0.008951 | 0.008897 | 0.009030 | 0.008866 | 0.008864 | 0.520 vs 0.519 |
| H5 | 0.020063 | 0.019746 | 0.019557 | 0.019482 | 0.019430 | 0.512 vs 0.550 |
| H20 | 0.038791 | 0.039835 | 0.038463 | 0.038476 | 0.037985 | 0.602 vs 0.585 |

At pooled OOF level, Stable-30 AutoGluon beats Full-117 AutoGluon in 1/3 horizons. Paired RMSE differences use candidate minus reference (negative favors Stable-30):

| Horizon | RMSE difference | Moving-block 95% CI | Holm p-value |
|---:|---:|---:|---:|
| H1 | +0.000054 | [-0.000034, +0.000128] | 0.351 |
| H5 | +0.000317 | [-0.000297, +0.000985] | 0.355 |
| H20 | -0.001044 | [-0.004482, +0.002179] | 0.954 |

Stable-30 AutoGluon does not beat both Full-117 and Gold-only consistently. For H1/H5/H20 its RMSE is slightly worse than zero and historical-mean baselines; Gold-only AutoGluon is effectively tied with zero return at H20. Directional accuracy is only modestly above the always-positive rate at H1/H20 and below it at H5. These results do not establish reliable incremental predictive value.

### Missing-value coverage sensitivity

| Horizon | Native n (Stable-30 / Full-117 / Gold-only) | Native RMSE (same order) | All-117-complete RMSE (same order) |
|---:|---:|---:|---:|
| H1 | 796 / 796 / 1031 | 0.009216 / 0.009128 / 0.009030 | 0.009216 / 0.009128 / 0.009202 |
| H5 | 946 / 792 / 1027 | 0.020027 / 0.019784 / 0.019557 | 0.020114 / 0.019784 / 0.019672 |
| H20 | 859 / 780 / 1012 | 0.039156 / 0.039768 / 0.038463 | 0.038555 / 0.039768 / 0.038360 |
Native coverage requires all requested features for that configuration to be observed. All-117-complete rows use identical timestamps across feature sets. The conclusion remains mixed and does not show a Stable-30 predictive advantage.

## Feature-selection stability

Features selected in all three outer folds: H1 12, H5 9, H20 6. 27 distinct features appeared at least once in all three horizons.
Mean cross-horizon Jaccard overlap was H1/H5 0.34, H1/H20 0.24, and H5/H20 0.26; membership and signs are detailed in `feature_selection_stability.csv`.

## Trading results at 5 bps per side

| Horizon | Stable-30 AG return | Sharpe | Max drawdown | Trades | Buy & Hold return |
|---:|---:|---:|---:|---:|---:|
| H1 | -42.6% | -1.009 | -48.3% | 1031 | 40.5% |
| H5 | 28.1% | 0.464 | -28.8% | 206 | 40.5% |
| H20 | 64.7% | 0.942 | -18.5% | 51 | 40.5% |

Buy & Hold, always-long, momentum, zero-position cash, and Ridge forecasts use the same date span, costs, and simulator. Exposure-matched buy-and-hold returns are in `exposure_matched_benchmarks.csv`; transaction-cost sensitivity at 0/2/5/10 bps per side is in `transaction_cost_sensitivity.csv`. Financing is zero by assumption, not a verified funding schedule.

## H20 attribution and market exposure

Stable-30 AutoGluon H20 had Gold beta 0.92 (block-bootstrap 95% CI 0.69 to 1.12) and annualized regression alpha -12.1% (95% CI -38.0% to 17.1%), controlling for lagged volatility. The alpha interval includes zero.
It was long 91.1% and short 7.8% of observed rows, with 98.8% average absolute exposure. Its +64.7% return exceeded one-times Buy & Hold (40.5%) and the average-exposure-matched passive result (40.0%) on this inspected window, but does not prove alpha.
H20 long and short gross log contributions were +0.446 and +0.104; costs contributed -0.051. The five best trades generated 37.4% of winning gains. Regime sensitivity is recorded in `trading_by_volatility_regime.csv`.
Under the median lagged-volatility split, H20 compounded 25.2% in low volatility and 44.0% in high volatility (516 daily observations each); Gold mean returns were positive in both regimes. This window does not isolate regime effects from market exposure.

## Eight research questions

1. **Stable-30 vs Full-117:** mixed by horizon and model; AG Stable-30 improves only at H20, with uncertainty intervals crossing zero.
2. **Stable-30 vs Gold-only:** no consistent win; AG Stable-30 is slightly lower at H1, while Gold-only is slightly lower at H5/H20. The paired uncertainty intervals do not support a robust advantage.
3. **AutoGluon vs simple forecasts:** no reliable win; pooled RMSE is generally no better than zero or historical mean.
4. **Consistency:** absent across H1, H5, and H20; fold-level details and corrections are in the paired CSV.
5. **Net trading:** Stable-30 AG outperforms the other model feature sets at H5/H20, but remains below Buy & Hold at H5 and its broad window returns remain exploratory.
6. **H20 exposure vs alpha:** substantial Gold beta and long exposure; alpha uncertainty includes zero. Positive short contribution and a small set of trades help, but cannot establish skill.
7. **Credible incremental value:** not demonstrated on previously inspected development folds.
8. **Remaining limits:** source release/vintage times, executable close prices, actual broker costs, and financing remain unverified; a genuinely untouched forward period is needed.

## Validation and artifacts

Strict target boundary and fold purging are asserted in the run. Prediction timestamps are aligned and audited; H20 log attribution must reconcile to final equity. The focused research and artifact suites passed 14/14 tests; the complete models test folder passed 44/44. Required outputs and figure exports are hashed in `manifest.json`.
Each of the 12 figures is exported in PNG (300 DPI), SVG, and PDF. No holdout observations were used.
