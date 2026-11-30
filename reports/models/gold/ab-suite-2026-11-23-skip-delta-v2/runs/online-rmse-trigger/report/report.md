# Gold macro feature final evaluation report

## Status and protocol

This report uses targets, features, and chronological split boundaries derived from one warehouse snapshot. Source-start policy is `common`; earlier snapshot rows remain available to warm up rolling features. Validation and evaluation calendar boundaries are anchored to the full Gold window so policy variants compare the same held-out dates. Feature selection uses training data; model epochs are selected on validation data.
The historical evaluation period has been inspected in prior experiments, so this is exploratory and not a blind confirmatory test.
Macro feature timing remains PIT_CONSERVATIVE; backtest results are descriptive and not execution evidence.

- Evaluation window: 2024-11-19 through 2026-11-19 (517 timeline rows).
- Market as-of maximum age: 3 calendar days; 0 means exact-date alignment only.
- Online residual policy: `rmse-trigger`; base forecasts are frozen for paired comparison.
- Residual update ledger: [online_update_events.csv](online_update_events.csv); final adapter weights: [online_residual_weights.json](online_residual_weights.json).
- RMSE trigger: validation reference; 20 matured observations; threshold 10.0%; check every 5 matured observations; 2 consecutive checks.
- Test origins by horizon: H1 509; H5 505; H20 490.
- Warm-up eligibility: candidates with more than 5% missing in training are removed before permutation; the initial training samples are trimmed until the 8-observation windows of remaining candidates are complete. Other missing values use training-only medians.
- H1: warm-up starts 2017-03-29; removed 74 initial train samples; excluded 16 base and 12 macro candidates.
- H5: warm-up starts 2017-03-29; removed 74 initial train samples; excluded 16 base and 12 macro candidates.
- H20: warm-up starts 2017-03-29; removed 74 initial train samples; excluded 16 base and 13 macro candidates.
- Source model run: `training`; selection: stable-block permutation; 4 chronological train-only ranking windows; 5 block shifts per window; top 30 per horizon.
- Model fits complete: 51/51 model/horizon fits; failed: 0.
- Tournament roster: 17 models per horizon.
- Optional Delta-family models: skipped.
- Skipped optional models: linear_delta, kernel_delta, neural_deltanet2, kernel_deltanet2, linear_deltanet2, hmm_delta, hmm_deltanet2, delta_rule, gdn, kda, kernel_delta_rule, kernel_gdn, kernel_kda, linear_delta_rule, linear_gdn, linear_kda, hmm_delta_rule, hmm_gdn, hmm_kda, attention_deltanet2, attention_delta_rule, attention_gdn, attention_kda, attention_kernel_deltanet2, attention_kernel_delta_rule, attention_kernel_gdn, attention_kernel_kda, attention_linear_deltanet2, attention_linear_delta_rule, attention_linear_gdn, attention_linear_kda, attention_hmm_deltanet2, attention_hmm_delta_rule, attention_hmm_gdn, attention_hmm_kda.
- AutoGluon learners reported separately: autogluon_gbm, autogluon_catboost, autogluon_xgboost, autogluon_random_forest, autogluon_extra_trees, autogluon_knn.
- Backtest: sign(predicted log return), fixed horizon, ignore new signals while invested, 1x exposure, 0/5/10 bps per side; monthly returns compounded from daily equity.
- Figures and artifacts are self-contained in this report directory.

## Test metric leaders (forecast RMSE)

| Horizon | Model | Base RMSE | Final RMSE | RMSE change | Test MAE | Net return at 5 bps | Sharpe | Max drawdown | Trades |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H1 | rbf_svr | 0.015384 | 0.015802 | +2.7% | 0.011493 | -50.64% | -1.432 | -51.77% | 509 |
| H5 | autogluon | 0.032312 | 0.037669 | +16.6% | 0.027857 | -17.79% | -0.388 | -38.17% | 101 |
| H20 | zero_return | 0.064048 | 0.137898 | +115.3% | 0.111867 | 4.30% | 0.073 | -32.00% | 23 |

## Selected feature counts

| Horizon | Candidate features | Selected | Selected macro |
|---:|---:|---:|---:|
| H1 | 123 | 30 | 3 |
| H5 | 127 | 30 | 6 |
| H20 | 126 | 30 | 5 |

## Selected features by horizon

The CSV includes all candidates; the tables below show the 30 selected per horizon.

### H1

| Rank | Feature | Group | Permutation RMSE increase | Fold variation |
|---:|---|---|---:|---:|
| 1 | `silver_silver_momentum_60d` | base_117 | 0.0002215312 | 0.00019069469 |
| 2 | `gold_downside_variance_share_20` | base_117 | 0.00032656245 | 0.00025108181 |
| 3 | `gold_sp500_momentum_5_lagged` | base_117 | 9.6120777e-05 | 5.7377165e-05 |
| 4 | `gold_downside_shock_z` | base_117 | 0.00015696719 | 0.00010611352 |
| 5 | `gold_momentum_20` | base_117 | 0.00021687803 | 0.00030446585 |
| 6 | `gold_usd_real_yield_joint_headwind` | base_117 | 9.6725813e-05 | 7.9731161e-05 |
| 7 | `silver_silver_close_location_value_1d` | base_117 | 0.0001287201 | 0.00010757148 |
| 8 | `gold_directional_balance_20` | base_117 | 9.1904501e-05 | 7.1998546e-05 |
| 9 | `macro_real_yield_regime` | added_macro | 9.3526184e-05 | 8.4398038e-05 |
| 10 | `macro_cpi_6m_annualized` | added_macro | 6.9166721e-05 | 6.5466639e-05 |
| 11 | `gold_sessions_since_rolling_peak_60` | base_117 | 5.0771076e-05 | 2.9539464e-05 |
| 12 | `gold_momentum_60` | base_117 | 0.00010675676 | 0.00011087599 |
| 13 | `gold_failed_high_breakout_20` | base_117 | 6.1624881e-05 | 5.1412644e-05 |
| 14 | `gold_dxy_momentum_20_lagged` | base_117 | 7.4069975e-05 | 7.6921989e-05 |
| 15 | `silver_silver_gold_correlation_60d` | base_117 | 0.00022090385 | 0.00025176441 |
| 16 | `market_vix_ratio_20d` | base_117 | 4.3957781e-05 | 4.3465626e-05 |
| 17 | `macro_cpi_mom_annualized` | added_macro | 0.00010692935 | 0.00018577328 |
| 18 | `gold_rsi_14` | base_117 | 0.00011589823 | 0.00016222344 |
| 19 | `gold_realized_volatility_5` | base_117 | 3.5955419e-05 | 4.030125e-05 |
| 20 | `silver_silver_relative_strength_vs_gold_5d` | base_117 | 3.1928593e-05 | 9.2230777e-05 |
| 21 | `gold_sp500_down_vix_up_risk_state` | base_117 | 5.5523805e-05 | 7.1955945e-05 |
| 22 | `silver_silver_vix_beta_60d` | base_117 | 0.00022283047 | 0.00039008768 |
| 23 | `gold_ohlc_close_location` | base_117 | 5.6169429e-05 | 0.00010201341 |
| 24 | `gold_resilience_during_joint_headwind` | base_117 | 3.038662e-05 | 5.8045139e-05 |
| 25 | `silver_silver_downside_to_upside_risk_60d` | base_117 | 4.1282342e-05 | 0.00018800533 |
| 26 | `silver_silver_dxy_correlation_60d` | base_117 | 5.1840057e-05 | 7.5884923e-05 |
| 27 | `gold_real_yield_change_20obs_bps` | base_117 | 4.7686938e-05 | 0.00011498399 |
| 28 | `gold_volatility_ratio_5_60` | base_117 | 2.8748431e-05 | 6.1686499e-05 |
| 29 | `silver_silver_gold_correlation_when_sp500_down_60d` | base_117 | 3.5550843e-05 | 9.1997004e-05 |
| 30 | `gold_vix_change_1_lagged` | base_117 | 7.2330534e-05 | 0.00014925027 |
### H5

| Rank | Feature | Group | Permutation RMSE increase | Fold variation |
|---:|---|---|---:|---:|
| 1 | `gold_momentum_20` | base_117 | 0.0023028331 | 0.0018546349 |
| 2 | `gold_downside_variance_share_20` | base_117 | 0.0014929087 | 0.0011963414 |
| 3 | `macro_real_yield_regime` | added_macro | 0.00039679263 | 0.00022504808 |
| 4 | `silver_silver_momentum_60d` | base_117 | 0.0012770279 | 0.0017101159 |
| 5 | `macro_us10y_return_5` | added_macro | 0.00034540557 | 0.0002902214 |
| 6 | `gold_real_yield_change_20obs_bps` | base_117 | 0.00062742131 | 0.00046745536 |
| 7 | `silver_silver_vix_beta_60d` | base_117 | 0.0016475695 | 0.001591678 |
| 8 | `gold_momentum_60` | base_117 | 0.0007277525 | 0.0007213077 |
| 9 | `gold_momentum_accel_5v20` | base_117 | 0.00023870268 | 0.00014748904 |
| 10 | `gold_real_yield_change_1obs_bps` | base_117 | 0.00019007719 | 4.4828464e-05 |
| 11 | `macro_fed_vs_bond_divergence` | added_macro | 0.00020056978 | 7.1107356e-05 |
| 12 | `silver_silver_momentum_20d` | base_117 | 0.00033750316 | 0.00036452671 |
| 13 | `silver_silver_realized_volatility_60d` | base_117 | 0.00031877594 | 0.00035470242 |
| 14 | `silver_silver_gold_correlation_120d` | base_117 | 0.00035380548 | 0.00055790479 |
| 15 | `gold_silver_momentum_20_lagged` | base_117 | 0.00028544707 | 0.00032655197 |
| 16 | `macro_real_yield_zscore_60` | added_macro | 0.00035624374 | 0.00039897537 |
| 17 | `gold_downside_shock_z` | base_117 | 0.00031839467 | 0.00035794256 |
| 18 | `gold_silver_return_beta_120_lagged` | base_117 | 0.000266496 | 0.00039613634 |
| 19 | `macro_policy_reversal_flag` | added_macro | 0.00013385186 | 5.5029062e-05 |
| 20 | `macro_fed_policy_regime` | added_macro | 0.00016469494 | 0.00013807231 |
| 21 | `gold_usd_real_yield_joint_headwind` | base_117 | 0.00023395738 | 0.00034216709 |
| 22 | `gold_cot_open_interest_change_4w_pct` | base_117 | 0.00021261508 | 0.00046965101 |
| 23 | `gold_cot_net_spec_share_change_1w` | base_117 | 0.00016857927 | 0.00020100522 |
| 24 | `gold_sp500_momentum_5_lagged` | base_117 | 0.00019847408 | 0.00031472294 |
| 25 | `gold_ema20_distance` | base_117 | 0.00013098618 | 0.0012698647 |
| 26 | `silver_silver_dxy_correlation_60d` | base_117 | 0.00021033925 | 0.00026260102 |
| 27 | `gold_sp500_down_vix_up_risk_state` | base_117 | 0.00012955903 | 0.00013977581 |
| 28 | `silver_silver_gold_correlation_when_sp500_down_60d` | base_117 | 0.0003109549 | 0.00054218516 |
| 29 | `silver_silver_gold_correlation_when_vix_up_60d` | base_117 | 0.00010640497 | 0.00058088505 |
| 30 | `silver_silver_realized_volatility_20d` | base_117 | 0.00014766725 | 0.00018229232 |
### H20

| Rank | Feature | Group | Permutation RMSE increase | Fold variation |
|---:|---|---|---:|---:|
| 1 | `macro_real_yield_zscore_20` | added_macro | 0.0060238505 | 0.003430656 |
| 2 | `gold_real_yield_change_5obs_bps` | base_117 | 0.0043710621 | 0.0035860995 |
| 3 | `gold_real_yield_change_20obs_bps` | base_117 | 0.0024430141 | 0.0025301463 |
| 4 | `gold_silver_return_beta_120_lagged` | base_117 | 0.0032232083 | 0.0036451372 |
| 5 | `macro_real_yield_zscore_60` | added_macro | 0.0026822019 | 0.0018925991 |
| 6 | `gold_dxy_momentum_5_lagged` | base_117 | 0.0020510396 | 0.0022836708 |
| 7 | `gold_downside_variance_share_20` | base_117 | 0.0030255327 | 0.002132695 |
| 8 | `gold_realized_volatility_20` | base_117 | 0.00074342796 | 0.00023988003 |
| 9 | `gold_drawdown_60` | base_117 | 0.0021646066 | 0.002105114 |
| 10 | `silver_silver_vix_beta_60d` | base_117 | 0.00092063371 | 0.00050332522 |
| 11 | `gold_cot_gold_momentum_4w_at_report` | base_117 | 0.0015539627 | 0.0014754216 |
| 12 | `market_dxy_return_1d` | base_117 | 0.00064438441 | 0.00038478763 |
| 13 | `macro_breakeven_10y` | added_macro | 0.0019252975 | 0.001854238 |
| 14 | `macro_yield_policy_ratio` | added_macro | 0.00053009038 | 0.00053716211 |
| 15 | `gold_cot_net_spec_share_of_oi` | base_117 | 0.0004185872 | 0.00051754813 |
| 16 | `gold_dxy_momentum_20_lagged` | base_117 | 0.00057305208 | 0.00070046633 |
| 17 | `gold_cot_net_spec_share_change_1w` | base_117 | 0.00026556485 | 0.00018129068 |
| 18 | `silver_silver_gold_correlation_when_vix_up_60d` | base_117 | 0.0027675025 | 0.0071677957 |
| 19 | `silver_silver_gold_beta_120d` | base_117 | 0.0010186977 | 0.0012496489 |
| 20 | `gold_realized_volatility_60` | base_117 | 0.0007432603 | 0.0015764715 |
| 21 | `silver_silver_momentum_60d` | base_117 | 0.00049528722 | 0.0006496471 |
| 22 | `silver_silver_gold_beta_60d` | base_117 | 0.00026668953 | 0.00020374166 |
| 23 | `gold_sp500_down_vix_up_risk_state` | base_117 | 0.00032663549 | 0.00054862006 |
| 24 | `gold_realized_volatility_5` | base_117 | 0.0006458029 | 0.0012578282 |
| 25 | `silver_silver_downside_to_upside_risk_60d` | base_117 | 0.00038337393 | 0.00048104654 |
| 26 | `gold_vix_change_5_lagged` | base_117 | 0.0002617017 | 0.00042712783 |
| 27 | `gold_fed_funds_rate_pct` | base_117 | 0.00088952226 | 0.0017572794 |
| 28 | `gold_cpi_level` | base_117 | 0.00082277452 | 0.0015234976 |
| 29 | `macro_cpi_6m_annualized` | added_macro | 0.00025881713 | 0.00039117985 |
| 30 | `silver_silver_close_location_value_1d` | base_117 | 0.00011593141 | 7.2824428e-05 |

## Feature selection and correlations

`feature_selection.csv` lists every candidate feature, its train-only permutation rank and score, and whether it was selected. Full candidate catalogs are available as paginated PDFs and CSVs. Correlation matrices are computed from training partition rows only.

- H1: [candidate catalog PDF](feature_selection/catalogs/candidate_catalog_h1.pdf) · [candidate CSV](feature_selection/candidate_catalog_h1.csv) · [all-candidate permutation](feature_selection/permutation_all_candidates_h1.png) · [selected permutation and correlation](feature_selection/permutation_selected_correlation_h1.png) · [full candidate correlation](feature_selection/correlation_all_candidates_h1.png) · [full matrix CSV](feature_selection/correlation_candidates_h1.csv) · [selected matrix CSV](feature_selection/correlation_selected_h1.csv)
- H5: [candidate catalog PDF](feature_selection/catalogs/candidate_catalog_h5.pdf) · [candidate CSV](feature_selection/candidate_catalog_h5.csv) · [all-candidate permutation](feature_selection/permutation_all_candidates_h5.png) · [selected permutation and correlation](feature_selection/permutation_selected_correlation_h5.png) · [full candidate correlation](feature_selection/correlation_all_candidates_h5.png) · [full matrix CSV](feature_selection/correlation_candidates_h5.csv) · [selected matrix CSV](feature_selection/correlation_selected_h5.csv)
- H20: [candidate catalog PDF](feature_selection/catalogs/candidate_catalog_h20.pdf) · [candidate CSV](feature_selection/candidate_catalog_h20.csv) · [all-candidate permutation](feature_selection/permutation_all_candidates_h20.png) · [selected permutation and correlation](feature_selection/permutation_selected_correlation_h20.png) · [full candidate correlation](feature_selection/correlation_all_candidates_h20.png) · [full matrix CSV](feature_selection/correlation_candidates_h20.csv) · [selected matrix CSV](feature_selection/correlation_selected_h20.csv)

## Model results for every completed fit

`test_and_backtest_metrics.csv` contains every forecasting and trading metric for every completed model at all three transaction costs. The figures below show every completed model at the primary 5 bps/side cost.

- [Chronological split timeline](evaluation_split_timeline.png)
- H1: [forecast metrics](forecast_metrics_all_models_h1.png) · [backtest metrics](backtest_metrics_all_models_h1.png) · [cost sensitivity](cost_sensitivity_all_models_h1.png) · [monthly returns for every model](monthly_returns_all_models_h1.png)
- H5: [forecast metrics](forecast_metrics_all_models_h5.png) · [backtest metrics](backtest_metrics_all_models_h5.png) · [cost sensitivity](cost_sensitivity_all_models_h5.png) · [monthly returns for every model](monthly_returns_all_models_h5.png)
- H20: [forecast metrics](forecast_metrics_all_models_h20.png) · [backtest metrics](backtest_metrics_all_models_h20.png) · [cost sensitivity](cost_sensitivity_all_models_h20.png) · [monthly returns for every model](monthly_returns_all_models_h20.png)

## Test equity and monthly backtest

Monthly returns and daily equity curves are provided for every completed model at 5 bps per side. The first and last calendar months may be partial. Figures show the eight lowest test-RMSE models per horizon; ranking on this evaluation block is descriptive and must not be used for further model selection.

- [H1 equity and monthly return figure](test_equity_monthly_h1.png)
- [H5 equity and monthly return figure](test_equity_monthly_h5.png)
- [H20 equity and monthly return figure](test_equity_monthly_h20.png)

## Failed fits

None.

## Tables

- `test_and_backtest_metrics.csv`: forecast and strategy metrics at 0/5/10 bps per side.
- `tournament_5bps.csv`: model leaderboard at the primary 5 bps cost.
- `monthly_backtest_returns_5bps.csv`: per-model, per-horizon calendar-month compounded returns.
- `equity_curves_5bps.csv`, `trades_5bps.csv`: daily equity and trade-level records.
- `feature_selection.csv`: complete candidate list, permutation ranking, and selected flags.
