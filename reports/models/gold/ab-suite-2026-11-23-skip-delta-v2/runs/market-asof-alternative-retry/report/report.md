# Gold macro feature final evaluation report

## Status and protocol

This report uses targets, features, and chronological split boundaries derived from one warehouse snapshot. Source-start policy is `common`; earlier snapshot rows remain available to warm up rolling features. Validation and evaluation calendar boundaries are anchored to the full Gold window so policy variants compare the same held-out dates. Feature selection uses training data; model epochs are selected on validation data.
The historical evaluation period has been inspected in prior experiments, so this is exploratory and not a blind confirmatory test.
Macro feature timing remains PIT_CONSERVATIVE; backtest results are descriptive and not execution evidence.

- Evaluation window: 2024-11-19 through 2026-11-19 (517 timeline rows).
- Market as-of maximum age: 1 calendar days; 0 means exact-date alignment only.
- Online residual policy: `none`; base forecasts are frozen for paired comparison.
- Residual update ledger: [online_update_events.csv](online_update_events.csv); final adapter weights: [online_residual_weights.json](online_residual_weights.json).
- Online residual update events: 0.
- Test origins by horizon: H1 509; H5 505; H20 490.
- Warm-up eligibility: candidates with more than 5% missing in training are removed before permutation; the initial training samples are trimmed until the 8-observation windows of remaining candidates are complete. Other missing values use training-only medians.
- H1: warm-up starts 2017-03-26; removed 71 initial train samples; excluded 37 base and 12 macro candidates.
- H5: warm-up starts 2017-03-26; removed 71 initial train samples; excluded 37 base and 12 macro candidates.
- H20: warm-up starts 2017-03-26; removed 71 initial train samples; excluded 37 base and 13 macro candidates.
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
| H1 | autogluon_knn | 0.015047 | 0.015047 | +0.0% | 0.010909 | -7.50% | -0.153 | -24.46% | 509 |
| H5 | autogluon_extra_trees | 0.032108 | 0.032108 | +0.0% | 0.024677 | 30.09% | 0.588 | -23.98% | 101 |
| H20 | hmm | 0.062454 | 0.062454 | +0.0% | 0.049912 | 52.37% | 0.683 | -29.19% | 25 |

## Selected feature counts

| Horizon | Candidate features | Selected | Selected macro |
|---:|---:|---:|---:|
| H1 | 102 | 30 | 6 |
| H5 | 106 | 30 | 8 |
| H20 | 105 | 30 | 8 |

## Selected features by horizon

The CSV includes all candidates; the tables below show the 30 selected per horizon.

### H1

| Rank | Feature | Group | Permutation RMSE increase | Fold variation |
|---:|---|---|---:|---:|
| 1 | `gold_downside_variance_share_20` | base_117 | 0.00036898143 | 0.00017040212 |
| 2 | `gold_momentum_20` | base_117 | 0.00027383316 | 0.00014855534 |
| 3 | `silver_silver_close_location_value_1d` | base_117 | 0.00020950443 | 3.8453319e-05 |
| 4 | `gold_rsi_14` | base_117 | 0.00020421947 | 0.00016818479 |
| 5 | `gold_downside_shock_z` | base_117 | 0.00019383538 | 0.00012445822 |
| 6 | `gold_directional_balance_20` | base_117 | 0.00013820396 | 0.00010723316 |
| 7 | `gold_realized_volatility_5` | base_117 | 7.0728501e-05 | 3.5310061e-05 |
| 8 | `silver_silver_momentum_60d` | base_117 | 8.8796793e-05 | 9.0688316e-05 |
| 9 | `macro_real_yield_regime` | added_macro | 0.00013184173 | 9.7061389e-05 |
| 10 | `gold_ema20_distance` | base_117 | 0.00013812307 | 0.00012686697 |
| 11 | `gold_sessions_since_rolling_peak_60` | base_117 | 9.5500734e-05 | 8.5066928e-05 |
| 12 | `silver_silver_gold_neutral_return_1d` | base_117 | 0.00010121194 | 0.00012254249 |
| 13 | `gold_failed_high_breakout_20` | base_117 | 3.7175625e-05 | 2.3831996e-05 |
| 14 | `silver_silver_dxy_beta_60d` | base_117 | 0.00020565585 | 0.00034908154 |
| 15 | `silver_silver_sp500_correlation_60d` | base_117 | 0.0001895549 | 0.00031910336 |
| 16 | `silver_silver_gold_correlation_120d` | base_117 | 3.1620178e-05 | 2.6764352e-05 |
| 17 | `macro_cpi_6m_annualized` | added_macro | 2.8210586e-05 | 2.2595362e-05 |
| 18 | `gold_ohlc_close_location` | base_117 | 7.3737185e-05 | 9.7461407e-05 |
| 19 | `gold_path_efficiency_20` | base_117 | 6.849979e-05 | 0.00011775847 |
| 20 | `macro_cpi_mom_annualized` | added_macro | 0.0001001768 | 0.00021876037 |
| 21 | `silver_silver_vix_beta_60d` | base_117 | 0.00013565848 | 0.00018500841 |
| 22 | `silver_silver_relative_strength_vs_gold_5d` | base_117 | 3.4844352e-05 | 8.6357037e-05 |
| 23 | `silver_silver_gold_beta_fast_slow_gap_20d_60d` | base_117 | 3.5065178e-05 | 6.8178783e-05 |
| 24 | `gold_realized_volatility_20` | base_117 | 2.4418546e-05 | 3.9738957e-05 |
| 25 | `silver_silver_volatility_state_20d_60d` | base_117 | 1.1535543e-05 | 1.1696617e-05 |
| 26 | `silver_silver_realized_volatility_20d` | base_117 | 1.3819396e-05 | 1.8594124e-05 |
| 27 | `macro_cpi_mom_acceleration` | added_macro | 5.262499e-05 | 0.00011661727 |
| 28 | `gold_cot_position_price_divergence_4w` | base_117 | 1.8080152e-05 | 5.0052614e-05 |
| 29 | `macro_cpi_3m_annualized` | added_macro | 1.8839964e-05 | 4.8203033e-05 |
| 30 | `macro_fed_vs_bond_divergence` | added_macro | 4.1002701e-06 | 6.4950253e-05 |
### H5

| Rank | Feature | Group | Permutation RMSE increase | Fold variation |
|---:|---|---|---:|---:|
| 1 | `gold_momentum_20` | base_117 | 0.0041241857 | 0.0028290281 |
| 2 | `silver_silver_momentum_20d` | base_117 | 0.0010351136 | 0.00077631079 |
| 3 | `silver_silver_momentum_60d` | base_117 | 0.00074947878 | 0.00049827108 |
| 4 | `macro_real_yield_zscore_60` | added_macro | 0.00088728405 | 0.001024532 |
| 5 | `macro_real_yield_regime` | added_macro | 0.00042465922 | 0.00030050289 |
| 6 | `gold_momentum_accel_5v20` | base_117 | 0.00035985859 | 0.00020275796 |
| 7 | `gold_ema20_distance` | base_117 | 0.0010288651 | 0.00092553291 |
| 8 | `silver_silver_dxy_beta_60d` | base_117 | 0.0016786358 | 0.0026831314 |
| 9 | `macro_fed_vs_bond_divergence` | added_macro | 0.00024438405 | 0.00018489966 |
| 10 | `macro_fed_policy_regime` | added_macro | 0.00017064465 | 3.369985e-05 |
| 11 | `silver_silver_sp500_correlation_60d` | base_117 | 0.0010952864 | 0.0016710032 |
| 12 | `gold_downside_variance_share_20` | base_117 | 0.00069913101 | 0.0011227819 |
| 13 | `gold_momentum_60` | base_117 | 0.00028544519 | 0.00054976493 |
| 14 | `gold_realized_volatility_5` | base_117 | 0.00016015779 | 0.00013169718 |
| 15 | `gold_downside_shock_z` | base_117 | 0.00022535178 | 0.00029284486 |
| 16 | `gold_real_yield_change_20obs_bps` | base_117 | 0.00041140401 | 0.00081739143 |
| 17 | `gold_sessions_since_rolling_peak_60` | base_117 | 0.00011031266 | 6.7028688e-05 |
| 18 | `macro_us10y_return_5` | added_macro | 0.00014575682 | 0.00043624168 |
| 19 | `silver_silver_close_location_value_1d` | base_117 | 8.5716474e-05 | 4.0991808e-05 |
| 20 | `silver_silver_gold_neutral_return_1d` | base_117 | 0.00010459966 | 9.8512008e-05 |
| 21 | `silver_silver_gold_correlation_120d` | base_117 | 0.00020050161 | 0.00029642383 |
| 22 | `gold_rsi_14` | base_117 | 0.00015025049 | 0.00028088955 |
| 23 | `gold_failed_high_breakout_20` | base_117 | 0.00014916172 | 0.00030999546 |
| 24 | `macro_policy_reversal_flag` | added_macro | 8.918687e-05 | 5.3442612e-05 |
| 25 | `macro_cpi_mom_annualized` | added_macro | 0.00044243389 | 0.0010939531 |
| 26 | `silver_silver_gold_beta_fast_slow_gap_20d_60d` | base_117 | 8.7356763e-05 | 0.00013218801 |
| 27 | `gold_cot_open_interest_change_4w_pct` | base_117 | 0.00034075653 | 0.00072091971 |
| 28 | `gold_momentum_5` | base_117 | -7.6547543e-05 | 0.00055435624 |
| 29 | `gold_cot_net_spec_share_change_1w` | base_117 | 8.5022881e-05 | 0.00015721384 |
| 30 | `macro_term_policy_spread_change_5` | added_macro | -6.1978291e-05 | 0.00064035091 |
### H20

| Rank | Feature | Group | Permutation RMSE increase | Fold variation |
|---:|---|---|---:|---:|
| 1 | `macro_real_yield_zscore_20` | added_macro | 0.0022763301 | 0.0010980169 |
| 2 | `macro_real_yield_zscore_60` | added_macro | 0.0031855225 | 0.002252805 |
| 3 | `silver_silver_sp500_correlation_60d` | base_117 | 0.0040557373 | 0.0043253228 |
| 4 | `gold_real_yield_change_5obs_bps` | base_117 | 0.0029021218 | 0.0025468582 |
| 5 | `gold_realized_volatility_5` | base_117 | 0.0012422467 | 0.0012268649 |
| 6 | `silver_silver_close_location_value_1d` | base_117 | 0.00051891045 | 0.00028992862 |
| 7 | `gold_cpi_level` | base_117 | 0.00044988134 | 0.00018322556 |
| 8 | `macro_us10y_zscore_20` | added_macro | 0.0016560952 | 0.0017024568 |
| 9 | `macro_us10y_change_20` | added_macro | 0.0027253151 | 0.0035793437 |
| 10 | `gold_downside_variance_share_20` | base_117 | 0.0010825742 | 0.00099332481 |
| 11 | `gold_directional_balance_20` | base_117 | 0.00074935774 | 0.00074315208 |
| 12 | `silver_silver_dxy_beta_60d` | base_117 | 0.00078885985 | 0.001684153 |
| 13 | `gold_cot_net_spec_share_of_oi` | base_117 | 0.0010158445 | 0.0017807511 |
| 14 | `gold_real_yield_change_20obs_bps` | base_117 | 0.00056159092 | 0.00058256249 |
| 15 | `silver_silver_gold_divergence_streak_days` | base_117 | 0.00028319529 | 0.00016998796 |
| 16 | `gold_drawdown_60` | base_117 | 0.0010842147 | 0.0020340498 |
| 17 | `silver_silver_momentum_20d` | base_117 | 0.00067921551 | 0.0012828191 |
| 18 | `gold_realized_volatility_60` | base_117 | 0.0007600124 | 0.0012517958 |
| 19 | `macro_nominal_real_yield_decomposition` | added_macro | 0.00032538017 | 0.0004133835 |
| 20 | `gold_momentum_60` | base_117 | 0.00081256159 | 0.0013974758 |
| 21 | `silver_silver_gold_beta_120d` | base_117 | 0.00065445779 | 0.0014112374 |
| 22 | `silver_silver_momentum_60d` | base_117 | 0.00068963338 | 0.0011150716 |
| 23 | `gold_realized_volatility_20` | base_117 | 0.00028635666 | 0.00028328755 |
| 24 | `gold_cot_gold_momentum_4w_at_report` | base_117 | 0.00095081361 | 0.001343161 |
| 25 | `gold_momentum_20` | base_117 | 0.0004392308 | 0.00081643798 |
| 26 | `macro_cpi_mom_annualized` | added_macro | 0.00026889853 | 0.00031810693 |
| 27 | `macro_breakeven_10y` | added_macro | 0.0019067629 | 0.0028164318 |
| 28 | `gold_atr14_pct` | base_117 | 0.00024121121 | 0.00030660542 |
| 29 | `macro_real_yield_drawdown` | added_macro | 0.00032971767 | 0.00097442401 |
| 30 | `gold_downside_shock_z` | base_117 | 0.00022520559 | 0.00039256684 |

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
