# Gold macro feature final evaluation report

## Status and protocol

This report uses targets, features, and chronological split boundaries derived from one warehouse snapshot. Source-start policy is `common`; earlier snapshot rows remain available to warm up rolling features. Validation and evaluation calendar boundaries are anchored to the full Gold window so policy variants compare the same held-out dates. Feature selection uses training data; model epochs are selected on validation data.
The historical evaluation period has been inspected in prior experiments, so this is exploratory and not a blind confirmatory test.
Macro feature timing remains PIT_CONSERVATIVE; backtest results are descriptive and not execution evidence.

- Evaluation window: 2024-11-19 through 2026-11-19 (517 timeline rows).
- Market as-of maximum age: 3 calendar days; 0 means exact-date alignment only.
- Online residual policy: `none`; base forecasts are frozen for paired comparison.
- Residual update ledger: [online_update_events.csv](online_update_events.csv); final adapter weights: [online_residual_weights.json](online_residual_weights.json).
- Online residual update events: 0.
- Test origins by horizon: H1 509; H5 505; H20 490.
- Warm-up eligibility: all candidates are retained; missing values use training-only medians.
- H1: warm-up starts 2016-12-13; removed 0 initial train samples; excluded 0 base and 0 macro candidates.
- H5: warm-up starts 2016-12-13; removed 0 initial train samples; excluded 0 base and 0 macro candidates.
- H20: warm-up starts 2016-12-13; removed 0 initial train samples; excluded 0 base and 0 macro candidates.
- Source model run: `training`; selection: stable-block permutation; 4 chronological train-only ranking windows; 5 block shifts per window; top 30 per horizon.
- Model fits complete: 49/51 model/horizon fits; failed: 2.
- Tournament roster: 17 models per horizon.
- Optional Delta-family models: skipped.
- Skipped optional models: linear_delta, kernel_delta, neural_deltanet2, kernel_deltanet2, linear_deltanet2, hmm_delta, hmm_deltanet2, delta_rule, gdn, kda, kernel_delta_rule, kernel_gdn, kernel_kda, linear_delta_rule, linear_gdn, linear_kda, hmm_delta_rule, hmm_gdn, hmm_kda, attention_deltanet2, attention_delta_rule, attention_gdn, attention_kda, attention_kernel_deltanet2, attention_kernel_delta_rule, attention_kernel_gdn, attention_kernel_kda, attention_linear_deltanet2, attention_linear_delta_rule, attention_linear_gdn, attention_linear_kda, attention_hmm_deltanet2, attention_hmm_delta_rule, attention_hmm_gdn, attention_hmm_kda.
- AutoGluon learners reported separately: autogluon_gbm, autogluon_catboost, autogluon_xgboost, autogluon_random_forest, autogluon_extra_trees, autogluon_knn.
- Backtest: sign(predicted log return), fixed horizon, ignore new signals while invested, 1x exposure, 0/5/10 bps per side; monthly returns compounded from daily equity.
- Figures and artifacts are self-contained in this report directory.

## Test metric leaders (forecast RMSE)

| Horizon | Model | Base RMSE | Final RMSE | RMSE change | Test MAE | Net return at 5 bps | Sharpe | Max drawdown | Trades |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H1 | autogluon_knn | 0.015141 | 0.015141 | +0.0% | 0.011060 | -20.81% | -0.521 | -42.53% | 509 |
| H5 | autogluon_gbm | 0.032534 | 0.032534 | +0.0% | 0.024748 | 7.38% | 0.118 | -31.92% | 101 |
| H20 | ridge | 0.060127 | 0.060127 | +0.0% | 0.047698 | 64.77% | 0.932 | -17.62% | 25 |

## Selected feature counts

| Horizon | Candidate features | Selected | Selected macro |
|---:|---:|---:|---:|
| H1 | 151 | 30 | 3 |
| H5 | 155 | 30 | 6 |
| H20 | 155 | 30 | 9 |

## Selected features by horizon

The CSV includes all candidates; the tables below show the 30 selected per horizon.

### H1

| Rank | Feature | Group | Permutation RMSE increase | Fold variation |
|---:|---|---|---:|---:|
| 1 | `gold_downside_variance_share_20` | base_117 | 0.00039371509 | 0.00032817465 |
| 2 | `silver_silver_vix_beta_60d` | base_117 | 0.0004148737 | 0.00050102694 |
| 3 | `gold_cpi_mom_pct` | base_117 | 0.00027650922 | 0.00023006146 |
| 4 | `silver_silver_gold_correlation_when_vix_up_60d` | base_117 | 0.00016223277 | 0.00013787644 |
| 5 | `silver_silver_momentum_60d` | base_117 | 0.00019569769 | 0.00017627557 |
| 6 | `silver_silver_realized_volatility_60d` | base_117 | 0.00011181229 | 0.00012812551 |
| 7 | `gold_usd_real_yield_joint_headwind` | base_117 | 6.7425133e-05 | 2.1049243e-05 |
| 8 | `silver_silver_close_location_value_1d` | base_117 | 8.762329e-05 | 7.6189105e-05 |
| 9 | `gold_momentum_20` | base_117 | 0.00018349472 | 0.00021305722 |
| 10 | `silver_silver_gold_ratio_zscore_252d` | base_117 | 7.5645354e-05 | 6.1601199e-05 |
| 11 | `gold_rsi_14` | base_117 | 0.00010362677 | 0.00010804829 |
| 12 | `gold_drawdown_60` | base_117 | 0.00016851207 | 0.00017841799 |
| 13 | `gold_dxy_momentum_20_lagged` | base_117 | 5.7626635e-05 | 3.7247315e-05 |
| 14 | `gold_directional_balance_20` | base_117 | 0.00011561879 | 0.00017029208 |
| 15 | `silver_silver_momentum_20d` | base_117 | 0.0001145504 | 0.0001406691 |
| 16 | `gold_downside_shock_z` | base_117 | 8.5819935e-05 | 9.0612009e-05 |
| 17 | `macro_cpi_direction` | added_macro | 5.8787457e-05 | 6.3019758e-05 |
| 18 | `silver_silver_return_shock_robust_z_60d` | base_117 | 5.185078e-05 | 6.8731687e-05 |
| 19 | `gold_volatility_ratio_5_60` | base_117 | 9.8026559e-05 | 0.00018200907 |
| 20 | `macro_fed_vs_bond_divergence` | added_macro | 2.9312211e-05 | 9.1176255e-06 |
| 21 | `gold_vix_change_5_lagged` | base_117 | 3.6178744e-05 | 2.4866829e-05 |
| 22 | `gold_cot_position_price_divergence_4w` | base_117 | 4.2023964e-05 | 4.7532249e-05 |
| 23 | `gold_realized_volatility_5` | base_117 | 3.5744636e-05 | 8.9954258e-05 |
| 24 | `silver_silver_gold_correlation_120d` | base_117 | 5.0329743e-05 | 8.8495791e-05 |
| 25 | `gold_realized_volatility_20` | base_117 | 2.5366515e-05 | 2.1224835e-05 |
| 26 | `gold_failed_high_breakout_20` | base_117 | 3.1917716e-05 | 2.8263291e-05 |
| 27 | `gold_silver_ratio_z252_lagged` | base_117 | 4.6353868e-05 | 5.9167031e-05 |
| 28 | `market_vix_ratio_20d` | base_117 | 2.910749e-05 | 3.8207911e-05 |
| 29 | `gold_path_efficiency_20` | base_117 | 4.9372499e-05 | 5.9796422e-05 |
| 30 | `macro_cpi_trend_slope_6` | added_macro | 2.1927992e-05 | 0.00010294119 |
### H5

| Rank | Feature | Group | Permutation RMSE increase | Fold variation |
|---:|---|---|---:|---:|
| 1 | `gold_cpi_mom_pct` | base_117 | 0.0015051727 | 0.00012450139 |
| 2 | `silver_silver_momentum_20d` | base_117 | 0.00052644628 | 0.00028421382 |
| 3 | `gold_real_yield_change_20obs_bps` | base_117 | 0.0004501397 | 0.00025339614 |
| 4 | `silver_silver_realized_volatility_60d` | base_117 | 0.00061776508 | 0.00060800011 |
| 5 | `gold_sp500_momentum_5_lagged` | base_117 | 0.00027128512 | 0.00016365555 |
| 6 | `gold_atr14_pct` | base_117 | 0.00032325773 | 0.00030148754 |
| 7 | `gold_silver_return_beta_120_lagged` | base_117 | 0.00045850737 | 0.00032126985 |
| 8 | `silver_silver_gold_ratio_zscore_252d` | base_117 | 0.0002238313 | 0.00015292371 |
| 9 | `silver_silver_momentum_60d` | base_117 | 0.00085411288 | 0.00094594456 |
| 10 | `gold_momentum_20` | base_117 | 0.00039184491 | 0.0016631072 |
| 11 | `silver_silver_gold_correlation_120d` | base_117 | 0.00051331983 | 0.0015170367 |
| 12 | `macro_macro_regime_state` | added_macro | 0.0001463599 | 0.00010165504 |
| 13 | `gold_ema20_distance` | base_117 | 0.00018571381 | 0.001267166 |
| 14 | `macro_us10y_return_5` | added_macro | 0.00029406345 | 0.00087721718 |
| 15 | `macro_real_yield_zscore_60` | added_macro | 0.00035146093 | 0.00060751767 |
| 16 | `gold_ohlc_log_range` | base_117 | 0.00018054016 | 0.00019040939 |
| 17 | `gold_realized_volatility_60` | base_117 | 0.00031657704 | 0.00045515854 |
| 18 | `silver_silver_gold_correlation_when_vix_up_60d` | base_117 | 0.00013816947 | 0.0013152885 |
| 19 | `silver_silver_intraday_range_shock_vs_60d` | base_117 | 0.00019553045 | 0.00024501037 |
| 20 | `gold_momentum_accel_5v20` | base_117 | 9.8388765e-05 | 6.0697641e-05 |
| 21 | `macro_fed_vs_bond_divergence` | added_macro | 0.00022533987 | 0.00025386287 |
| 22 | `gold_failed_high_breakout_20` | base_117 | 0.00015394015 | 0.00015082104 |
| 23 | `gold_vix_change_5_lagged` | base_117 | 0.00010847819 | 8.0635309e-05 |
| 24 | `gold_silver_return_correlation_60_lagged` | base_117 | 0.00011939881 | 0.00069730478 |
| 25 | `silver_silver_log_return_1d` | base_117 | 0.00011421502 | 0.00012071326 |
| 26 | `macro_fed_policy_regime` | added_macro | 9.6346265e-05 | 9.6120239e-05 |
| 27 | `gold_ohlc_upper_wick_fraction` | base_117 | 7.3945252e-05 | 3.5461315e-05 |
| 28 | `gold_rsi_14` | base_117 | 0.0004650372 | 0.00074839718 |
| 29 | `macro_breakeven_10y_change_5` | added_macro | 0.00026150033 | 0.00039849312 |
| 30 | `gold_silver_momentum_20_lagged` | base_117 | 9.4907557e-05 | 0.00010881665 |
### H20

| Rank | Feature | Group | Permutation RMSE increase | Fold variation |
|---:|---|---|---:|---:|
| 1 | `macro_real_policy_rate_change_20` | added_macro | 0.0029706584 | 0.0010532216 |
| 2 | `macro_real_yield_zscore_20` | added_macro | 0.002730164 | 0.0011961335 |
| 3 | `gold_downside_variance_share_20` | base_117 | 0.0012666764 | 0.00030634666 |
| 4 | `gold_momentum_60` | base_117 | 0.0017990714 | 0.0011696313 |
| 5 | `gold_silver_return_beta_120_lagged` | base_117 | 0.0013873994 | 0.00089372611 |
| 6 | `gold_cot_net_spec_share_percentile_156` | base_117 | 0.0030433159 | 0.0037875105 |
| 7 | `gold_cot_gold_momentum_4w_at_report` | base_117 | 0.0010809648 | 0.00056403623 |
| 8 | `gold_real_yield_change_5obs_bps` | base_117 | 0.0019153047 | 0.0021042872 |
| 9 | `silver_silver_realized_volatility_60d` | base_117 | 0.0020234566 | 0.0015539409 |
| 10 | `gold_dxy_momentum_5_lagged` | base_117 | 0.00079816279 | 0.00091892399 |
| 11 | `market_dxy_return_1d` | base_117 | 0.00054913209 | 0.00043265153 |
| 12 | `gold_cpi_level` | base_117 | 0.0026636122 | 0.0048754396 |
| 13 | `macro_policy_reversal_flag` | added_macro | 0.00035153406 | 0.00016044473 |
| 14 | `macro_real_yield_zscore_60` | added_macro | 0.0019021634 | 0.0029784393 |
| 15 | `gold_failed_high_breakout_20` | base_117 | 0.00031130175 | 0.00014287696 |
| 16 | `macro_fed_minus_cpi_change` | added_macro | 0.00028304289 | 0.00016803153 |
| 17 | `gold_realized_volatility_60` | base_117 | 0.0016382457 | 0.0026622622 |
| 18 | `gold_momentum_accel_5v20` | base_117 | 0.00024872087 | 0.00020112845 |
| 19 | `macro_real_policy_rate_zscore` | added_macro | 0.00045731787 | 0.0017695584 |
| 20 | `gold_cot_extreme_long_crowding` | base_117 | 0.00036852333 | 0.00046682026 |
| 21 | `gold_is_downside_tail_252` | base_117 | 2.0900939e-05 | 0.00082981137 |
| 22 | `silver_silver_gold_neutral_return_1d` | base_117 | 0.00020316648 | 0.00016932922 |
| 23 | `gold_sp500_down_vix_up_risk_state` | base_117 | 0.00017486108 | 0.00084716738 |
| 24 | `macro_real_yield_drawdown` | added_macro | 0.0001686028 | 0.00020511906 |
| 25 | `gold_fed_funds_change_20obs_bps` | base_117 | 0.00027223375 | 0.00031621517 |
| 26 | `macro_real_yield_x_cpi` | added_macro | 0.00015507231 | 0.00047128159 |
| 27 | `gold_rsi_14` | base_117 | 0.00025414388 | 0.00032673988 |
| 28 | `silver_silver_vix_beta_60d` | base_117 | 2.7403178e-05 | 0.0027113559 |
| 29 | `market_vix_zscore_252d` | base_117 | -0.00024056061 | 0.0016331941 |
| 30 | `macro_cpi_trend_slope_6` | added_macro | 0.0004573846 | 0.00082663943 |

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

- H5 `hmm`: ValueError: selected-feature HMM failed strict convergence for h=5, states=2; final attempts=[{'prior': 0.5, 'seed': 1735, 'monitor_delta': -0.22395542880985886, 'returned_delta': -2.4983278529252857}, {'prior': 0.5, 'seed': 1736, 'monitor_delta': -0.6205333374091424, 'returned_delta': -2.3679454291122966}, {'prior': 0.5, 'seed': 1737, 'monitor_delta': -2.028881178062875, 'returned_delta': -2.1773552616359666}, {'prior': 0.5, 'seed': 1738, 'monitor_delta': -0.5907016838900745, 'returned_delta': -2.3628594842157327}]
- H20 `hmm`: ValueError: selected-feature HMM failed strict convergence for h=20, states=2; final attempts=[{'prior': 0.5, 'seed': 1735, 'monitor_delta': -0.5360567642492242, 'returned_delta': -3.5517177366418764}, {'prior': 0.5, 'seed': 1736, 'monitor_delta': -0.562721194815822, 'returned_delta': -3.488408979435917}, {'prior': 0.5, 'seed': 1737, 'monitor_delta': -3.636665893776808, 'returned_delta': -2.2068164324155077}, {'prior': 0.5, 'seed': 1738, 'monitor_delta': -0.5246047292021103, 'returned_delta': -3.5764003297663294}]

## Tables

- `test_and_backtest_metrics.csv`: forecast and strategy metrics at 0/5/10 bps per side.
- `tournament_5bps.csv`: model leaderboard at the primary 5 bps cost.
- `monthly_backtest_returns_5bps.csv`: per-model, per-horizon calendar-month compounded returns.
- `equity_curves_5bps.csv`, `trades_5bps.csv`: daily equity and trade-level records.
- `feature_selection.csv`: complete candidate list, permutation ranking, and selected flags.
