# Gold macro feature final evaluation report

## Status and protocol

This report uses targets, features, and chronological split boundaries derived from one warehouse snapshot. The Gold timeline uses the configured trailing window; earlier snapshot rows remain available to warm up rolling features. Feature selection uses training data; model epochs are selected on validation data.
The historical evaluation period has been inspected in prior experiments, so this is exploratory and not a blind confirmatory test.
Macro feature timing remains PIT_CONSERVATIVE; backtest results are descriptive and not execution evidence.

- Evaluation window: 2024-11-19 through 2026-11-19 (517 timeline rows).
- Test origins by horizon: H1 509; H5 505; H20 490.
- Source model run: `training`; selection: stable-block permutation; 4 chronological train-only ranking windows; 5 block shifts per window; top 30 per horizon.
- Model fits complete: 120/120; failed: 0.
- Backtest: sign(predicted log return), fixed horizon, ignore new signals while invested, 1x exposure, 0/5/10 bps per side; monthly returns compounded from daily equity.
- Figures and artifacts are self-contained in this report directory.

## Test metric leaders (forecast RMSE)

| Horizon | Model | Test RMSE | Test MAE | Net return at 5 bps | Sharpe | Max drawdown | Trades |
|---:|---|---:|---:|---:|---:|---:|---:|
| H1 | attention_kernel_deltanet2 | 0.015124 | 0.010977 | 32.23% | 0.587 | -29.46% | 509 |
| H5 | attention_linear_deltanet2 | 0.031801 | 0.024170 | 59.76% | 0.940 | -24.38% | 101 |
| H20 | attention_linear_deltanet2 | 0.060299 | 0.048168 | -2.71% | -0.039 | -54.78% | 25 |

## Selected feature counts

| Horizon | Candidate features | Selected | Selected macro |
|---:|---:|---:|---:|
| H1 | 151 | 30 | 4 |
| H5 | 155 | 30 | 7 |
| H20 | 155 | 30 | 9 |

## Selected features by horizon

The CSV includes all candidates; the tables below show the 30 selected per horizon.

### H1

| Rank | Feature | Group | Permutation RMSE increase | Fold variation |
|---:|---|---|---:|---:|
| 1 | `gold_downside_variance_share_20` | base_117 | 0.00048775409 | 0.0003685269 |
| 2 | `gold_rsi_14` | base_117 | 9.9707429e-05 | 4.0605049e-05 |
| 3 | `gold_silver_return_beta_120_lagged` | base_117 | 0.00023150799 | 0.00026640262 |
| 4 | `gold_momentum_20` | base_117 | 0.00012033933 | 0.00012460166 |
| 5 | `gold_dxy_momentum_20_lagged` | base_117 | 8.1244692e-05 | 9.019616e-05 |
| 6 | `gold_real_yield_change_1obs_bps` | base_117 | 5.9024754e-05 | 2.9287671e-05 |
| 7 | `macro_cpi_direction` | added_macro | 7.5629441e-05 | 6.3963556e-05 |
| 8 | `gold_directional_balance_20` | base_117 | 9.638893e-05 | 0.00012399531 |
| 9 | `silver_silver_vix_beta_60d` | base_117 | 0.0002214874 | 0.00022540429 |
| 10 | `silver_silver_vix_correlation_60d` | base_117 | 0.00016019135 | 0.00015116785 |
| 11 | `silver_silver_momentum_60d` | base_117 | 0.00014183498 | 0.00013992343 |
| 12 | `silver_silver_gold_correlation_when_vix_up_60d` | base_117 | 0.00012607537 | 0.00016802646 |
| 13 | `silver_silver_realized_volatility_60d` | base_117 | 0.00010095646 | 0.00013622713 |
| 14 | `macro_cpi_mom_annualized` | added_macro | 0.0001002779 | 0.00017987561 |
| 15 | `gold_realized_volatility_20` | base_117 | 4.3469751e-05 | 5.6467663e-05 |
| 16 | `gold_downside_shock_z` | base_117 | 7.7620694e-05 | 0.00010405756 |
| 17 | `gold_volatility_ratio_5_60` | base_117 | 0.00010092815 | 0.00018629433 |
| 18 | `gold_silver_ratio_z252_lagged` | base_117 | 8.2874431e-05 | 9.4929046e-05 |
| 19 | `gold_realized_volatility_5` | base_117 | 4.2799601e-05 | 0.00010288759 |
| 20 | `macro_cpi_mom_acceleration` | added_macro | 0.00011596202 | 0.00020641559 |
| 21 | `silver_silver_gold_ratio_zscore_252d` | base_117 | 6.0203332e-05 | 8.0135657e-05 |
| 22 | `silver_silver_gold_neutral_shock_robust_z_60d` | base_117 | 3.2791418e-05 | 2.7167348e-05 |
| 23 | `silver_silver_gold_neutral_return_1d` | base_117 | 4.6879655e-05 | 0.00012606045 |
| 24 | `silver_silver_close_location_value_1d` | base_117 | 6.9431435e-05 | 9.5138403e-05 |
| 25 | `gold_usd_real_yield_joint_headwind` | base_117 | 2.2218699e-05 | 6.2465604e-06 |
| 26 | `silver_silver_gold_correlation_20d` | base_117 | 2.6662462e-05 | 3.189391e-05 |
| 27 | `gold_cpi_mom_pct` | base_117 | 0.0001914667 | 0.00035123493 |
| 28 | `macro_cpi_3m_annualized` | added_macro | 2.9677014e-05 | 5.2255006e-05 |
| 29 | `gold_failed_high_breakout_20` | base_117 | 2.6272773e-05 | 3.8776567e-05 |
| 30 | `gold_cot_position_price_divergence_4w` | base_117 | 3.7766505e-05 | 6.1880853e-05 |
### H5

| Rank | Feature | Group | Permutation RMSE increase | Fold variation |
|---:|---|---|---:|---:|
| 1 | `gold_cpi_mom_pct` | base_117 | 0.0010447853 | 0.00022851567 |
| 2 | `gold_silver_return_beta_120_lagged` | base_117 | 0.0009764881 | 0.00079303577 |
| 3 | `gold_cot_net_spec_share_percentile_156` | base_117 | 0.00055491701 | 0.00062439697 |
| 4 | `macro_fed_vs_bond_divergence` | added_macro | 0.00027951716 | 0.00016232176 |
| 5 | `gold_silver_momentum_20_lagged` | base_117 | 0.00026825378 | 0.00019578777 |
| 6 | `gold_momentum_accel_5v20` | base_117 | 0.0002098255 | 3.8297396e-05 |
| 7 | `silver_silver_dxy_beta_60d` | base_117 | 0.0001942491 | 9.506377e-05 |
| 8 | `gold_real_yield_change_20obs_bps` | base_117 | 0.00055873422 | 0.00045444535 |
| 9 | `macro_real_yield_zscore_60` | added_macro | 0.00039193681 | 0.00047764677 |
| 10 | `macro_macro_regime_state` | added_macro | 0.00016271918 | 0.00010006917 |
| 11 | `silver_silver_momentum_20d` | base_117 | 0.0001797123 | 0.00014963431 |
| 12 | `gold_downside_variance_share_20` | base_117 | 0.0010669678 | 0.0014510469 |
| 13 | `silver_silver_vix_beta_60d` | base_117 | 0.0011496532 | 0.0012010454 |
| 14 | `gold_momentum_20` | base_117 | 0.00036903058 | 0.0013421156 |
| 15 | `macro_policy_reversal_flag` | added_macro | 0.00014699039 | 9.6493459e-05 |
| 16 | `silver_silver_gold_correlation_when_vix_up_60d` | base_117 | 0.00075290799 | 0.0013321383 |
| 17 | `gold_vix_change_5_lagged` | base_117 | 0.00012806603 | 6.9091191e-05 |
| 18 | `gold_failed_high_breakout_20` | base_117 | 0.00014750102 | 0.00013851442 |
| 19 | `gold_rsi_14` | base_117 | 0.00042322063 | 0.00057387493 |
| 20 | `gold_sp500_down_vix_up_risk_state` | base_117 | 0.00010113714 | 8.4955622e-05 |
| 21 | `silver_silver_vix_correlation_60d` | base_117 | 0.00060388503 | 0.001070349 |
| 22 | `silver_silver_realized_volatility_60d` | base_117 | 0.00035863709 | 0.00054603786 |
| 23 | `macro_breakeven_10y_change_5` | added_macro | 0.00031347084 | 0.00047215595 |
| 24 | `gold_sp500_momentum_5_lagged` | base_117 | 0.00027742921 | 0.00037387325 |
| 25 | `gold_sp500_momentum_20_lagged` | base_117 | 0.00022065705 | 0.00043234867 |
| 26 | `gold_atr14_pct` | base_117 | 0.00011765916 | 0.000102335 |
| 27 | `macro_us10y_change_5` | added_macro | 0.00016043041 | 0.00018655068 |
| 28 | `gold_cot_crowded_long_yield_rise` | base_117 | 0.00023277399 | 0.00040959967 |
| 29 | `macro_real_yield_x_cpi` | added_macro | 0.0001004642 | 0.00013276706 |
| 30 | `gold_silver_return_correlation_60_lagged` | base_117 | 4.456271e-05 | 0.00073651253 |
### H20

| Rank | Feature | Group | Permutation RMSE increase | Fold variation |
|---:|---|---|---:|---:|
| 1 | `macro_real_policy_rate_change_20` | added_macro | 0.0032747049 | 0.0015278672 |
| 2 | `gold_cot_net_spec_share_percentile_156` | base_117 | 0.0038721371 | 0.002849141 |
| 3 | `macro_real_yield_zscore_20` | added_macro | 0.0023283686 | 0.0012333062 |
| 4 | `gold_silver_return_beta_120_lagged` | base_117 | 0.0018257124 | 0.0015658336 |
| 5 | `gold_downside_variance_share_20` | base_117 | 0.0013126627 | 0.0006865936 |
| 6 | `gold_real_yield_change_5obs_bps` | base_117 | 0.0019731227 | 0.0028043883 |
| 7 | `macro_real_yield_zscore_60` | added_macro | 0.0017500703 | 0.0028340678 |
| 8 | `gold_momentum_60` | base_117 | 0.0017002955 | 0.0018411611 |
| 9 | `gold_directional_balance_20` | base_117 | 0.00048026013 | 0.0004026881 |
| 10 | `macro_cpi_trend_slope_6` | added_macro | 0.00066983873 | 0.00064941996 |
| 11 | `macro_policy_reversal_flag` | added_macro | 0.00031818977 | 0.00023199668 |
| 12 | `gold_realized_volatility_5` | base_117 | 0.00044725973 | 0.00047559949 |
| 13 | `gold_dxy_momentum_5_lagged` | base_117 | 0.00061464589 | 0.00090349267 |
| 14 | `gold_cot_extreme_long_crowding` | base_117 | 0.00090678919 | 0.0013489147 |
| 15 | `gold_fed_funds_change_20obs_bps` | base_117 | 0.00078515065 | 0.0010394458 |
| 16 | `gold_failed_high_breakout_20` | base_117 | 0.00027519698 | 0.00024322639 |
| 17 | `silver_silver_sp500_correlation_60d` | base_117 | 0.001884594 | 0.003647778 |
| 18 | `gold_rsi_14` | base_117 | 0.00036547148 | 0.00038862392 |
| 19 | `gold_cpi_level` | base_117 | 0.0026473379 | 0.0041919007 |
| 20 | `yield_shock_x_gold_volatility_20` | added_macro | 0.0010470641 | 0.0016208185 |
| 21 | `gold_sessions_since_rolling_peak_60` | base_117 | 0.001269081 | 0.0021017175 |
| 22 | `macro_us10y_zscore_20` | added_macro | 0.00037883532 | 0.0029849869 |
| 23 | `market_dxy_return_1d` | base_117 | 0.00028821793 | 0.00025306286 |
| 24 | `gold_cot_gold_momentum_4w_at_report` | base_117 | 0.0004346644 | 0.00055999515 |
| 25 | `macro_fed_minus_cpi_change` | added_macro | 0.00026088306 | 0.00027975475 |
| 26 | `silver_silver_realized_volatility_60d` | base_117 | 0.00085965402 | 0.0014653953 |
| 27 | `silver_silver_gold_divergence_streak_days` | base_117 | 0.00024835808 | 0.00029094977 |
| 28 | `gold_realized_volatility_60` | base_117 | 0.00096793045 | 0.0019055431 |
| 29 | `gold_cot_open_interest_change_4w_pct` | base_117 | 0.00039907266 | 0.00061146813 |
| 30 | `macro_us10y_change_20` | added_macro | 0.00070954903 | 0.0022229539 |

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
