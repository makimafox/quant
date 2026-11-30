# Gold macro feature final evaluation report

## Status and protocol

This report uses targets, features, and chronological split boundaries derived from one warehouse snapshot. The Gold timeline starts after all consumed source families have begun within the configured trailing window; earlier snapshot rows remain available to warm up rolling features. Feature selection uses training data; model epochs are selected on validation data.
The historical evaluation period has been inspected in prior experiments, so this is exploratory and not a blind confirmatory test.
Macro feature timing remains PIT_CONSERVATIVE; backtest results are descriptive and not execution evidence.

- Evaluation window: 2024-11-21 through 2026-11-19 (515 timeline rows).
- Test origins by horizon: H1 507; H5 503; H20 488.
- Source model run: `training`; selection: stable-block permutation; 4 chronological train-only ranking windows; 5 block shifts per window; top 30 per horizon.
- Model fits complete: 120/120; failed: 0.
- Backtest: sign(predicted log return), fixed horizon, ignore new signals while invested, 1x exposure, 0/5/10 bps per side; monthly returns compounded from daily equity.
- Figures and artifacts are self-contained in this report directory.

## Test metric leaders (forecast RMSE)

| Horizon | Model | Test RMSE | Test MAE | Net return at 5 bps | Sharpe | Max drawdown | Trades |
|---:|---|---:|---:|---:|---:|---:|---:|
| H1 | attention_linear_kda | 0.015170 | 0.011059 | -31.17% | -0.780 | -48.05% | 507 |
| H5 | kernel_deltanet2 | 0.031742 | 0.024002 | 50.04% | 0.846 | -22.38% | 101 |
| H20 | attention_linear_deltanet2 | 0.059482 | 0.047277 | 70.16% | 0.918 | -25.55% | 25 |

## Selected feature counts

| Horizon | Candidate features | Selected | Selected macro |
|---:|---:|---:|---:|
| H1 | 151 | 30 | 3 |
| H5 | 155 | 30 | 5 |
| H20 | 155 | 30 | 8 |

## Selected features by horizon

The CSV includes all candidates; the tables below show the 30 selected per horizon.

### H1

| Rank | Feature | Group | Permutation RMSE increase | Fold variation |
|---:|---|---|---:|---:|
| 1 | `gold_downside_variance_share_20` | base_117 | 0.00037200745 | 0.00032467372 |
| 2 | `silver_silver_momentum_60d` | base_117 | 0.00020246456 | 0.00016575975 |
| 3 | `silver_silver_vix_beta_60d` | base_117 | 0.00039293106 | 0.00046420466 |
| 4 | `silver_silver_gold_correlation_when_vix_up_60d` | base_117 | 0.00011400082 | 9.8300724e-05 |
| 5 | `gold_cpi_mom_pct` | base_117 | 0.00025475763 | 0.00027878317 |
| 6 | `silver_silver_realized_volatility_60d` | base_117 | 0.00011041662 | 0.00012583125 |
| 7 | `gold_silver_ratio_z252_lagged` | base_117 | 9.7393024e-05 | 0.00010921826 |
| 8 | `macro_cpi_direction` | added_macro | 6.2008506e-05 | 4.9554128e-05 |
| 9 | `gold_dxy_momentum_20_lagged` | base_117 | 5.8983829e-05 | 4.426818e-05 |
| 10 | `gold_drawdown_60` | base_117 | 0.00019845334 | 0.00021981098 |
| 11 | `gold_momentum_20` | base_117 | 0.00017581871 | 0.00020443397 |
| 12 | `gold_real_yield_change_1obs_bps` | base_117 | 5.0315283e-05 | 4.0590682e-05 |
| 13 | `macro_cpi_mom_acceleration` | added_macro | 0.00010705811 | 0.00016664242 |
| 14 | `silver_silver_gold_ratio_zscore_252d` | base_117 | 5.3369346e-05 | 6.0887085e-05 |
| 15 | `gold_downside_shock_z` | base_117 | 9.4754667e-05 | 8.2851214e-05 |
| 16 | `macro_cpi_3m_annualized` | added_macro | 4.7991304e-05 | 3.9236651e-05 |
| 17 | `gold_rsi_14` | base_117 | 0.00010111622 | 0.00012197162 |
| 18 | `gold_failed_high_breakout_20` | base_117 | 3.5817848e-05 | 1.6064537e-05 |
| 19 | `gold_directional_balance_20` | base_117 | 0.00010993341 | 0.00016095019 |
| 20 | `gold_volatility_ratio_5_60` | base_117 | 0.00010889422 | 0.00019184659 |
| 21 | `silver_silver_gold_correlation_120d` | base_117 | 5.231937e-05 | 8.8653529e-05 |
| 22 | `gold_realized_volatility_20` | base_117 | 2.7820004e-05 | 2.3731993e-05 |
| 23 | `gold_realized_volatility_5` | base_117 | 4.3357938e-05 | 0.00010266104 |
| 24 | `silver_silver_momentum_20d` | base_117 | 8.1567107e-05 | 0.00012964092 |
| 25 | `gold_dxy_return_1_lagged` | base_117 | 3.2340784e-05 | 2.8748084e-05 |
| 26 | `silver_silver_vix_correlation_60d` | base_117 | 7.1068105e-05 | 8.0073232e-05 |
| 27 | `silver_silver_gold_neutral_return_1d` | base_117 | 4.6344666e-05 | 0.00010214115 |
| 28 | `gold_ohlc_close_location` | base_117 | 4.4072317e-05 | 6.7100508e-05 |
| 29 | `gold_usd_real_yield_joint_headwind` | base_117 | 2.2110112e-05 | 1.5116059e-05 |
| 30 | `silver_silver_close_location_value_1d` | base_117 | 6.6004804e-05 | 0.00010236854 |
### H5

| Rank | Feature | Group | Permutation RMSE increase | Fold variation |
|---:|---|---|---:|---:|
| 1 | `gold_cpi_mom_pct` | base_117 | 0.0014952115 | 0.00015026408 |
| 2 | `gold_real_yield_change_20obs_bps` | base_117 | 0.00054593108 | 0.00032012975 |
| 3 | `silver_silver_realized_volatility_60d` | base_117 | 0.00066642002 | 0.00062076357 |
| 4 | `gold_silver_momentum_20_lagged` | base_117 | 0.00040365781 | 0.00029200555 |
| 5 | `silver_silver_momentum_20d` | base_117 | 0.00039921931 | 0.00032156378 |
| 6 | `gold_atr14_pct` | base_117 | 0.00033490556 | 0.00030580519 |
| 7 | `gold_sp500_momentum_5_lagged` | base_117 | 0.00027660543 | 0.00020429748 |
| 8 | `silver_silver_momentum_60d` | base_117 | 0.0010198258 | 0.00099340894 |
| 9 | `gold_silver_return_beta_120_lagged` | base_117 | 0.00045370805 | 0.00037519851 |
| 10 | `silver_silver_gold_correlation_120d` | base_117 | 0.00053660758 | 0.0014741216 |
| 11 | `macro_macro_regime_state` | added_macro | 0.00013515614 | 7.6824662e-05 |
| 12 | `macro_real_yield_zscore_60` | added_macro | 0.00038337214 | 0.00059048626 |
| 13 | `gold_momentum_20` | base_117 | 0.00034996381 | 0.0015840028 |
| 14 | `macro_us10y_return_5` | added_macro | 0.00028325053 | 0.00079495861 |
| 15 | `gold_ema20_distance` | base_117 | 8.3264583e-05 | 0.0012344717 |
| 16 | `silver_silver_log_return_1d` | base_117 | 0.00013054343 | 0.00011846724 |
| 17 | `gold_momentum_accel_5v20` | base_117 | 9.9044787e-05 | 4.2291382e-05 |
| 18 | `gold_realized_volatility_60` | base_117 | 0.00033938894 | 0.00048171852 |
| 19 | `silver_silver_intraday_range_shock_vs_60d` | base_117 | 0.000205551 | 0.00024707377 |
| 20 | `gold_sp500_down_vix_up_risk_state` | base_117 | 0.00010655026 | 6.8293765e-05 |
| 21 | `macro_breakeven_10y_change_5` | added_macro | 0.00027717399 | 0.00035135269 |
| 22 | `gold_ohlc_log_range` | base_117 | 0.00021829216 | 0.00023978189 |
| 23 | `gold_failed_high_breakout_20` | base_117 | 0.00016128017 | 0.00016531483 |
| 24 | `gold_rsi_14` | base_117 | 0.00050636009 | 0.00077655568 |
| 25 | `silver_silver_gold_correlation_when_vix_up_60d` | base_117 | 5.3076568e-05 | 0.0013126169 |
| 26 | `gold_ohlc_upper_wick_fraction` | base_117 | 7.5924824e-05 | 3.5683886e-05 |
| 27 | `gold_volatility_ratio_5_60` | base_117 | 0.00020027832 | 0.00032749278 |
| 28 | `gold_vix_change_5_lagged` | base_117 | 0.00010126311 | 6.6058745e-05 |
| 29 | `macro_fed_vs_bond_divergence` | added_macro | 0.00020839957 | 0.00027161143 |
| 30 | `gold_momentum_5` | base_117 | 8.0299834e-05 | 0.00038563425 |
### H20

| Rank | Feature | Group | Permutation RMSE increase | Fold variation |
|---:|---|---|---:|---:|
| 1 | `macro_real_yield_zscore_20` | added_macro | 0.0032683274 | 0.00092670043 |
| 2 | `macro_real_policy_rate_change_20` | added_macro | 0.0031622551 | 0.0011223496 |
| 3 | `gold_real_yield_change_5obs_bps` | base_117 | 0.0022252924 | 0.0024134176 |
| 4 | `gold_downside_variance_share_20` | base_117 | 0.0013010616 | 0.00043489375 |
| 5 | `gold_momentum_60` | base_117 | 0.0017730202 | 0.0010467515 |
| 6 | `gold_silver_return_beta_120_lagged` | base_117 | 0.0012010464 | 0.00085514838 |
| 7 | `gold_cot_gold_momentum_4w_at_report` | base_117 | 0.0010384813 | 0.00058675825 |
| 8 | `gold_cot_net_spec_share_percentile_156` | base_117 | 0.0030584354 | 0.0039233402 |
| 9 | `gold_dxy_momentum_5_lagged` | base_117 | 0.0011288636 | 0.0014696856 |
| 10 | `silver_silver_realized_volatility_60d` | base_117 | 0.0019676524 | 0.0015719403 |
| 11 | `macro_real_yield_zscore_60` | added_macro | 0.0018717866 | 0.0027012576 |
| 12 | `macro_policy_reversal_flag` | added_macro | 0.00035000537 | 0.00015707543 |
| 13 | `market_dxy_return_1d` | base_117 | 0.00046950069 | 0.00041827594 |
| 14 | `gold_failed_high_breakout_20` | base_117 | 0.00034857861 | 0.00018874605 |
| 15 | `macro_fed_minus_cpi_change` | added_macro | 0.00029842575 | 0.0001590814 |
| 16 | `gold_cpi_level` | base_117 | 0.0025293798 | 0.004883571 |
| 17 | `gold_realized_volatility_60` | base_117 | 0.0017282307 | 0.0028390465 |
| 18 | `gold_fed_funds_change_20obs_bps` | base_117 | 0.00037816896 | 0.0003195822 |
| 19 | `gold_momentum_accel_5v20` | base_117 | 0.00027399307 | 0.00023873994 |
| 20 | `macro_real_policy_rate_zscore` | added_macro | 0.00074694907 | 0.0020459212 |
| 21 | `silver_silver_gold_ratio_zscore_252d` | base_117 | 0.0005836253 | 0.0010433862 |
| 22 | `gold_sp500_down_vix_up_risk_state` | base_117 | 0.0001714331 | 0.00089720466 |
| 23 | `gold_cot_extreme_long_crowding` | base_117 | 0.00027053465 | 0.00033145992 |
| 24 | `silver_silver_vix_beta_60d` | base_117 | -4.2420706e-05 | 0.0028079209 |
| 25 | `macro_real_yield_drawdown` | added_macro | 0.00021279115 | 0.00025448132 |
| 26 | `gold_is_downside_tail_252` | base_117 | 2.1043755e-05 | 0.00091987353 |
| 27 | `macro_cpi_trend_slope_6` | added_macro | 0.00048364018 | 0.00082289895 |
| 28 | `market_vix_zscore_252d` | base_117 | -0.00023362691 | 0.001970338 |
| 29 | `silver_silver_gold_neutral_return_1d` | base_117 | 0.00021275271 | 0.00019333463 |
| 30 | `gold_cot_noncomm_short_share_change_4w` | base_117 | 0.00011017325 | 0.00037259244 |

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
