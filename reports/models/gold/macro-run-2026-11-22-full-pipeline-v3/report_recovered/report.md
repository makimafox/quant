# Gold macro feature final evaluation report

## Status and protocol

This report uses the frozen evaluation partition, with feature selection performed on training data and model epochs selected on validation data.
The evaluation block was inspected in earlier experiments, so this is a retrospective holdout report, not a blind confirmatory test.
Macro feature timing remains PIT_CONSERVATIVE; backtest results are descriptive and not execution evidence.

- Evaluation window: 2024-11-05 through 2026-11-05 (517 timeline rows).
- Test origins by horizon: H1 509; H5 505; H20 490.
- Source model run: `training`; selection: stable-block permutation; 4 chronological train-only ranking windows; 5 block shifts per window; top 30 per horizon.
- Model fits complete: 120/120; failed: 0.
- Backtest: sign(predicted log return), fixed horizon, ignore new signals while invested, 1x exposure, 0/5/10 bps per side; monthly returns compounded from daily equity.
- Figures and artifacts are self-contained in this report directory.

## Test metric leaders (forecast RMSE)

| Horizon | Model | Test RMSE | Test MAE | Net return at 5 bps | Sharpe | Max drawdown | Trades |
|---:|---|---:|---:|---:|---:|---:|---:|
| H1 | kernel_kda | 0.014896 | 0.010761 | -8.70% | -0.187 | -46.71% | 509 |
| H5 | attention_deltanet2 | 0.031375 | 0.023660 | 73.11% | 0.919 | -26.87% | 101 |
| H20 | hmm_kda | 0.061361 | 0.048167 | 28.71% | 0.484 | -22.63% | 25 |

## Selected feature counts

| Horizon | Candidate features | Selected | Selected macro |
|---:|---:|---:|---:|
| H1 | 151 | 30 | 2 |
| H5 | 155 | 30 | 8 |
| H20 | 155 | 30 | 7 |

## Selected features by horizon

The CSV includes all candidates; the tables below show the 30 selected per horizon.

### H1

| Rank | Feature | Group | Permutation RMSE increase | Fold variation |
|---:|---|---|---:|---:|
| 1 | `gold_cpi_mom_pct` | base_117 | 0.00033776139 | 0.00024181768 |
| 2 | `gold_drawdown_60` | base_117 | 0.00018510265 | 0.0001762664 |
| 3 | `gold_silver_return_beta_120_lagged` | base_117 | 0.0002214528 | 0.00018167136 |
| 4 | `silver_silver_gold_correlation_when_vix_up_60d` | base_117 | 0.00019068017 | 0.00026612837 |
| 5 | `gold_real_yield_change_1obs_bps` | base_117 | 7.3149096e-05 | 3.7482412e-05 |
| 6 | `gold_downside_shock_z` | base_117 | 9.5731926e-05 | 8.0220563e-05 |
| 7 | `gold_downside_variance_share_20` | base_117 | 0.00037791932 | 0.00038441439 |
| 8 | `silver_silver_vix_correlation_60d` | base_117 | 0.00012473003 | 0.0001595623 |
| 9 | `macro_cpi_3m_annualized` | added_macro | 4.486479e-05 | 3.6309946e-05 |
| 10 | `gold_momentum_20` | base_117 | 9.4028403e-05 | 0.00010412248 |
| 11 | `gold_momentum_accel_5v20` | base_117 | 6.503624e-05 | 5.9418435e-05 |
| 12 | `silver_silver_vix_beta_60d` | base_117 | 0.00020184382 | 0.00035239383 |
| 13 | `gold_volatility_ratio_5_60` | base_117 | 8.8940848e-05 | 0.0001637085 |
| 14 | `gold_dxy_momentum_20_lagged` | base_117 | 3.0768554e-05 | 2.3029927e-05 |
| 15 | `gold_ohlc_close_location` | base_117 | 9.8430526e-05 | 0.00012526143 |
| 16 | `gold_rsi_14` | base_117 | 5.7731274e-05 | 6.8335941e-05 |
| 17 | `silver_silver_close_location_value_1d` | base_117 | 6.2705e-05 | 7.0574005e-05 |
| 18 | `gold_dxy_return_1_lagged` | base_117 | 2.6603235e-05 | 2.2209302e-05 |
| 19 | `silver_silver_sp500_correlation_60d` | base_117 | -8.6614316e-05 | 0.00036217375 |
| 20 | `gold_realized_volatility_20` | base_117 | 1.9273462e-05 | 1.2969227e-05 |
| 21 | `gold_directional_balance_20` | base_117 | 8.0937302e-05 | 0.00011691563 |
| 22 | `gold_silver_ratio_z252_lagged` | base_117 | 6.9265123e-05 | 8.2560267e-05 |
| 23 | `gold_realized_volatility_5` | base_117 | 2.7584154e-05 | 8.6618813e-05 |
| 24 | `macro_cpi_mom_annualized` | added_macro | 6.8913397e-05 | 0.00015505203 |
| 25 | `market_vix_ratio_20d` | base_117 | 2.2099941e-05 | 2.1263873e-05 |
| 26 | `gold_usd_real_yield_joint_headwind` | base_117 | 1.9105043e-05 | 1.9844424e-05 |
| 27 | `gold_path_efficiency_20` | base_117 | 3.9810072e-05 | 5.9568664e-05 |
| 28 | `gold_ema20_distance` | base_117 | 3.2122633e-06 | 0.00014241986 |
| 29 | `gold_usd_real_yield_joint_tailwind` | base_117 | 6.0195136e-05 | 0.00012185404 |
| 30 | `silver_silver_gold_correlation_120d` | base_117 | 5.3808295e-05 | 0.00010753319 |
### H5

| Rank | Feature | Group | Permutation RMSE increase | Fold variation |
|---:|---|---|---:|---:|
| 1 | `gold_cpi_mom_pct` | base_117 | 0.0014588426 | 0.00069221022 |
| 2 | `silver_silver_gold_correlation_when_vix_up_60d` | base_117 | 0.0010404955 | 0.0014484648 |
| 3 | `gold_cot_net_spec_share_percentile_156` | base_117 | 0.00056563953 | 0.0004094314 |
| 4 | `gold_silver_momentum_20_lagged` | base_117 | 0.00025371297 | 6.793311e-05 |
| 5 | `macro_fed_vs_bond_divergence` | added_macro | 0.000273489 | 0.0001491022 |
| 6 | `macro_real_yield_zscore_60` | added_macro | 0.00046282058 | 0.00056930989 |
| 7 | `gold_momentum_accel_5v20` | base_117 | 0.00020191218 | 7.8971662e-05 |
| 8 | `gold_volatility_ratio_5_60` | base_117 | 0.00034701819 | 0.00039558131 |
| 9 | `gold_vix_change_5_lagged` | base_117 | 0.00015362024 | 8.6816324e-05 |
| 10 | `macro_macro_regime_state` | added_macro | 0.0001621837 | 0.00011477637 |
| 11 | `gold_momentum_20` | base_117 | 0.00041298628 | 0.0010526211 |
| 12 | `macro_breakeven_10y_change_5` | added_macro | 0.00024636505 | 0.00030807716 |
| 13 | `gold_downside_variance_share_20` | base_117 | 0.00074147981 | 0.001182262 |
| 14 | `gold_rsi_14` | base_117 | 0.00047380081 | 0.00059330069 |
| 15 | `silver_silver_dxy_beta_60d` | base_117 | 0.00020554783 | 0.00023257815 |
| 16 | `gold_sp500_down_vix_up_risk_state` | base_117 | 0.00011244917 | 6.5101325e-05 |
| 17 | `gold_silver_return_beta_120_lagged` | base_117 | 0.00068726959 | 0.0011064641 |
| 18 | `gold_failed_high_breakout_20` | base_117 | 0.00016015782 | 0.00012758462 |
| 19 | `silver_silver_gold_beta_60d` | base_117 | 0.0001058931 | 7.906896e-05 |
| 20 | `gold_cot_crowded_long_yield_rise` | base_117 | 0.00035100301 | 0.0004617998 |
| 21 | `silver_silver_vix_beta_60d` | base_117 | 0.0010851817 | 0.0017480937 |
| 22 | `macro_cpi_6m_annualized` | added_macro | 0.00018421835 | 0.00024233516 |
| 23 | `macro_policy_reversal_flag` | added_macro | 9.8544938e-05 | 4.5051037e-05 |
| 24 | `gold_cot_gold_momentum_4w_at_report` | base_117 | 0.00036834636 | 0.00047199142 |
| 25 | `silver_silver_momentum_20d` | base_117 | 0.00014761273 | 0.00015165226 |
| 26 | `macro_us10y_change_5` | added_macro | 0.00019627868 | 0.00024832738 |
| 27 | `silver_silver_sp500_correlation_60d` | base_117 | -0.000115241 | 0.0018464783 |
| 28 | `gold_sp500_momentum_5_lagged` | base_117 | 0.00027636933 | 0.00045407002 |
| 29 | `macro_real_share_of_yield_move` | added_macro | 0.0001323543 | 0.00017269318 |
| 30 | `gold_ema20_distance` | base_117 | 4.1391454e-05 | 0.00083210796 |
### H20

| Rank | Feature | Group | Permutation RMSE increase | Fold variation |
|---:|---|---|---:|---:|
| 1 | `macro_real_policy_rate_change_20` | added_macro | 0.0040839939 | 0.001797493 |
| 2 | `gold_cot_net_spec_share_percentile_156` | base_117 | 0.0036892901 | 0.0026015022 |
| 3 | `gold_momentum_accel_5v20` | base_117 | 0.0016020423 | 0.00075683319 |
| 4 | `macro_real_yield_zscore_20` | added_macro | 0.0023184649 | 0.0016308768 |
| 5 | `gold_momentum_60` | base_117 | 0.0013552025 | 0.0011130973 |
| 6 | `silver_silver_realized_volatility_60d` | base_117 | 0.0012107995 | 0.001043565 |
| 7 | `gold_downside_variance_share_20` | base_117 | 0.0011041533 | 0.0010952888 |
| 8 | `gold_rsi_14` | base_117 | 0.00043962667 | 0.00031413492 |
| 9 | `gold_cpi_level` | base_117 | 0.001997816 | 0.0032487227 |
| 10 | `gold_cot_gold_momentum_4w_at_report` | base_117 | 0.00043864038 | 0.00030703903 |
| 11 | `gold_real_yield_change_5obs_bps` | base_117 | 0.0014374572 | 0.0020353096 |
| 12 | `macro_fed_minus_cpi_change` | added_macro | 0.0004630735 | 0.00046961676 |
| 13 | `macro_cpi_trend_slope_6` | added_macro | 0.00058798662 | 0.00041376537 |
| 14 | `gold_cot_extreme_long_crowding` | base_117 | 0.001309774 | 0.0017378339 |
| 15 | `macro_us10y_zscore_20` | added_macro | 0.00090290087 | 0.0033194011 |
| 16 | `gold_realized_volatility_60` | base_117 | 0.0010696529 | 0.0017161621 |
| 17 | `gold_sessions_since_rolling_peak_60` | base_117 | 0.0017604638 | 0.0024831413 |
| 18 | `gold_fed_funds_change_20obs_bps` | base_117 | 0.00051755585 | 0.00084309274 |
| 19 | `macro_us10y_change_20` | added_macro | 0.00035393422 | 0.002013619 |
| 20 | `market_gold_dxy_return_spread` | base_117 | 0.00023502937 | 0.00016526968 |
| 21 | `market_dxy_return_1d` | base_117 | 0.00045533916 | 0.00072829939 |
| 22 | `gold_ohlc_close_location` | base_117 | 0.00024022487 | 0.0002435715 |
| 23 | `silver_silver_gold_neutral_return_1d` | base_117 | 0.00029417921 | 0.00041735818 |
| 24 | `gold_cot_open_interest_change_4w_pct` | base_117 | 0.0005933117 | 0.00093408901 |
| 25 | `gold_failed_high_breakout_20` | base_117 | 0.00027501771 | 0.00076082865 |
| 26 | `silver_silver_gold_divergence_streak_days` | base_117 | 0.00028502593 | 0.00032970916 |
| 27 | `gold_sp500_down_vix_up_risk_state` | base_117 | 0.00037969204 | 0.00088629086 |
| 28 | `macro_policy_reversal_flag` | added_macro | 0.00010474964 | 7.8468207e-05 |
| 29 | `market_vix_zscore_252d` | base_117 | -9.0652284e-05 | 0.0016101387 |
| 30 | `gold_momentum_5` | base_117 | 0.00017589154 | 0.00021956647 |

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

Monthly returns and daily equity curves are provided for every completed model at 5 bps per side. The first and last calendar months are partial because the frozen evaluation window starts and ends mid-month. Figures show the eight lowest test-RMSE models per horizon; ranking on this test block is descriptive and must not be used for further model selection.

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
