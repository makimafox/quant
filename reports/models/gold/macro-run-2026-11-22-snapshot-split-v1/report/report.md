# Gold macro feature final evaluation report

## Status and protocol

This report uses targets, features, and chronological split boundaries derived from one warehouse snapshot. Feature selection uses training data; model epochs are selected on validation data.
The historical evaluation period has been inspected in prior experiments, so this is exploratory and not a blind confirmatory test.
Macro feature timing remains PIT_CONSERVATIVE; backtest results are descriptive and not execution evidence.

- Evaluation window: 2024-11-17 through 2026-11-19 (519 timeline rows).
- Test origins by horizon: H1 511; H5 507; H20 492.
- Source model run: `training`; selection: stable-block permutation; 4 chronological train-only ranking windows; 5 block shifts per window; top 30 per horizon.
- Model fits complete: 120/120; failed: 0.
- Backtest: sign(predicted log return), fixed horizon, ignore new signals while invested, 1x exposure, 0/5/10 bps per side; monthly returns compounded from daily equity.
- Figures and artifacts are self-contained in this report directory.

## Test metric leaders (forecast RMSE)

| Horizon | Model | Test RMSE | Test MAE | Net return at 5 bps | Sharpe | Max drawdown | Trades |
|---:|---|---:|---:|---:|---:|---:|---:|
| H1 | hmm_delta_rule | 0.014923 | 0.010891 | -31.65% | -0.758 | -47.72% | 511 |
| H5 | kda | 0.031786 | 0.024155 | 11.89% | 0.226 | -25.48% | 102 |
| H20 | hmm_deltanet2 | 0.061363 | 0.049153 | 52.69% | 0.783 | -20.51% | 25 |

## Selected feature counts

| Horizon | Candidate features | Selected | Selected macro |
|---:|---:|---:|---:|
| H1 | 151 | 30 | 3 |
| H5 | 155 | 30 | 8 |
| H20 | 155 | 30 | 10 |

## Selected features by horizon

The CSV includes all candidates; the tables below show the 30 selected per horizon.

### H1

| Rank | Feature | Group | Permutation RMSE increase | Fold variation |
|---:|---|---|---:|---:|
| 1 | `gold_downside_variance_share_20` | base_117 | 0.00046875055 | 0.00037474486 |
| 2 | `gold_silver_return_beta_120_lagged` | base_117 | 0.00020766489 | 0.00018689445 |
| 3 | `silver_silver_close_location_value_1d` | base_117 | 8.8887313e-05 | 4.6506954e-05 |
| 4 | `gold_real_yield_change_1obs_bps` | base_117 | 7.172906e-05 | 3.4161676e-05 |
| 5 | `gold_drawdown_60` | base_117 | 0.00014326417 | 0.00014276193 |
| 6 | `gold_cpi_mom_pct` | base_117 | 0.000295295 | 0.0002801958 |
| 7 | `silver_silver_vix_correlation_60d` | base_117 | 0.00015100418 | 0.00015311871 |
| 8 | `silver_silver_vix_beta_60d` | base_117 | 0.00021288494 | 0.00029224923 |
| 9 | `silver_silver_gold_correlation_when_vix_up_60d` | base_117 | 0.00016674776 | 0.00024368205 |
| 10 | `gold_dxy_momentum_20_lagged` | base_117 | 6.3865721e-05 | 7.3116848e-05 |
| 11 | `gold_momentum_20` | base_117 | 9.714356e-05 | 0.0001069805 |
| 12 | `gold_log_return_1` | base_117 | 4.7241898e-05 | 3.4931022e-05 |
| 13 | `gold_dxy_return_1_lagged` | base_117 | 3.680281e-05 | 2.6660998e-05 |
| 14 | `macro_fed_policy_regime` | added_macro | 3.8102918e-05 | 3.0894332e-05 |
| 15 | `gold_rsi_14` | base_117 | 6.7898902e-05 | 5.5922203e-05 |
| 16 | `macro_cpi_mom_annualized` | added_macro | 8.0477391e-05 | 0.0001734505 |
| 17 | `silver_silver_gold_neutral_shock_robust_z_60d` | base_117 | 3.5211988e-05 | 2.337318e-05 |
| 18 | `gold_silver_ratio_z252_lagged` | base_117 | 7.2494229e-05 | 9.3304194e-05 |
| 19 | `gold_momentum_accel_5v20` | base_117 | 5.7004845e-05 | 5.9460394e-05 |
| 20 | `gold_directional_balance_20` | base_117 | 7.9522655e-05 | 0.00010981512 |
| 21 | `gold_ohlc_close_location` | base_117 | 9.54081e-05 | 0.00014100783 |
| 22 | `gold_volatility_ratio_5_60` | base_117 | 7.6965355e-05 | 0.00016585484 |
| 23 | `gold_realized_volatility_20` | base_117 | 2.3622433e-05 | 2.1650911e-05 |
| 24 | `gold_ema20_distance` | base_117 | 1.3294226e-05 | 0.00012821398 |
| 25 | `silver_silver_momentum_60d` | base_117 | 8.7824752e-05 | 0.00014119441 |
| 26 | `macro_cpi_3m_annualized` | added_macro | 3.1941521e-05 | 4.1105043e-05 |
| 27 | `market_gold_dxy_return_spread` | base_117 | 4.7954281e-05 | 9.1865601e-05 |
| 28 | `silver_silver_gold_ratio_zscore_252d` | base_117 | 7.3501772e-05 | 9.911778e-05 |
| 29 | `gold_downside_shock_z` | base_117 | 6.302729e-05 | 0.00011004429 |
| 30 | `gold_realized_volatility_5` | base_117 | 2.4350919e-05 | 9.0852796e-05 |
### H5

| Rank | Feature | Group | Permutation RMSE increase | Fold variation |
|---:|---|---|---:|---:|
| 1 | `gold_cpi_mom_pct` | base_117 | 0.0013360335 | 0.00056269051 |
| 2 | `silver_silver_gold_correlation_when_vix_up_60d` | base_117 | 0.0010499332 | 0.001430117 |
| 3 | `gold_cot_net_spec_share_percentile_156` | base_117 | 0.00053314133 | 0.0004747668 |
| 4 | `gold_silver_momentum_20_lagged` | base_117 | 0.00026186095 | 9.425589e-05 |
| 5 | `silver_silver_dxy_beta_60d` | base_117 | 0.000247477 | 0.00014342547 |
| 6 | `macro_fed_vs_bond_divergence` | added_macro | 0.00028297341 | 0.00019371879 |
| 7 | `macro_real_yield_zscore_60` | added_macro | 0.00046110906 | 0.0005248365 |
| 8 | `gold_vix_change_5_lagged` | base_117 | 0.00018928929 | 4.3865197e-05 |
| 9 | `gold_silver_return_beta_120_lagged` | base_117 | 0.00079657602 | 0.00096055673 |
| 10 | `macro_macro_regime_state` | added_macro | 0.00016192276 | 9.2029742e-05 |
| 11 | `gold_momentum_accel_5v20` | base_117 | 0.00019051754 | 0.00015875095 |
| 12 | `gold_downside_variance_share_20` | base_117 | 0.00086781713 | 0.0013257582 |
| 13 | `gold_momentum_20` | base_117 | 0.0004390418 | 0.0011951245 |
| 14 | `silver_silver_vix_beta_60d` | base_117 | 0.0011726581 | 0.0017847616 |
| 15 | `macro_breakeven_10y_change_5` | added_macro | 0.00029999754 | 0.00040327283 |
| 16 | `gold_rsi_14` | base_117 | 0.00046929494 | 0.00067836971 |
| 17 | `macro_policy_reversal_flag` | added_macro | 0.00011776288 | 5.8583764e-05 |
| 18 | `gold_failed_high_breakout_20` | base_117 | 0.00018582279 | 0.00016623647 |
| 19 | `gold_volatility_ratio_5_60` | base_117 | 0.00032238657 | 0.00040673044 |
| 20 | `silver_silver_momentum_20d` | base_117 | 0.00015775317 | 0.00013307201 |
| 21 | `gold_cot_gold_momentum_4w_at_report` | base_117 | 0.00036318064 | 0.00043847279 |
| 22 | `gold_ema20_distance` | base_117 | 1.2023985e-05 | 0.0010281335 |
| 23 | `gold_sp500_momentum_5_lagged` | base_117 | 0.0003070531 | 0.00046757493 |
| 24 | `macro_us10y_change_5` | added_macro | 0.00017902911 | 0.00022256765 |
| 25 | `silver_silver_gold_beta_60d` | base_117 | 8.3955416e-05 | 7.6406882e-05 |
| 26 | `gold_sp500_down_vix_up_risk_state` | base_117 | 7.7498842e-05 | 4.2682776e-05 |
| 27 | `gold_silver_return_correlation_60_lagged` | base_117 | 0.00014052605 | 0.00081709311 |
| 28 | `macro_cpi_6m_annualized` | added_macro | 0.00012021289 | 0.00017247938 |
| 29 | `macro_real_share_of_yield_move` | added_macro | 0.00013285954 | 0.0002104409 |
| 30 | `gold_real_yield_change_20obs_bps` | base_117 | 0.00013249747 | 0.00021254858 |
### H20

| Rank | Feature | Group | Permutation RMSE increase | Fold variation |
|---:|---|---|---:|---:|
| 1 | `macro_real_policy_rate_change_20` | added_macro | 0.0038032386 | 0.0019944919 |
| 2 | `gold_cot_net_spec_share_percentile_156` | base_117 | 0.0038890781 | 0.002487577 |
| 3 | `macro_real_yield_zscore_20` | added_macro | 0.0024245737 | 0.0016261422 |
| 4 | `gold_real_yield_change_5obs_bps` | base_117 | 0.0018266129 | 0.0026712185 |
| 5 | `gold_cpi_level` | base_117 | 0.0025868751 | 0.003580278 |
| 6 | `yield_shock_x_gold_volatility_20` | added_macro | 0.0010170414 | 0.0015322201 |
| 7 | `macro_cpi_trend_slope_6` | added_macro | 0.00062592268 | 0.00043079036 |
| 8 | `gold_rsi_14` | base_117 | 0.00042653262 | 0.00034559415 |
| 9 | `gold_sessions_since_rolling_peak_60` | base_117 | 0.0020235437 | 0.0022930733 |
| 10 | `gold_momentum_accel_5v20` | base_117 | 0.0014941768 | 0.0015415704 |
| 11 | `gold_momentum_60` | base_117 | 0.0012949089 | 0.0015818692 |
| 12 | `gold_downside_variance_share_20` | base_117 | 0.0010577853 | 0.0011789606 |
| 13 | `gold_cot_extreme_long_crowding` | base_117 | 0.0012649005 | 0.001710732 |
| 14 | `gold_fed_funds_change_20obs_bps` | base_117 | 0.00084179684 | 0.0012542234 |
| 15 | `gold_realized_volatility_60` | base_117 | 0.0012559655 | 0.001854485 |
| 16 | `silver_silver_realized_volatility_60d` | base_117 | 0.0010782611 | 0.0014042746 |
| 17 | `macro_us10y_zscore_20` | added_macro | 0.00065042937 | 0.0032256719 |
| 18 | `market_dxy_return_1d` | base_117 | 0.00047586566 | 0.00064392056 |
| 19 | `macro_us10y_change_20` | added_macro | 0.00052855214 | 0.0022980759 |
| 20 | `silver_silver_sp500_correlation_60d` | base_117 | 0.0020024376 | 0.0046360655 |
| 21 | `gold_silver_return_beta_120_lagged` | base_117 | 0.00034450471 | 0.0028218827 |
| 22 | `macro_real_share_of_yield_move` | added_macro | 0.00023039826 | 0.00064693599 |
| 23 | `macro_real_yield_zscore_60` | added_macro | 0.0018184932 | 0.0034196918 |
| 24 | `gold_failed_high_breakout_20` | base_117 | 0.00032261097 | 0.0006651888 |
| 25 | `silver_silver_gold_divergence_streak_days` | base_117 | 0.00027391736 | 0.00031183199 |
| 26 | `market_gold_dxy_return_spread` | base_117 | 0.00021854129 | 0.00019985816 |
| 27 | `gold_momentum_5` | base_117 | 0.00020469033 | 0.0001746356 |
| 28 | `macro_policy_reversal_flag` | added_macro | 0.00013056584 | 9.1012285e-05 |
| 29 | `macro_real_yield_x_cpi` | added_macro | 0.00046942727 | 0.00086969451 |
| 30 | `gold_ohlc_close_location` | base_117 | 0.00022664623 | 0.00025470922 |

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
