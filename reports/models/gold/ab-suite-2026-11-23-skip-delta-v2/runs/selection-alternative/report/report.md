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
| H1 | kernel_ridge | 0.015163 | 0.015163 | +0.0% | 0.010977 | -29.72% | -0.691 | -36.52% | 509 |
| H5 | autogluon_gbm | 0.032508 | 0.032508 | +0.0% | 0.024709 | 22.95% | 0.320 | -36.18% | 101 |
| H20 | autogluon_gbm | 0.062516 | 0.062516 | +0.0% | 0.050270 | 52.37% | 0.683 | -29.19% | 25 |

## Selected feature counts

| Horizon | Candidate features | Selected | Selected macro |
|---:|---:|---:|---:|
| H1 | 123 | 30 | 4 |
| H5 | 127 | 30 | 8 |
| H20 | 126 | 30 | 9 |

## Selected features by horizon

The CSV includes all candidates; the tables below show the 30 selected per horizon.

### H1

| Rank | Feature | Group | Permutation RMSE increase | Fold variation |
|---:|---|---|---:|---:|
| 1 | `gold_cpi_mom_pct` | base_117 | 0.00043068867 | 9.7540671e-05 |
| 2 | `gold_downside_variance_share_20` | base_117 | 0.00037006786 | 0.00016500098 |
| 3 | `gold_rsi_14` | base_117 | 0.000304385 | 3.3587579e-05 |
| 4 | `silver_silver_gold_correlation_120d` | base_117 | 0.0002093059 | 3.7044738e-05 |
| 5 | `silver_silver_vix_beta_60d` | base_117 | 0.00019907761 | 8.1163893e-05 |
| 6 | `gold_ohlc_close_location` | base_117 | 0.00013490128 | 3.3232024e-05 |
| 7 | `gold_directional_balance_20` | base_117 | 0.00013423228 | 2.8457607e-05 |
| 8 | `gold_cot_gold_momentum_4w_at_report` | base_117 | 0.00012736124 | 5.0421262e-05 |
| 9 | `silver_silver_gold_correlation_60d` | base_117 | 0.00012007937 | 3.5126053e-05 |
| 10 | `gold_usd_real_yield_joint_headwind` | base_117 | 0.00011338694 | 4.6216367e-05 |
| 11 | `gold_sp500_momentum_5_lagged` | base_117 | 9.5159459e-05 | 4.3902486e-05 |
| 12 | `gold_downside_shock_z` | base_117 | 9.0853316e-05 | 5.3850757e-05 |
| 13 | `silver_silver_close_location_value_1d` | base_117 | 8.2523064e-05 | 4.2182038e-05 |
| 14 | `gold_fed_funds_change_20obs_bps` | base_117 | 8.0191858e-05 | 1.8921747e-05 |
| 15 | `gold_failed_high_breakout_20` | base_117 | 6.7717305e-05 | 3.3502163e-05 |
| 16 | `gold_momentum_accel_5v20` | base_117 | 6.7262003e-05 | 3.2992986e-05 |
| 17 | `macro_cpi_mom_acceleration` | added_macro | 6.6131127e-05 | 7.1508294e-05 |
| 18 | `gold_resilience_during_joint_headwind` | base_117 | 5.9308865e-05 | 8.563306e-05 |
| 19 | `gold_dxy_momentum_20_lagged` | base_117 | 5.6461298e-05 | 3.9401195e-05 |
| 20 | `gold_sp500_momentum_20_lagged` | base_117 | 5.5898219e-05 | 1.5853709e-05 |
| 21 | `macro_real_yield_zscore_60` | added_macro | 4.5912488e-05 | 1.0517762e-05 |
| 22 | `silver_silver_realized_volatility_60d` | base_117 | 4.0897842e-05 | 6.692191e-06 |
| 23 | `yield_shock_x_gold_volatility_1` | added_macro | 3.889225e-05 | 7.8067202e-05 |
| 24 | `gold_dxy_momentum_5_lagged` | base_117 | 3.6622386e-05 | 7.9579897e-05 |
| 25 | `gold_realized_volatility_60` | base_117 | 3.3045734e-05 | 9.0667627e-06 |
| 26 | `silver_silver_gold_divergence_streak_days` | base_117 | 3.2645912e-05 | 3.4865092e-05 |
| 27 | `macro_real_yield_regime` | added_macro | 2.77558e-05 | 6.6944219e-05 |
| 28 | `market_vix_ratio_20d` | base_117 | 2.7671912e-05 | 3.581069e-05 |
| 29 | `gold_sp500_down_vix_up_risk_state` | base_117 | 2.7617303e-05 | 1.8854289e-05 |
| 30 | `gold_path_efficiency_20` | base_117 | 2.6633917e-05 | 3.7034869e-05 |
### H5

| Rank | Feature | Group | Permutation RMSE increase | Fold variation |
|---:|---|---|---:|---:|
| 1 | `gold_downside_variance_share_20` | base_117 | 0.0025462008 | 0.00067941804 |
| 2 | `gold_momentum_20` | base_117 | 0.0022907764 | 0.00054145251 |
| 3 | `silver_silver_gold_correlation_120d` | base_117 | 0.0020738064 | 0.00024978723 |
| 4 | `gold_cpi_mom_pct` | base_117 | 0.0012359174 | 0.00017490205 |
| 5 | `macro_real_yield_zscore_60` | added_macro | 0.0011681416 | 8.8674923e-05 |
| 6 | `gold_real_yield_change_20obs_bps` | base_117 | 0.0010823267 | 0.0001564321 |
| 7 | `gold_fed_funds_change_20obs_bps` | base_117 | 0.0010450267 | 2.4830245e-05 |
| 8 | `macro_us10y_level` | added_macro | 0.0010119731 | 0.00016353688 |
| 9 | `gold_momentum_60` | base_117 | 0.00087832634 | 0.00043513943 |
| 10 | `gold_sp500_momentum_20_lagged` | base_117 | 0.00083996374 | 3.7894431e-05 |
| 11 | `gold_cot_gold_momentum_4w_at_report` | base_117 | 0.00081542703 | 0.00029156698 |
| 12 | `macro_real_yield_rolling_std_5` | added_macro | 0.00078829647 | 0.00023183897 |
| 13 | `macro_us10y_return_5` | added_macro | 0.0007321751 | 0.00012092532 |
| 14 | `silver_silver_realized_volatility_60d` | base_117 | 0.00063085975 | 5.3728761e-05 |
| 15 | `gold_momentum_accel_5v20` | base_117 | 0.00059174723 | 0.00030441385 |
| 16 | `macro_breakeven_10y_change_5` | added_macro | 0.00053073159 | 0.0001211415 |
| 17 | `silver_silver_gold_correlation_60d` | base_117 | 0.00051232316 | 0.00017861699 |
| 18 | `macro_cpi_6m_annualized` | added_macro | 0.00047484296 | 0.00019784907 |
| 19 | `silver_silver_momentum_60d` | base_117 | 0.00047114212 | 0.00028236026 |
| 20 | `silver_silver_vix_beta_60d` | base_117 | 0.00043133945 | 0.00020249898 |
| 21 | `gold_rsi_14` | base_117 | 0.00040604178 | 0.00016174528 |
| 22 | `gold_real_yield_change_1obs_bps` | base_117 | 0.00040562498 | 6.085775e-05 |
| 23 | `gold_real_yield_10y_pct` | base_117 | 0.00035749091 | 3.60415e-05 |
| 24 | `gold_drawdown_60` | base_117 | 0.0003063739 | 0.00016787467 |
| 25 | `macro_real_yield_drawdown` | added_macro | 0.00030316173 | 6.6656082e-05 |
| 26 | `macro_real_yield_regime` | added_macro | 0.00028927559 | 0.00023297786 |
| 27 | `gold_resilience_during_joint_headwind` | base_117 | 0.00027563749 | 9.4140245e-05 |
| 28 | `silver_silver_momentum_20d` | base_117 | 0.00026782297 | 0.00024360462 |
| 29 | `gold_sp500_momentum_5_lagged` | base_117 | 0.00024924224 | 9.1106197e-05 |
| 30 | `gold_dxy_momentum_20_lagged` | base_117 | 0.00024428994 | 0.00014040304 |
### H20

| Rank | Feature | Group | Permutation RMSE increase | Fold variation |
|---:|---|---|---:|---:|
| 1 | `macro_real_yield_zscore_60` | added_macro | 0.0060556216 | 0.00078323194 |
| 2 | `macro_us10y_level` | added_macro | 0.0048466935 | 0.0003464283 |
| 3 | `macro_us10y_zscore_20` | added_macro | 0.0046363102 | 0.00038167243 |
| 4 | `macro_yield_policy_ratio` | added_macro | 0.0040967089 | 0.00041078396 |
| 5 | `macro_us10y_change_20` | added_macro | 0.003450934 | 0.00051961144 |
| 6 | `silver_silver_sp500_correlation_60d` | base_117 | 0.0029384425 | 0.00068730221 |
| 7 | `gold_downside_variance_share_20` | base_117 | 0.0027410425 | 0.00057024747 |
| 8 | `gold_real_yield_change_20obs_bps` | base_117 | 0.0026199275 | 0.00065085511 |
| 9 | `gold_fed_funds_rate_pct` | base_117 | 0.0025993371 | 0.00049666825 |
| 10 | `silver_silver_vix_beta_60d` | base_117 | 0.0021621631 | 0.00030626752 |
| 11 | `gold_real_yield_change_5obs_bps` | base_117 | 0.0021313732 | 0.0008768021 |
| 12 | `gold_sp500_momentum_5_lagged` | base_117 | 0.0020757007 | 0.00038921963 |
| 13 | `gold_dxy_momentum_5_lagged` | base_117 | 0.0018171334 | 0.00044499257 |
| 14 | `gold_realized_volatility_60` | base_117 | 0.001681587 | 0.00025322716 |
| 15 | `macro_breakeven_10y` | added_macro | 0.0015933176 | 0.00027366888 |
| 16 | `gold_cot_gold_momentum_4w_at_report` | base_117 | 0.0015140002 | 0.00021031177 |
| 17 | `silver_silver_realized_volatility_60d` | base_117 | 0.001315588 | 0.00022721697 |
| 18 | `gold_real_yield_10y_pct` | base_117 | 0.0012986114 | 0.00035724493 |
| 19 | `gold_momentum_20` | base_117 | 0.0011228096 | 0.00058753334 |
| 20 | `gold_realized_volatility_5` | base_117 | 0.0010365345 | 0.00020389913 |
| 21 | `macro_real_yield_drawdown` | added_macro | 0.00093570447 | 0.00011265936 |
| 22 | `macro_us10y_rolling_std_20` | added_macro | 0.00091585737 | 0.00018145938 |
| 23 | `market_dxy_return_1d` | base_117 | 0.00079571577 | 0.00026257141 |
| 24 | `gold_ema20_distance` | base_117 | 0.00075703726 | 0.00026051132 |
| 25 | `silver_silver_gold_correlation_60d` | base_117 | 0.00072159942 | 0.00023646393 |
| 26 | `silver_silver_dxy_beta_60d` | base_117 | 0.00056784716 | 0.00018278333 |
| 27 | `macro_cpi_mom_acceleration` | added_macro | 0.00052935076 | 6.3349658e-05 |
| 28 | `gold_usd_real_yield_joint_headwind` | base_117 | 0.00052034473 | 0.00035740335 |
| 29 | `gold_drawdown_60` | base_117 | 0.00049808511 | 9.6156383e-05 |
| 30 | `gold_sp500_momentum_20_lagged` | base_117 | 0.00047381409 | 0.00013544924 |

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
