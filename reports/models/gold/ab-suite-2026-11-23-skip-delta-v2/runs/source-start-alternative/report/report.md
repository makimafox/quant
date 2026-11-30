# Gold macro feature final evaluation report

## Status and protocol

This report uses targets, features, and chronological split boundaries derived from one warehouse snapshot. Source-start policy is `gold`; earlier snapshot rows remain available to warm up rolling features. Validation and evaluation calendar boundaries are anchored to the full Gold window so policy variants compare the same held-out dates. Feature selection uses training data; model epochs are selected on validation data.
The historical evaluation period has been inspected in prior experiments, so this is exploratory and not a blind confirmatory test.
Macro feature timing remains PIT_CONSERVATIVE; backtest results are descriptive and not execution evidence.

- Evaluation window: 2024-11-19 through 2026-11-19 (517 timeline rows).
- Market as-of maximum age: 3 calendar days; 0 means exact-date alignment only.
- Online residual policy: `none`; base forecasts are frozen for paired comparison.
- Residual update ledger: [online_update_events.csv](online_update_events.csv); final adapter weights: [online_residual_weights.json](online_residual_weights.json).
- Online residual update events: 0.
- Test origins by horizon: H1 509; H5 505; H20 490.
- Warm-up eligibility: candidates with more than 5% missing in training are removed before permutation; the initial training samples are trimmed until the 8-observation windows of remaining candidates are complete. Other missing values use training-only medians.
- H1: warm-up starts 2017-03-26; removed 80 initial train samples; excluded 17 base and 12 macro candidates.
- H5: warm-up starts 2017-03-26; removed 80 initial train samples; excluded 17 base and 12 macro candidates.
- H20: warm-up starts 2017-03-26; removed 80 initial train samples; excluded 17 base and 13 macro candidates.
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
| H1 | autogluon_gbm | 0.015164 | 0.015164 | +0.0% | 0.010961 | -13.31% | -0.216 | -49.28% | 509 |
| H5 | autogluon_gbm | 0.032362 | 0.032362 | +0.0% | 0.024691 | 44.98% | 0.635 | -21.68% | 101 |
| H20 | online_rls | 0.058047 | 0.058047 | +0.0% | 0.047932 | 106.12% | 1.198 | -20.34% | 25 |

## Selected feature counts

| Horizon | Candidate features | Selected | Selected macro |
|---:|---:|---:|---:|
| H1 | 122 | 30 | 5 |
| H5 | 126 | 30 | 6 |
| H20 | 125 | 30 | 5 |

## Selected features by horizon

The CSV includes all candidates; the tables below show the 30 selected per horizon.

### H1

| Rank | Feature | Group | Permutation RMSE increase | Fold variation |
|---:|---|---|---:|---:|
| 1 | `gold_downside_variance_share_20` | base_117 | 0.00026640618 | 0.00016699927 |
| 2 | `silver_silver_momentum_60d` | base_117 | 0.00024834191 | 0.00012195724 |
| 3 | `silver_silver_close_location_value_1d` | base_117 | 0.00017130199 | 0.00011146139 |
| 4 | `gold_usd_real_yield_joint_headwind` | base_117 | 8.8411504e-05 | 4.4831922e-05 |
| 5 | `silver_silver_vix_beta_60d` | base_117 | 0.00033733263 | 0.00024681914 |
| 6 | `silver_silver_gold_correlation_60d` | base_117 | 0.00028429315 | 0.00031611156 |
| 7 | `gold_failed_high_breakout_20` | base_117 | 5.9572446e-05 | 2.2555652e-05 |
| 8 | `gold_directional_balance_20` | base_117 | 0.0001159898 | 9.9207049e-05 |
| 9 | `gold_downside_shock_z` | base_117 | 0.00015377047 | 0.00010530361 |
| 10 | `gold_rsi_14` | base_117 | 0.00012246804 | 0.00011134212 |
| 11 | `gold_dxy_momentum_20_lagged` | base_117 | 5.7718495e-05 | 4.3673435e-05 |
| 12 | `macro_real_yield_regime` | added_macro | 6.8453878e-05 | 7.4597964e-05 |
| 13 | `gold_sp500_momentum_5_lagged` | base_117 | 7.3762579e-05 | 7.7720839e-05 |
| 14 | `silver_silver_gold_correlation_120d` | base_117 | 4.6695334e-05 | 2.7199055e-05 |
| 15 | `market_vix_ratio_20d` | base_117 | 6.1388444e-05 | 5.7822422e-05 |
| 16 | `gold_momentum_60` | base_117 | 5.9637415e-05 | 7.0578058e-05 |
| 17 | `gold_momentum_20` | base_117 | 0.00019771009 | 0.00032360496 |
| 18 | `macro_cpi_6m_annualized` | added_macro | 3.2863935e-05 | 5.5754746e-06 |
| 19 | `macro_cpi_mom_annualized` | added_macro | 9.3799158e-05 | 0.00018836175 |
| 20 | `gold_ohlc_close_location` | base_117 | 6.5039193e-05 | 0.000106458 |
| 21 | `gold_volatility_ratio_5_60` | base_117 | 4.4138912e-05 | 5.7131572e-05 |
| 22 | `silver_silver_volatility_state_20d_60d` | base_117 | 4.0210575e-05 | 5.1609672e-05 |
| 23 | `gold_sessions_since_rolling_peak_60` | base_117 | 2.9062512e-05 | 3.0367316e-05 |
| 24 | `silver_silver_relative_strength_vs_gold_5d` | base_117 | 4.0016927e-05 | 8.9037718e-05 |
| 25 | `gold_path_efficiency_20` | base_117 | 4.1826923e-05 | 7.5855971e-05 |
| 26 | `silver_silver_momentum_20d` | base_117 | 6.119889e-05 | 0.00010915367 |
| 27 | `macro_cpi_3m_annualized` | added_macro | 3.1472216e-05 | 4.9923629e-05 |
| 28 | `gold_ema20_distance` | base_117 | 0.00011045593 | 0.00017416399 |
| 29 | `gold_silver_momentum_20_lagged` | base_117 | 3.2817842e-05 | 4.4577646e-05 |
| 30 | `macro_us10y_level` | added_macro | 2.2845118e-05 | 1.9931671e-05 |
### H5

| Rank | Feature | Group | Permutation RMSE increase | Fold variation |
|---:|---|---|---:|---:|
| 1 | `silver_silver_momentum_60d` | base_117 | 0.0013281633 | 0.0012520784 |
| 2 | `silver_silver_gold_correlation_60d` | base_117 | 0.0010759949 | 0.0012829915 |
| 3 | `silver_silver_momentum_20d` | base_117 | 0.00064635134 | 0.00041613777 |
| 4 | `macro_real_yield_zscore_60` | added_macro | 0.00075974795 | 0.00070462866 |
| 5 | `gold_momentum_60` | base_117 | 0.00035219593 | 0.00039144325 |
| 6 | `gold_cot_net_spec_share_change_1w` | base_117 | 0.00025777077 | 0.00017204028 |
| 7 | `gold_momentum_20` | base_117 | 0.0017833806 | 0.0020977248 |
| 8 | `gold_silver_momentum_20_lagged` | base_117 | 0.0003449669 | 0.00031104264 |
| 9 | `gold_ema20_distance` | base_117 | 0.00056189387 | 0.0010748773 |
| 10 | `macro_fed_vs_bond_divergence` | added_macro | 0.00018890489 | 3.9884366e-05 |
| 11 | `silver_silver_vix_beta_60d` | base_117 | 0.00094059941 | 0.001538676 |
| 12 | `silver_silver_dxy_beta_60d` | base_117 | 0.0005362295 | 0.0015276812 |
| 13 | `gold_cpi_mom_pct` | base_117 | 0.00040794709 | 0.00041452175 |
| 14 | `gold_usd_real_yield_joint_tailwind` | base_117 | 0.00036847248 | 0.00046756195 |
| 15 | `macro_fed_policy_regime` | added_macro | 0.0001520341 | 8.1495445e-05 |
| 16 | `silver_silver_realized_volatility_60d` | base_117 | 0.00028510736 | 0.00033398672 |
| 17 | `silver_silver_gold_correlation_when_vix_up_60d` | base_117 | 0.00049295282 | 0.0006803743 |
| 18 | `macro_us10y_return_5` | added_macro | 0.00033421664 | 0.00041077073 |
| 19 | `gold_momentum_accel_5v20` | base_117 | 0.00017848347 | 0.00013109508 |
| 20 | `gold_downside_variance_share_20` | base_117 | 0.00056338703 | 0.001239039 |
| 21 | `silver_silver_gold_divergence_streak_days` | base_117 | 0.00024267903 | 0.00035884199 |
| 22 | `gold_path_efficiency_20` | base_117 | 0.00014713645 | 8.4459375e-05 |
| 23 | `gold_gold_minus_sp500_momentum20_lagged` | base_117 | 0.00021584007 | 0.00028303583 |
| 24 | `gold_downside_shock_z` | base_117 | 0.00029501366 | 0.00033657146 |
| 25 | `macro_policy_reversal_flag` | added_macro | 0.00015758309 | 0.00019315871 |
| 26 | `silver_silver_gold_correlation_when_sp500_down_60d` | base_117 | 0.00046761092 | 0.00068995604 |
| 27 | `macro_real_yield_regime` | added_macro | 0.00016148938 | 0.00026875644 |
| 28 | `silver_silver_gold_correlation_20d` | base_117 | 0.00017301819 | 0.00028223579 |
| 29 | `gold_usd_real_yield_joint_headwind` | base_117 | 0.00015581267 | 0.00048766886 |
| 30 | `gold_sp500_down_vix_up_risk_state` | base_117 | 0.00011622853 | 0.00014024891 |
### H20

| Rank | Feature | Group | Permutation RMSE increase | Fold variation |
|---:|---|---|---:|---:|
| 1 | `macro_real_yield_zscore_20` | added_macro | 0.005973509 | 0.0022121245 |
| 2 | `gold_real_yield_change_5obs_bps` | base_117 | 0.0035725297 | 0.0036946147 |
| 3 | `gold_downside_variance_share_20` | base_117 | 0.0019594129 | 0.0011550754 |
| 4 | `gold_real_yield_change_20obs_bps` | base_117 | 0.0035802192 | 0.0051953879 |
| 5 | `macro_breakeven_10y` | added_macro | 0.0035531009 | 0.0035313654 |
| 6 | `gold_sp500_down_vix_up_risk_state` | base_117 | 0.00083252286 | 0.00043914233 |
| 7 | `market_dxy_return_1d` | base_117 | 0.0010228361 | 0.00073449509 |
| 8 | `macro_real_yield_zscore_60` | added_macro | 0.0031838939 | 0.0030202418 |
| 9 | `macro_yield_policy_ratio` | added_macro | 0.00061221957 | 0.00034314703 |
| 10 | `silver_silver_sp500_correlation_60d` | base_117 | 0.0032901666 | 0.0040590627 |
| 11 | `gold_realized_volatility_5` | base_117 | 0.00085336686 | 0.001017297 |
| 12 | `silver_silver_gold_correlation_when_sp500_down_60d` | base_117 | 0.00293576 | 0.0045604538 |
| 13 | `silver_silver_gold_beta_120d` | base_117 | 0.0009040907 | 0.0010754238 |
| 14 | `gold_cot_gold_momentum_4w_at_report` | base_117 | 0.0016153232 | 0.0019781459 |
| 15 | `gold_dxy_momentum_5_lagged` | base_117 | 0.0020158973 | 0.0029983257 |
| 16 | `gold_drawdown_60` | base_117 | 0.0018154473 | 0.0023547625 |
| 17 | `gold_directional_balance_20` | base_117 | 0.00056855396 | 0.0006028504 |
| 18 | `silver_silver_vix_correlation_60d` | base_117 | 0.00060804795 | 0.00080012634 |
| 19 | `gold_cot_net_spec_share_change_1w` | base_117 | 0.00030793864 | 0.00031836585 |
| 20 | `gold_realized_volatility_20` | base_117 | 0.00040967265 | 0.00044064101 |
| 21 | `gold_resilience_during_joint_headwind` | base_117 | 0.00025649582 | 0.00029312876 |
| 22 | `silver_silver_gold_correlation_60d` | base_117 | 0.00079616799 | 0.0026408532 |
| 23 | `silver_silver_close_location_value_1d` | base_117 | 0.00022798394 | 0.00013928354 |
| 24 | `silver_silver_gold_divergence_share_20d` | base_117 | -0.00028167258 | 0.002832629 |
| 25 | `gold_ohlc_lower_wick_fraction` | base_117 | 0.00021761584 | 0.00016480269 |
| 26 | `silver_silver_gold_divergence_streak_days` | base_117 | 0.00014782372 | 0.00010445398 |
| 27 | `silver_silver_vix_beta_60d` | base_117 | 0.0005847026 | 0.001194535 |
| 28 | `macro_cpi_mom_acceleration` | added_macro | 0.00024715085 | 0.00031219628 |
| 29 | `gold_fed_funds_rate_pct` | base_117 | 0.00089401078 | 0.0016863311 |
| 30 | `silver_silver_gold_correlation_20d` | base_117 | 9.6848331e-05 | 0.00075619461 |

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
