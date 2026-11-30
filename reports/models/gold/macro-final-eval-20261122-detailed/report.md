# Gold macro feature final evaluation report

## Status and protocol

This report uses the frozen evaluation partition, with feature selection performed on training data and model epochs selected on validation data.
The evaluation block was inspected in earlier experiments, so this is a retrospective holdout report, not a blind confirmatory test.
Macro feature timing remains PIT_CONSERVATIVE; backtest results are descriptive and not execution evidence.

- Evaluation window: 2024-11-05 through 2026-11-05 (517 timeline rows).
- Test origins by horizon: H1 509; H5 505; H20 490.
- Source model run: `macro-feature-117-stable-block-permutation-20261122`; selection: stable-block permutation; 4 chronological train-only ranking windows; 5 block shifts per window; top 30 per horizon.
- Model fits complete: 110/120; failed: 10.
- Backtest: sign(predicted log return), fixed horizon, ignore new signals while invested, 1x exposure, 0/5/10 bps per side; monthly returns compounded from daily equity.
- Figures and artifacts are self-contained in this report directory.

## Test metric leaders (forecast RMSE)

| Horizon | Model | Test RMSE | Test MAE | Net return at 5 bps | Sharpe | Max drawdown | Trades |
|---:|---|---:|---:|---:|---:|---:|---:|
| H1 | kernel_deltanet2 | 0.014971 | 0.010824 | -38.64% | -1.008 | -42.37% | 509 |
| H5 | attention_deltanet2 | 0.031455 | 0.023589 | 19.44% | 0.303 | -32.39% | 101 |
| H20 | hmm_delta_rule | 0.061277 | 0.048627 | 33.59% | 0.537 | -30.85% | 25 |

## Selected feature counts

| Horizon | Candidate features | Selected | Selected macro |
|---:|---:|---:|---:|
| H1 | 151 | 30 | 3 |
| H5 | 155 | 30 | 8 |
| H20 | 155 | 30 | 8 |

## Selected features by horizon

The CSV includes all candidates; the tables below show the 30 selected per horizon.

### H1

| Rank | Feature | Group | Permutation RMSE increase | Fold variation |
|---:|---|---|---:|---:|
| 1 | `gold_drawdown_60` | base_117 | 0.00025088101 | 0.0002889823 |
| 2 | `gold_downside_shock_z` | base_117 | 9.8152975e-05 | 6.9478511e-05 |
| 3 | `gold_real_yield_change_1obs_bps` | base_117 | 7.7264191e-05 | 3.4788925e-05 |
| 4 | `gold_downside_variance_share_20` | base_117 | 0.00028317173 | 0.00033921513 |
| 5 | `silver_silver_vix_beta_60d` | base_117 | 0.00026606207 | 0.00042252018 |
| 6 | `gold_momentum_20` | base_117 | 9.3747436e-05 | 9.8442146e-05 |
| 7 | `silver_silver_vix_correlation_60d` | base_117 | 0.00014536894 | 0.00017624508 |
| 8 | `gold_rsi_14` | base_117 | 5.6491019e-05 | 3.8165516e-05 |
| 9 | `silver_silver_momentum_60d` | base_117 | 0.0001137235 | 0.00013793884 |
| 10 | `gold_cpi_mom_pct` | base_117 | 0.00029192933 | 0.00031354319 |
| 11 | `gold_momentum_accel_5v20` | base_117 | 4.616137e-05 | 3.5864398e-05 |
| 12 | `gold_silver_return_beta_120_lagged` | base_117 | 0.00021780349 | 0.0002241914 |
| 13 | `gold_silver_ratio_z252_lagged` | base_117 | 7.394071e-05 | 7.9756186e-05 |
| 14 | `gold_ohlc_close_location` | base_117 | 9.1232115e-05 | 0.00011567536 |
| 15 | `gold_realized_volatility_20` | base_117 | 3.6912596e-05 | 3.0948206e-05 |
| 16 | `macro_cpi_3m_annualized` | added_macro | 4.2885929e-05 | 4.5506266e-05 |
| 17 | `gold_dxy_return_1_lagged` | base_117 | 3.0728428e-05 | 2.4275192e-05 |
| 18 | `silver_silver_gold_ratio_zscore_252d` | base_117 | 5.060917e-05 | 5.9636297e-05 |
| 19 | `silver_silver_gold_correlation_20d` | base_117 | 2.3723401e-05 | 2.5191383e-05 |
| 20 | `gold_volatility_ratio_5_60` | base_117 | 7.6826201e-05 | 0.0001397272 |
| 21 | `silver_silver_close_location_value_1d` | base_117 | 5.5406595e-05 | 7.5295449e-05 |
| 22 | `market_vix_ratio_20d` | base_117 | 2.5620163e-05 | 2.1429688e-05 |
| 23 | `macro_cpi_trend_slope_6` | added_macro | 3.8950659e-05 | 0.00012411495 |
| 24 | `macro_cpi_direction` | added_macro | 4.9008352e-05 | 7.7048417e-05 |
| 25 | `market_gold_dxy_return_spread` | base_117 | 3.9504271e-05 | 7.0196965e-05 |
| 26 | `silver_silver_gold_neutral_return_1d` | base_117 | 4.3898118e-05 | 0.00014033692 |
| 27 | `silver_silver_realized_volatility_60d` | base_117 | 8.2511964e-05 | 0.00015135001 |
| 28 | `silver_silver_sp500_correlation_60d` | base_117 | -0.00012254555 | 0.00041773094 |
| 29 | `gold_cot_net_spec_share_of_oi` | base_117 | 3.024029e-05 | 3.3928453e-05 |
| 30 | `gold_realized_volatility_5` | base_117 | 2.4550466e-05 | 7.9682065e-05 |
### H5

| Rank | Feature | Group | Permutation RMSE increase | Fold variation |
|---:|---|---|---:|---:|
| 1 | `gold_cpi_mom_pct` | base_117 | 0.0016638128 | 0.00067124778 |
| 2 | `gold_silver_return_beta_120_lagged` | base_117 | 0.00066599599 | 0.00060775111 |
| 3 | `macro_real_yield_zscore_60` | added_macro | 0.0005683259 | 0.00065787391 |
| 4 | `gold_silver_momentum_20_lagged` | base_117 | 0.00026280788 | 8.8753621e-05 |
| 5 | `macro_fed_vs_bond_divergence` | added_macro | 0.00025692766 | 0.00017223432 |
| 6 | `macro_breakeven_10y_change_5` | added_macro | 0.0002161782 | 0.00017435414 |
| 7 | `gold_vix_change_5_lagged` | base_117 | 0.00014653103 | 6.2851185e-05 |
| 8 | `gold_momentum_accel_5v20` | base_117 | 0.00013249168 | 3.9530898e-05 |
| 9 | `gold_volatility_ratio_5_60` | base_117 | 0.00026850894 | 0.00032012734 |
| 10 | `macro_policy_reversal_flag` | added_macro | 0.00016412254 | 0.00012799198 |
| 11 | `silver_silver_realized_volatility_60d` | base_117 | 0.00042161431 | 0.00070243075 |
| 12 | `gold_rsi_14` | base_117 | 0.00047465241 | 0.00053196999 |
| 13 | `gold_momentum_20` | base_117 | 0.000339 | 0.0011049292 |
| 14 | `silver_silver_vix_beta_60d` | base_117 | 0.0015233803 | 0.002069312 |
| 15 | `silver_silver_sp500_correlation_60d` | base_117 | -0.00016843378 | 0.0023479915 |
| 16 | `gold_downside_variance_share_20` | base_117 | 0.00061329134 | 0.0010329273 |
| 17 | `silver_silver_momentum_20d` | base_117 | 0.00016838015 | 0.00015309379 |
| 18 | `macro_real_share_of_yield_move` | added_macro | 0.00016442933 | 0.00014120189 |
| 19 | `gold_failed_high_breakout_20` | base_117 | 0.0001258004 | 9.9181267e-05 |
| 20 | `macro_cpi_6m_annualized` | added_macro | 0.00012442237 | 0.00012921937 |
| 21 | `gold_sp500_down_vix_up_risk_state` | base_117 | 7.3652937e-05 | 3.660441e-05 |
| 22 | `silver_silver_gold_correlation_120d` | base_117 | 0.00057859626 | 0.0013933382 |
| 23 | `macro_macro_regime_state` | added_macro | 8.3127913e-05 | 7.133035e-05 |
| 24 | `gold_real_yield_change_1obs_bps` | base_117 | 8.9850632e-05 | 7.451472e-05 |
| 25 | `silver_silver_gold_beta_60d` | base_117 | 0.0001035599 | 0.00012995881 |
| 26 | `gold_cot_gold_momentum_4w_at_report` | base_117 | 0.00024831827 | 0.00035836411 |
| 27 | `gold_silver_return_correlation_60_lagged` | base_117 | 0.00015314632 | 0.00056067358 |
| 28 | `gold_vix_z252_lagged` | base_117 | 0.00033736836 | 0.00077791922 |
| 29 | `gold_sp500_momentum_5_lagged` | base_117 | 0.00016478513 | 0.00027307025 |
| 30 | `macro_us10y_return_5` | added_macro | 0.00025697894 | 0.00064708896 |
### H20

| Rank | Feature | Group | Permutation RMSE increase | Fold variation |
|---:|---|---|---:|---:|
| 1 | `gold_cot_net_spec_share_percentile_156` | base_117 | 0.0030058238 | 0.0025856738 |
| 2 | `macro_real_policy_rate_change_20` | added_macro | 0.0012961918 | 0.00081480447 |
| 3 | `gold_momentum_accel_5v20` | base_117 | 0.0015070295 | 0.0011163509 |
| 4 | `gold_momentum_60` | base_117 | 0.0014432574 | 0.0010902097 |
| 5 | `macro_real_yield_zscore_20` | added_macro | 0.0019716285 | 0.0015084158 |
| 6 | `gold_cot_gold_momentum_4w_at_report` | base_117 | 0.001009653 | 0.00064553498 |
| 7 | `gold_real_yield_change_5obs_bps` | base_117 | 0.0017329928 | 0.001971144 |
| 8 | `silver_silver_realized_volatility_60d` | base_117 | 0.0011672355 | 0.0010478525 |
| 9 | `gold_downside_variance_share_20` | base_117 | 0.0012287292 | 0.0012681799 |
| 10 | `yield_shock_x_gold_volatility_20` | added_macro | 0.00078457346 | 0.0012982366 |
| 11 | `gold_cot_extreme_long_crowding` | base_117 | 0.0018663385 | 0.0024982504 |
| 12 | `macro_us10y_zscore_20` | added_macro | 0.00070804867 | 0.0039408568 |
| 13 | `gold_rsi_14` | base_117 | 0.00032888671 | 0.00036539694 |
| 14 | `gold_realized_volatility_60` | base_117 | 0.0011724614 | 0.0023025575 |
| 15 | `gold_cpi_mom_pct` | base_117 | 0.00035687394 | 0.0003748327 |
| 16 | `silver_silver_gold_neutral_return_1d` | base_117 | 0.00030673875 | 0.00040079983 |
| 17 | `silver_silver_gold_divergence_streak_days` | base_117 | 0.00033573521 | 0.00035258686 |
| 18 | `macro_cpi_acceleration` | added_macro | 0.00021541738 | 0.00019778238 |
| 19 | `gold_ohlc_close_location` | base_117 | 0.00027111839 | 0.00030690101 |
| 20 | `gold_cot_open_interest_change_4w_pct` | base_117 | 0.00046168783 | 0.00067902466 |
| 21 | `gold_failed_high_breakout_20` | base_117 | 0.00039312067 | 0.00077081628 |
| 22 | `macro_us10y_change_20` | added_macro | 8.5700141e-05 | 0.0017491382 |
| 23 | `macro_real_yield_zscore_60` | added_macro | 0.0016139228 | 0.0030916705 |
| 24 | `silver_silver_momentum_60d` | base_117 | 0.00025022618 | 0.0011453354 |
| 25 | `macro_policy_reversal_flag` | added_macro | 0.00012937786 | 8.8388721e-05 |
| 26 | `gold_silver_return_beta_120_lagged` | base_117 | -0.00027885518 | 0.003007699 |
| 27 | `gold_sp500_down_vix_up_risk_state` | base_117 | 0.00038986014 | 0.00082560072 |
| 28 | `silver_silver_return_shock_robust_z_60d` | base_117 | 0.00010580468 | 7.3497013e-05 |
| 29 | `market_vix_zscore_252d` | base_117 | -0.0001363209 | 0.0018600463 |
| 30 | `gold_real_yield_change_1obs_bps` | base_117 | 0.00016391246 | 0.00020298463 |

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

- H5 `hmm`: ValueError: selected-feature HMM failed convergence for h=5, states=2
- H5 `hmm_delta`: ValueError: selected-feature HMM failed convergence for h=5, states=2
- H5 `hmm_deltanet2`: ValueError: selected-feature HMM failed convergence for h=5, states=2
- H5 `hmm_delta_rule`: ValueError: selected-feature HMM failed convergence for h=5, states=2
- H5 `hmm_gdn`: ValueError: selected-feature HMM failed convergence for h=5, states=2
- H5 `hmm_kda`: ValueError: selected-feature HMM failed convergence for h=5, states=2
- H5 `attention_hmm_deltanet2`: ValueError: selected-feature HMM failed convergence for h=5, states=2
- H5 `attention_hmm_delta_rule`: ValueError: selected-feature HMM failed convergence for h=5, states=2
- H5 `attention_hmm_gdn`: ValueError: selected-feature HMM failed convergence for h=5, states=2
- H5 `attention_hmm_kda`: ValueError: selected-feature HMM failed convergence for h=5, states=2

## Tables

- `test_and_backtest_metrics.csv`: forecast and strategy metrics at 0/5/10 bps per side.
- `tournament_5bps.csv`: model leaderboard at the primary 5 bps cost.
- `monthly_backtest_returns_5bps.csv`: per-model, per-horizon calendar-month compounded returns.
- `equity_curves_5bps.csv`, `trades_5bps.csv`: daily equity and trade-level records.
- `feature_selection.csv`: complete candidate list, permutation ranking, and selected flags.
