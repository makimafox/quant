# Stability selector: separated test and one-year backtest

Train ends before the frozen validation block. Feature selection uses only training data.
Validation is used for existing model early stopping. Test is the first evaluation year; backtest is the final year, 2025-11-06 through 2026-11-05, with horizon-crossing test targets purged.
The dataset and earlier evaluation forecasts have already been inspected in prior runs, so this is exploratory, not an untouched prospective backtest.
Trading convention: prediction sign, 1x, hold H observations, ignore signals while invested, costs 0/5/10 bps per side; features' availability before execution remains unverified.

## Leading strategies at 5 bps per side

| Split | Horizon | Model | Net cumulative return | Sharpe | Max drawdown | RMSE | Trades |
|---|---:|---|---:|---:|---:|---:|---:|
| backtest | H1 | delta_rule | 49.82% | 1.286 | -14.29% | 0.017492 | 257 |
| backtest | H5 | attention_deltanet2 | 47.75% | 1.251 | -16.86% | 0.035588 | 51 |
| backtest | H20 | hmm_kda | 19.47% | 0.560 | -20.57% | 0.068367 | 12 |
| test | H1 | ridge | 26.83% | 1.296 | -10.60% | 0.011974 | 251 |
| test | H5 | attention_kernel_deltanet2 | 55.31% | 2.368 | -6.21% | 0.025475 | 50 |
| test | H20 | attention_deltanet2 | 58.02% | 2.431 | -7.48% | 0.041797 | 12 |
