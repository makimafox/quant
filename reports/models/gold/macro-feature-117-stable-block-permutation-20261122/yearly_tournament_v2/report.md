# Stability selector: separated test and one-year backtest

Train ends before the frozen validation block. Feature selection uses only training data.
Validation is used for existing model early stopping. Test is the first evaluation year; backtest is the final year, 2025-11-06 through 2026-11-05, with horizon-crossing test targets purged.
The dataset and earlier evaluation forecasts have already been inspected in prior runs, so this is exploratory, not an untouched prospective backtest.
Trading convention: prediction sign, 1x, hold H observations, ignore signals while invested, costs 0/5/10 bps per side; features' availability before execution remains unverified.

## Leading strategies at 5 bps per side

| Split | Horizon | Model | Net cumulative return | Sharpe | Max drawdown | RMSE | Trades |
|---|---:|---|---:|---:|---:|---:|---:|
| backtest | H1 | attention_kernel_gdn | 21.72% | 0.765 | -27.01% | 0.017471 | 257 |
| backtest | H5 | linear_delta | 48.34% | 1.276 | -13.98% | 0.036342 | 51 |
| backtest | H20 | attention_hmm_kda | 41.99% | 1.468 | -18.28% | 0.069730 | 12 |
| test | H1 | hmm_gdn | 23.90% | 1.101 | -17.56% | 0.011765 | 251 |
| test | H5 | attention_deltanet2 | 54.50% | 2.282 | -9.04% | 0.024690 | 50 |
| test | H20 | kernel_delta | 58.02% | 2.431 | -7.48% | 0.047615 | 12 |
