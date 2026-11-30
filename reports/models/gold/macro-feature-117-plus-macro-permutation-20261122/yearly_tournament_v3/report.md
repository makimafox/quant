# Stability selector: separated test and one-year backtest

Train ends before the frozen validation block. Feature selection uses only training data.
Validation is used for existing model early stopping. Test is the first evaluation year; backtest is the final year, 2025-11-06 through 2026-11-05, with horizon-crossing test targets purged.
The dataset and earlier evaluation forecasts have already been inspected in prior runs, so this is exploratory, not an untouched prospective backtest.
Trading convention: prediction sign, 1x, hold H observations, ignore signals while invested, costs 0/5/10 bps per side; features' availability before execution remains unverified.

## Test-selected models evaluated on the later backtest

The model is selected only by the first test period's net return at 5 bps/side. Backtest metrics below are reported for that fixed model; do not use the full backtest leaderboard to select a winner.

| Horizon | Test-selected model | Test net return | Backtest net return | Backtest Sharpe | Backtest max drawdown | Backtest RMSE | Backtest trades |
|---:|---|---:|---:|---:|---:|---:|---:|
| H1 | ridge | 26.83% | -10.71% | -0.371 | -21.75% | 0.017510 | 257 |
| H5 | attention_kernel_deltanet2 | 55.31% | -5.73% | -0.217 | -25.03% | 0.036443 | 51 |
| H20 | attention_deltanet2 | 58.02% | 1.36% | 0.043 | -27.05% | 0.072823 | 12 |
