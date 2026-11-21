# Stable-30 AutoGluon walk-forward backtest

This backtest uses only the nine outer-fold development predictions from the stable-30 experiment. The inspected period beginning at row 2,064 was excluded. Feature observation timestamps precede the origin Gold close, so a signal is executed at that origin close; the backtest then holds for H observed rows and ignores new signals while the position is open.

## Strategy assumptions

- Long when predicted arithmetic return is positive; short when negative; flat at zero.
- One-times exposure, no leverage above 1, no threshold tuning, no take-profit or stop-loss.
- Exit at the forecast horizon. Five bps per side is the primary scenario; 0 and 10 bps per side are sensitivity cases.
- Financing is set to zero because a funding schedule was unavailable. Annualized metrics assume 252 observed Gold rows per year.
- Technical momentum, mean-reversion, and zero-signal strategies use the same forecast origins, holding period, and transaction-cost scenarios.

## Net performance at 5 bps per side

| Horizon | Strategy | Net cumulative return | Sharpe | Max drawdown | Trades |
|---|---|---:|---:|---:|---:|
| H1 | `autogluon_stable30` | -42.60% | -1.009 | -48.31% | 1031 |
| H1 | `ridge_stable30` | -60.33% | -1.512 | -63.70% | 1031 |
| H1 | `momentum_20` | -69.88% | -1.990 | -71.41% | 1031 |
| H1 | `mean_reversion_20` | -61.07% | -1.496 | -64.10% | 1031 |
| H1 | `zero_signal` | 0.00% | nan | 0.00% | 0 |
| H5 | `autogluon_stable30` | 28.12% | 0.464 | -28.84% | 206 |
| H5 | `ridge_stable30` | -32.32% | -0.654 | -39.04% | 206 |
| H5 | `momentum_20` | -20.83% | -0.422 | -36.26% | 206 |
| H5 | `mean_reversion_20` | -22.86% | -0.425 | -28.04% | 206 |
| H5 | `zero_signal` | 0.00% | nan | 0.00% | 0 |
| H20 | `autogluon_stable30` | 64.69% | 0.942 | -18.47% | 51 |
| H20 | `ridge_stable30` | 23.89% | 0.391 | -17.86% | 51 |
| H20 | `momentum_20` | -10.15% | -0.222 | -33.69% | 51 |
| H20 | `mean_reversion_20` | -7.25% | -0.109 | -31.18% | 51 |
| H20 | `zero_signal` | 0.00% | nan | 0.00% | 0 |

Complete risk, trade, and cost-sensitivity metrics are in `trading_metrics.csv`; individual closed trades are in `trades.csv`; equity histories at 5 bps per side are in `equity_curves.csv`.

This is an exploratory backtest on development folds whose forecast results have already been inspected. Costs are scenario assumptions, source release/bar-completion times are unverified, and no live execution or economic profitability claim follows from this simulation.
