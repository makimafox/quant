# Gold macro feature model tournaments

Exploratory fold-3 validation simulation; it is not an untouched holdout.
Signals use the sign of the predicted log return. The existing repository
backtest convention enters at the origin close, holds up to H observed rows,
ignores signals while invested, uses 1x exposure, zero financing, and charges
0/5/10 bps per side. Feature availability before that close is unverified,
so equity results are descriptive and not executable-performance evidence.
Tournament rank is based on net cumulative return at 5 bps per side; forecast
RMSE rank is reported separately. Sharpe annualizes using 252 observed rows.

## Tournament leaders at 5 bps per side

| Feature set | Horizon | Model | Net cumulative return | Sharpe | Max drawdown | RMSE |
|---|---:|---|---:|---:|---:|---:|
| combined | H1 | attention_delta_rule | 5.26% | 0.133 | -30.62% | 0.017206 |
| combined | H5 | attention_hmm_kda | 48.39% | 0.994 | -26.12% | 0.037636 |
| combined | H20 | attention_gdn | 67.00% | 1.192 | -21.67% | 0.069231 |
| original | H1 | hmm_delta_rule | -4.16% | -0.117 | -27.77% | 0.017290 |
| original | H5 | kernel_kda | 42.70% | 0.967 | -21.07% | 0.037891 |
| original | H20 | attention_hmm_deltanet2 | 76.35% | 1.302 | -17.59% | 0.069982 |
