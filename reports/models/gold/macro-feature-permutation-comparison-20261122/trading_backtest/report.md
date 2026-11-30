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
| combined | H1 | hmm_kda | 11.15% | 0.234 | -31.70% | 0.017308 |
| combined | H5 | linear_delta_rule | 61.88% | 1.064 | -24.79% | 0.037881 |
| combined | H20 | hmm_gdn | 110.67% | 1.971 | -19.36% | 0.070996 |
| original | H1 | attention_kernel_kda | 23.18% | 0.552 | -30.93% | 0.017217 |
| original | H5 | kernel_deltanet2 | 100.57% | 1.921 | -21.07% | 0.037375 |
| original | H20 | hmm_kda | 63.61% | 1.400 | -27.09% | 0.070211 |
