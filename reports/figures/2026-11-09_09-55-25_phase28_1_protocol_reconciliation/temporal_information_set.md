# Temporal information set — Amendment A1

The forecast origin t is the `trade_date`-ordered row and is assumed after its close. This is an exploratory timing assumption, not verified PIT or proof the bar was complete/available. The panel is exactly four ^GSPC-close features through t: `squared_return=r[t]^2`; `realized_variance_5=mean(r[i]^2, i=t-4..t)`; `realized_variance_20=mean(r[i]^2, i=t-19..t)`; and population standard deviation of `r[i]^2` over t-19..t. Here `r[t]=ln(C[t]/C[t-1])`. Keep unavailable warmup rows missing; common eligible origins start at row index 20. No imputation/winsorization; fold-local standardization only.

For h∈{1,5,20}, target RV[t,h]=sum(j=1..h, (ln(C[t+j]/C[t+j-1]))²). It is cumulative unannualized realized variance over h subsequent native observations, not square-root volatility. Phase28.1 did not construct or inspect targets.

Only same-symbol close inputs are in the panel. VIX and other cross-source inputs are excluded. Any future amendment adding them must use a strict-prior observation with verified availability; contemporaneous joins without verified clocks are forbidden.
