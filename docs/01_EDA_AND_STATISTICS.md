# Part 1 — Financial EDA & Statistical Analysis
> Knowledge Base ภาษาไทย สำหรับ Phase I–II (สัปดาห์ 1–15) มุมมอง Exploratory Data Analysis (EDA)
>
> เอกสารคู่กัน: [Part 2 — Models & Trading Systems](02_MODELS_AND_TRADING.md)

## Research workflow
`Raw Market Data → Data Quality → Descriptive Statistics → Hypothesis Tests → Feature Audit → Time-aware Validation → Risk Analysis`

ก่อนทำ EDA ให้กำหนด **market, asset universe, data frequency, timestamp ของข้อมูลที่ใช้ได้จริง (available_at), prediction horizon และ benchmark**. เก็บ source, license, timezone, price adjustment และ publication lag. หากใช้ข้อมูลมหภาค ต้องระวัง revisions และ data vintages.

## W1 — Financial Time Series & Stylized Facts
### Data types และการทำความสะอาด
- OHLCV, adjusted close, dividends/splits, order book, returns, macroeconomic releases และ option chain
- ตรวจ duplicates, missing bars, nontrading days, timestamp alignment, zero volumes, stock splits, stale prices
- ตรวจ invariant: `high >= max(open, close)`, `low <= min(open, close)`, ราคาต้องสมเหตุสมผล และ volume ไม่ติดลบ
- หลีกเลี่ยง forward-fill ข้อมูลที่ยังไม่เปิดเผยต่อสาธารณะ

### Return mathematics
- Simple return: \(r_t=P_t/P_{t-1}-1\)
- Log return: \(\ell_t=\log(P_t/P_{t-1})\)
- Cumulative simple return: \(\prod_t (1+r_t)-1\)
- Annualized vol (daily): \(\sigma_\mathrm{ann}=\sigma_\mathrm{daily}\sqrt{252}\) เป็น convention ไม่ใช่ค่าคงที่ทุกตลาด

### Stylized facts
1. **Fat tails:** Extreme moves เกิดบ่อยกว่า Gaussian assumption
2. **Volatility clustering:** absolute / squared return มี persistence
3. **Weak linear return autocorrelation:** Return อาจ predict ยากกว่า volatility
4. **Leverage/asymmetry:** Negative shocks อาจทำให้ future variance เพิ่มมากกว่า positive shocks
5. **Regime change:** ความสัมพันธ์และ distribution เปลี่ยนตามเวลา

**กราฟ:** price & returns, histogram+KDE, Q-Q plot, boxplot, rolling volatility, underwater drawdown, quantiles.  
**สถิติ:** skewness, excess kurtosis, Jarque–Bera (ระวัง dependence), median, IQR, extreme quantiles.

## W2–3 — ARCH/GARCH & Volatility EDA
### Stationarity และ autocorrelation
- ADF: null hypothesis = unit root
- KPSS: null hypothesis = stationarity (ตาม specification)
- ACF/PACF ของ returns, absolute returns และ squared returns
- Ljung–Box บน returns และ squared residuals
- ARCH LM test ตรวจ conditional heteroskedasticity
- Structural breaks / rolling tests เมื่อ market regime ไม่คงที่

### Volatility estimators
- Rolling sample std
- EWMA variance: \(\sigma_t^2=\lambda\sigma_{t-1}^2+(1-\lambda)\epsilon_{t-1}^2\)
- Realized variance: \(RV_d=\sum_{i\in d}r_i^2\) จาก high-frequency data (microstructure noise matters)
- GARCH conditional standard deviation เทียบกับ realized volatility

**EDA questions:** การเปลี่ยนแปลงขนาดใหญ่มี clustering หรือไม่? Volatility forecast มี bias ตอนช่วง crash หรือไม่? Regime ไหนทำให้ model ผิดบ่อย?

## W4 — Cointegration & Statistical Arbitrage EDA
**Correlation ไม่เท่ากับ cointegration.** ความสัมพันธ์ของ returns กับ mean-reverting spread เป็นคนละโจทย์

- Plot normalized prices และ rolling correlation
- ตรวจแต่ละ price series ว่าเป็น I(1) หรือไม่
- Engle–Granger / Johansen tests (ใช้ตามจำนวนตัวแปรและสมมติฐาน)
- Estimate training-only spread: \(s_t=y_t-\alpha-\beta x_t\)
- Rolling spread, z-score, hedge-ratio stability, half-life, structural break
- ตรวจต้นทุน short borrow, funding, commissions, market impact และคู่ที่ผ่าน pair selection จำนวนมาก

**Half-life สำหรับ AR(1)** เมื่อ \(0<\phi<1\): \(h=\log(0.5)/\log(\phi)\). ต้องตรวจว่า dynamics เข้ากับสมมติฐานหรือไม่

## W5–6 — EDA for Classification, Ensemble & Clustering
- กำหนด target เช่น next-day direction หรือ return over horizon h ก่อนเลือก features
- ตรวจ label balance ตามปี/asset/regime และ class overlap
- Feature candidates: lagged returns, momentum, volatility, volume, ATR, spread, macro surprise
- Missingness map, distributions, feature correlation, target leakage, feature drift
- Time-dependent predictive relationship (rolling IC, conditional bins, stability)
- KNN/SVM sensitive ต่อ scale: fit StandardScaler เฉพาะ training set
- Clustering: standardized features, cluster size, centroid/feature distribution, silhouette และ temporal stability
- PCA ใช้สำรวจ factor structure แต่ fit เฉพาะ training period

**ข้อห้าม:** Normalize ข้อมูลทั้งหมดก่อน split; random split time series; ใช้ future return ใน features; เลือก feature จาก test performance

## W7–8 — Backtesting EDA / Project 1 Diagnostics
### Time-aware experiment design
`Train → Validation → Final Holdout`, rolling-origin/walk-forward evaluation; purge samples ที่ labels ทับกัน, ใช้ embargo เมื่อเหมาะสม

### Metrics
- CAGR, annualized vol, Sharpe, Sortino, Calmar
- Max drawdown, drawdown duration, recovery
- Net P&L หลัง commissions, spread, slippage, borrow/funding
- Turnover, exposure, position concentration, hit rate, win/loss ratio, trade duration
- Performance by market regime, year, weekday, volatility bucket
- Benchmark: buy-and-hold, cash, equal-weight หรือ simple baseline ตามโจทย์

**Charts:** Gross vs net equity, underwater, rolling Sharpe, monthly return heatmap, fee sensitivity, trade P&L distribution

## W9 — Options & Greeks EDA
ข้อมูล options: spot S, strike K, expiry T, risk-free rate r, dividend yield q, put/call, bid, ask, implied volatility, volume, open interest.

- Log-forward moneyness \(\log(K/F)\) และ delta buckets
- Price/IV/Greeks by strike and maturity; bid-ask spread, liquidity
- Put-call parity (European): \(C-P=Se^{-qT}-Ke^{-rT}\)
- Greeks: Delta (spot sensitivity), Gamma (delta curvature), Vega (vol sensitivity), Theta (time), Rho (rate)
- ตรวจ static-arbitrage inequalities, invalid quotes และ option-style differences

## W10 — Volatility Smile & Local Volatility EDA
- Smile/skew แยก expiry; ATM IV term structure
- Compare implied vs realized volatility with matched horizon
- Build IV surface by log-forward moneyness and tenor
- Check static arbitrage (monotonicity/convexity of call prices across strikes under standard assumptions)
- Dupire local volatility ต้องใช้อนุพันธ์จาก option-price surface: quote noise → numerical instability
- Smooth / regularize อย่างระมัดระวังและ validate fit against market quotes

## W11 — Risk EDA: VaR, ES & Monte Carlo
ใช้ loss \(L\):
- \(VaR_\alpha=Q_\alpha(L)\)
- \(ES_\alpha\) = expected loss in worst \(1-\alpha\) tail (สำหรับ discrete distribution ใช้ quantile-integral formulation)

**Analyze:** historical tails, stress days, correlation breakdown, concentration, VaR violations, ES stability, Monte Carlo convergence / random seeds.
**Tests:** Kupiec unconditional coverage, Christoffersen independence, stress/backtests. ระบุ confidence level, P&L horizon และ currency เสมอ.

## W12–13 — Portfolio EDA: Mean–Variance & Black–Litterman
- Portfolio mean \(\mu_p=w^\top\mu\)
- Portfolio variance \(\sigma_p^2=w^\top\Sigma w\)
- Sample vs shrinkage covariance; rolling covariance eigenvalues, PCA factors
- Diversification, turnover, liquidity, leverage, constraints, sector/country/currency exposures
- Efficient frontier sensitivity ต่อ estimation window / transaction costs
- Black–Litterman: inspect implied equilibrium returns, views P/Q, confidence matrix Ω, posterior sensitivity

## W14–15 — Agentic AI & Applied Investment EDA
Agent ควรบันทึก claim, evidence ID, publication time, observation time, methods, limitations, confidence และ verification status. **อย่าให้ LLM-generated claim กลายเป็น trade โดยไม่ verify**.
Project 2 EDA: multivariate exposure, option Greeks, VaR/ES, portfolio correlations, investment research provenance, drift / stress scenarios.

## Reusable Python starter
ติดตั้ง: `pip install numpy pandas matplotlib scipy statsmodels`

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

df = (pd.read_csv("prices.csv", parse_dates=["timestamp"])
        .sort_values("timestamp")
        .drop_duplicates("timestamp")
        .set_index("timestamp"))
assert (df["close"] > 0).all()
close = df["close"].astype(float)
ret = np.log(close).diff().dropna()
print({
    "n": len(ret), "mean": ret.mean(), "std": ret.std(),
    "skew": stats.skew(ret, bias=False),
    "excess_kurtosis": stats.kurtosis(ret, fisher=True, bias=False),
    "ADF_p": adfuller(ret)[1],
    "KPSS_p": kpss(ret, regression="c", nlags="auto")[1],
    "ARCH_LM_p": het_arch(ret, nlags=10)[1],
})
print(acorr_ljungbox(ret**2, lags=[5, 10, 20], return_df=True))
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
close.plot(ax=axes[0, 0], title="Close")
ret.hist(ax=axes[0, 1], bins=60)
(ret.rolling(21).std()*np.sqrt(252)).plot(ax=axes[1, 0], title="Rolling vol")
wealth = (1 + close.pct_change().fillna(0)).cumprod()
(wealth/wealth.cummax()-1).plot(ax=axes[1, 1], title="Drawdown")
plt.tight_layout()
plt.show()
```

## EDA research report checklist
- [ ] Universe / timeframe / timestamp available_at / price adjustments documented
- [ ] Missingness/outlier and data provenance audit
- [ ] Price and return distributions; tail / volatility clustering
- [ ] Stationarity / structural breaks / conditional heteroskedasticity
- [ ] Feature definitions & look-ahead audit
- [ ] Time-aware split (purge/embargo where appropriate)
- [ ] Trading costs & realistic execution assumptions
- [ ] Regime and risk sensitivity diagnostics
- [ ] Reproducible figures, code version, data version, limitations

## References
- Tsay — *Analysis of Financial Time Series*
- Hull — *Options, Futures, and Other Derivatives*
- statsmodels: https://www.statsmodels.org/
- pandas time series: https://pandas.pydata.org/docs/user_guide/timeseries.html
- SciPy statistics: https://docs.scipy.org/doc/scipy/reference/stats.html

*เอกสารเพื่อการศึกษาและวิจัย ไม่ใช่คำแนะนำการลงทุน*
