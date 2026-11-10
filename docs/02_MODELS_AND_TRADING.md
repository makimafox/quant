# Part 2 — Quantitative Models & Trading Systems
> Knowledge Base ภาษาไทย สำหรับ Phase I–II (สัปดาห์ 1–15) มุมมองการพัฒนา **Model → Signal → Backtest → Portfolio → Risk → Deployment**
>
> อ่านควบคู่ [Part 1 — Financial EDA](01_EDA_AND_STATISTICS.md)

## 0. End-to-end architecture

```text
Market / Macro / Options / News
    ↓ Data QA + point-in-time availability
EDA + Statistics + hypothesis
    ↓ Time-aware feature engineering
Training / Validation / Test (walk-forward)
    ↓ Baseline → Models → Calibration
Prediction / Risk estimates
    ↓ Trading decision policy + position sizing
Backtesting (cost, fills, leverage, cash)
    ↓ Stress testing + independent review
Paper trading → monitored live system (if authorized)
```

แยก **Prediction model** (คาดการณ์) จาก **Decision policy** (ตัดสินใจ) และ **Execution model** (จำลอง/ทำคำสั่ง) เสมอ. Model ที่คะแนนดีไม่จำเป็นต้องทำกำไรหลังหักต้นทุน.

## W1 — Time Series Modeling Foundations
- Predict **direction, forward return, conditional variance, downside tail** หรือ cross-sectional ranking ให้ระบุโจทย์ชัด
- Baselines: random walk/no-change, rolling mean, EWMA, historical volatility, buy-and-hold
- Stationarity และ lagged variables; AR/MA/ARIMA เป็น statistical baselines (ตรวจ assumptions)
- Diagnostics: residual autocorrelation, drift, systematic bias, out-of-sample performance
- พยากรณ์ horizon h ต้องสร้าง target จากราคาที่ execute ได้ในทางปฏิบัติ ไม่ใช้ข้อมูล future ใน features

## W2 — ARCH/GARCH Core
Return innovation:
\[
r_t=\mu_t+\epsilon_t,\qquad\epsilon_t=\sigma_t z_t,\quad E[z_t]=0,\;Var(z_t)=1
\]
ARCH(q): \(\sigma_t^2=\omega+\sum_{i=1}^q \alpha_i\epsilon_{t-i}^2\).

GARCH(1,1):
\[
\sigma_t^2=\omega+\alpha\epsilon_{t-1}^2+\beta\sigma_{t-1}^2
\]

Standard constraints: \(\omega>0,\alpha,\beta\ge0\). Under conventional specification \(\alpha+\beta<1\) ensures finite unconditional variance. Long-run variance \(\omega/(1-\alpha-\beta)\) under those conditions.

- Fit Gaussian vs Student-t innovations
- Rolling/expanding fit; predict out-of-sample h=1+ volatility
- Standardized residuals \(z_t=\epsilon_t/\sigma_t\): check ACF, squared ACF, tails
- Metrics: QLIKE, MSE against realized variance proxy, tail coverage

## W3 — GARCH Variants & Volatility Toolbox
| Model | Principle | Use case |
|---|---|---|
| EWMA | Exponentially decaying shocks | simple baseline |
| GARCH | Symmetric shocks + persistent variance | volatility clustering |
| GJR-GARCH | Adds sign/asymmetric shock term | leverage effects |
| EGARCH | Models log variance | asymmetric volatility |
| Student-t GARCH | Heavy-tailed innovations | tail robustness |
| HAR-RV | Multi-horizon realized volatility | when intraday data available |
| Stochastic volatility | Volatility is latent random state | complex dynamics |

**Beware:** Scale returns when fitting (`100 * decimal_return`) then convert predictions back. Compare model uncertainty and compute inference time in live pipelines.

```bash
pip install arch
```
```python
from arch import arch_model
# ret_train_pct: training-only return series in PERCENT units
m = arch_model(ret_train_pct, mean="Constant", vol="GARCH",
               p=1, q=1, dist="t", rescale=False)
fit = m.fit(disp="off")
next_var_pct2 = fit.forecast(horizon=1, reindex=False).variance.iloc[-1, 0]
forecast_vol_decimal = next_var_pct2 ** 0.5 / 100
```

## W4 — Cointegration & Statistical Arbitrage
### Model pipeline
1. Select pair candidates using training data only
2. Confirm integration order and appropriate cointegration model
3. Estimate hedge ratio \(\beta\) and spread \(s_t=y_t-\alpha-\beta x_t\)
4. Standardize spread using only available past data
5. Signal example: z < −2 long spread; z > +2 short spread; exit near zero
6. Translate spread into actual quantities/dollar exposure and account for financing
7. Backtest execution, short borrow, slippage, hedge instability and regime breaks

Alternative models: OU / AR(1) mean reversion; rolling OLS / Kalman filter hedge ratio; vector error correction model. **High correlation is not evidence of stable cointegration.**

Failure modes: spread permanently diverges, structural breaks, survivorship and multiple pair-selection bias.

## W5 — Supervised Classification: KNN & SVM
### Problem and labels
A simple label is \(y_t=\mathbb{1}[r_{t\to t+h}>\tau]\). Specify whether the policy trades at next open, next close or another execution convention.

- **KNN:** nearest k neighbors under chosen distance metric. Tune k, scale, weighting, metric. Sensitive to high dimensionality and changing regimes.
- **Linear SVM:** large-margin separating hyperplane, regularization `C`.
- **Kernel SVM:** RBF \(K(x,x')=e^{-\gamma\|x-x'\|^2}\); tune `C`, `gamma`, normalize features.
- For trading, use calibrated probabilities if position size/threshold relies on confidence; SVC raw margin isn't probability.

Evaluation: PR-AUC, balanced accuracy, F1 (if justified), Brier/calibration, rank IC, cost-adjusted P&L and turnover. Handle class imbalance; accuracy alone is misleading.

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

knn = Pipeline([("scale", StandardScaler()),
                ("model", KNeighborsClassifier(n_neighbors=15))])
svm = Pipeline([("scale", StandardScaler()),
                ("model", SVC(C=1., kernel="rbf", gamma="scale"))])
# Training rows only; do not fit scaler on test set.
knn.fit(X_train, y_train)
svm.fit(X_train, y_train)
```

## W6 — Ensemble & Clustering
### Ensemble
- **Random Forest:** bagging of decision trees; nonlinear baseline, potentially unstable importance.
- **Gradient boosting:** gradient-based sequential trees; tune depth, learning rate, leaf regularization and number of estimators.
- **Stacking:** meta-model trained on *out-of-fold* predictions with time-aware folds (avoid in-sample stacked predictions).
- **Bagging vs boosting:** variance reduction vs sequential correction of loss.

### Clustering / regime models
- K-Means, Gaussian mixtures, HMM for state-based temporal segmentation
- Cluster based on observed-past features only; fit scaler and clusters on train
- Distinguish descriptive regimes from predictive profitable regimes
- Test cluster stability and out-of-sample transition behavior
- Conditional policy: regime → volatility target / strategy weight, not unconditional profitability claim

## W7 — Backtesting & Real-time Data Architecture
### Three timestamps
- `event_time`: when market event occurred
- `available_at`: when data was actually available
- `execution_time`: earliest attainable fill

```text
MarketEvent → FeatureEvent → ModelPrediction → Signal
      → RiskCheck → Order → Fill → PortfolioLedger
```

Essential systems:
- Data ingestion + schema validation + trading calendars + corporate actions
- Historical replay and event ordering
- Strategy interface, position sizing, execution/slippage, cost model
- Portfolio account ledger, cash, realized/unrealized P&L, leverage/borrow
- Risk checks: limits, drawdown kill switch, stale-data halt
- Research logs, configurations, model versions, seed and audit trail

**Leakage safeguards:** fit preprocessing on training only; use walk-forward; purge overlapping label horizons / embargo as needed; keep final holdout untouched. Model signal at close t cannot assume impossible same-close execution.

## W8 — Project 1: Algorithmic Trading System
**Goal:** build a reproducible trading research platform rather than only an ML notebook.

Suggested milestones:
1. Daily OHLCV ingestion for 1–3 liquid assets; verify adjustments and calendar
2. EDA notebook and feature dictionary
3. Baselines: buy-and-hold, momentum, mean-reversion
4. KNN/SVM or GARCH candidate
5. Event-driven backtest with configurable costs and delayed fills
6. Walk-forward net performance, benchmarks, robustness
7. Export trade ledger + equity curve + limitations

Acceptance checks: reproducible run, accounting reconciliation against hand-calculated examples, no future leakage, realistic net costs.

## W9 — Options Pricing & Greeks
Under Black–Scholes–Merton assumptions (European vanilla option, continuous dividend yield, constant σ):

\[
d_1=\frac{\ln(S/K)+(r-q+\sigma^2/2)T}{\sigma\sqrt T},
\quad d_2=d_1-\sigma\sqrt T
\]
\[
C=Se^{-qT}N(d_1)-Ke^{-rT}N(d_2)
\]
\[
P=Ke^{-rT}N(-d_2)-Se^{-qT}N(-d_1)
\]

- Delta: first derivative wrt spot; Gamma: second derivative
- Vega: derivative wrt volatility; Theta: time decay; Rho: rate sensitivity
- Greeks are **local** sensitivities; hedge results depend on discretization, fees, volatility regime
- Compare analytic Greeks vs finite differences
- American-style early exercise: use numerical models like binomial tree / appropriate PDE or stopping simulation, not blindly European BSM

```python
from scipy.stats import norm
from numpy import log, sqrt, exp
def bsm_call(S, K, T, r, sigma, q=0.0):
    if S <= 0 or K <= 0 or T <= 0 or sigma <= 0:
        raise ValueError("positive S, K, T, sigma required")
    d1 = (log(S/K) + (r-q+0.5*sigma**2)*T)/(sigma*sqrt(T))
    d2 = d1-sigma*sqrt(T)
    return S*exp(-q*T)*norm.cdf(d1) - K*exp(-r*T)*norm.cdf(d2)
```

## W10 — Volatility Smile & Local Volatility
- **Implied vol**: invert pricing function from observed quote; filter stale / illiquid quotes and style mismatch
- **Surface**: IV(strike/moneyness, maturity); evaluate interpolation and no-static-arbitrage restrictions
- **Local vol**: \(dS_t=(r-q)S_t dt+\sigma_{loc}(S_t,t)S_t dW_t\) (risk-neutral dynamics)
- **Dupire**: infer local variance from derivatives of a smooth arbitrage-consistent call surface. Differentiating noisy quotes magnifies errors.
- Alternative: stochastic volatility (e.g. Heston), jumps, SABR for appropriate products
- Evaluate out-of-sample option repricing and hedging, not only fit to today's prices

## W11 — Risk Models: VaR, ES & Monte Carlo
For loss L, \(VaR_\alpha=Q_\alpha(L)\). ES measures worst-tail mean (quantile-integral definition handles atoms).

Risk model classes:
1. Historical simulation from past P&L
2. Gaussian / Student-t parametric estimation
3. Filtered historical simulation (vol-scaled residual bootstrap)
4. Monte Carlo: sample risk factors, revalue positions, estimate tail distribution

```python
import numpy as np
loss = -np.asarray(portfolio_returns, float)
var99 = np.quantile(loss, 0.99)
es99_sample = loss[loss >= var99].mean()  # continuous/sufficient sample approximation
print(var99, es99_sample)
```

Check Kupiec coverage, Christoffersen independence, tail distribution, seed convergence, liquidity stress, correlations under crises. Do not assume sqrt-time scaling always works.

## W12 — Portfolio Optimization I: Mean–Variance
\[
\max_w\quad \mu^\top w-\frac{\gamma}{2}w^\top\Sigma w
\]
s.t. \(\mathbf1^\top w=1\), plus optional \(w\ge0\), sector caps, leverage limits, turnover limits.

- Estimate μ and Σ using **past data only**
- Covariance shrinkage (e.g., Ledoit–Wolf) reduces instability
- Test sensitivity to estimates, regularization, constraints, rebalancing, fees
- Compare equal-weight, minimum variance, inverse volatility and constrained mean–variance
- Optimize net expected utility if transaction costs are material

```python
import cvxpy as cp
import numpy as np
# mu / cov must be estimated on training-only window, same units
mu, cov = np.asarray(mu), np.asarray(cov)
cov = (cov+cov.T)/2
w = cp.Variable(len(mu))
problem = cp.Problem(
    cp.Maximize(mu@w-1.5*cp.quad_form(w, cp.psd_wrap(cov))),
    [cp.sum(w)==1, w>=0, w<=0.4]
)
problem.solve()
if w.value is None:
    raise RuntimeError(problem.status)
print(w.value)
```

## W13 — Portfolio Optimization II: Black–Litterman
Combine equilibrium prior \(\pi\) and investor views with uncertainties:

\[
\mu_{BL}=\left[(\tau\Sigma)^{-1}+P^\top\Omega^{-1}P\right]^{-1}
\left[(\tau\Sigma)^{-1}\pi+P^\top\Omega^{-1}Q\right]
\]

- π: equilibrium implied returns, Σ: asset covariance
- P: view exposure matrix, Q: view returns
- Ω: view uncertainty, τ: prior scaling
- Test sensitivity to confidence and portfolio stability; posterior covariance definitions differ across implementations
- Convert posterior forecasts into constrained weights and evaluate **net OOS** performance

## W14 — Agentic AI for Investment Analysis
Suggested role architecture:
`Data Agent → EDA Agent → Research Hypothesis Agent → Modeling Agent → Independent Backtest Reviewer → Risk Reviewer → Human Approval`

Make each research claim machine-verifiable:
```json
{
  "hypothesis": "Example testable market hypothesis",
  "dataset_version": "market-data-v3",
  "source_ids": ["market:assetA:2026-01"],
  "sample_window": "2020-01/2025-12",
  "out_of_sample_metric": null,
  "failure_modes": ["regime change", "transaction costs"],
  "status": "pending_verification"
}
```
Agent tools must be scoped; research agents read-only. Trading/order tools require separate authorization and hard risk limits. Treat LLM reasoning as hypothesis generation, not factual proof.

## W15 — Project 2: Applied Investment System
Build:
1. Research universe and data quality pipeline
2. Volatility model and option Greeks exposure
3. VaR/ES / Monte Carlo stress tests
4. Mean–Variance and Black–Litterman allocation
5. Strategy+portfolio backtest (cost-aware)
6. Evidence-linked agent investment report
7. OOS robustness, stress scenarios and reproducibility package

**Deliverables:** dashboards, experiment config, model artifacts, data lineage, trade/position logs, benchmark comparison, risk breach report and human-review evidence.

## Model evaluation matrix
| Task | Metrics | Common failure |
|---|---|---|
| Classification | PR-AUC, balanced accuracy, Brier score, net P&L | class imbalance / overfitting |
| Return forecasts | MSE, MAE, rank IC, turnover-adjusted return | weak signal |
| Volatility forecasts | QLIKE, MSE, VaR exception calibration | heavy tails / structural break |
| Options | bid/ask-aware price error, hedging P&L | bad IV fit / stale quotes |
| Portfolio | net Sharpe, drawdown, turnover, ES, allocation stability | noisy μ and Σ |
| Agent | sourced claim accuracy, reproducibility, reviewer acceptance | hallucinated evidence |

## Reusable validation example (chronological)
```python
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# features_and_y is already sorted by event time and point-in-time safe
# horizon-overlapping events may need purging at boundaries
train_end, val_end = int(len(features_and_y)*.6), int(len(features_and_y)*.8)
train = features_and_y.iloc[:train_end]
validation = features_and_y.iloc[train_end:val_end]
test = features_and_y.iloc[val_end:]
feature_cols = ["lag1", "mom5", "vol21"]
model = Pipeline([
    ("scale", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000)),
])
model.fit(train[feature_cols], train["label"])
validation_score = model.predict_proba(validation[feature_cols])[:,1]
# Use validation to select policy/threshold; don't optimize on final test.
# After locking specification, retrain on permitted historical rows and run test once.
```

### Operational checklist
- [ ] Clear target, forecast horizon, decision and execution clocks
- [ ] Point-in-time features; preprocessing fit on train only
- [ ] Baseline before complicated model
- [ ] Temporal CV, purging / embargo for overlapping labels when appropriate
- [ ] Transaction costs, slippage and borrow assumptions
- [ ] OOS metrics, confidence intervals, stress/regime checks
- [ ] Cash/position/P&L ledger and accounting tests
- [ ] Drift monitoring, rollback plan, position/risk constraints
- [ ] Evidence / code / data versioning and independent review

## Learning exercises
1. Compare EWMA / GARCH / GJR-GARCH out-of-sample volatility
2. Compare highly-correlated vs cointegrated pairs
3. Train KNN/SVM/RandomForest under time-ordered validation
4. Build regime-aware allocation and test regime stability
5. Verify backtest accounting and fill timing manually
6. Price BSM call/put and compare analytic vs numerical Greeks
7. Build IV smile across tenors and check arbitrage constraints
8. Compare historical vs Monte Carlo VaR/ES
9. Compare 1/N vs min-variance vs Black–Litterman net OOS
10. Require evidence and reviewer gate for every agent-generated investment claim

## Further reading
- Tsay, *Analysis of Financial Time Series*
- Hull, *Options, Futures, and Other Derivatives*
- Markowitz (1952), *Portfolio Selection*
- Black & Litterman (1992), *Global Portfolio Optimization*
- Engle (1982), ARCH; Bollerslev (1986), GARCH
- https://scikit-learn.org/stable/
- https://arch.readthedocs.io/
- https://www.cvxpy.org/
- https://www.statsmodels.org/

*เพื่อการศึกษาและวิจัย ไม่ใช่คำแนะนำการลงทุน*
