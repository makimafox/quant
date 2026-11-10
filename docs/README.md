# Quantitative Finance — Knowledge Base (15 weeks)

แยกเนื้อหาหลักสูตรเป็น 2 สายความรู้ที่ทำงานเชื่อมกัน:

1. [01_EDA_AND_STATISTICS.md](01_EDA_AND_STATISTICS.md) — คุณภาพข้อมูล, descriptive statistics, stationarity, volatility, cointegration diagnostics, options EDA, VaR/ES, portfolio analysis
2. [02_MODELS_AND_TRADING.md](02_MODELS_AND_TRADING.md) — ARCH/GARCH, statistical arbitrage, KNN/SVM, ensemble/clustering, backtesting, option pricing, risk modeling, portfolio optimization, Agentic AI, Project 1 & 2

## Mapping ตามสัปดาห์

| Week | Topic | EDA | Model |
|---|---|---|---|
| 1 | Financial time series & Stylized Facts | Returns, distribution, ACF | Time-series baseline |
| 2 | ARCH/GARCH | ARCH diagnostics | GARCH |
| 3 | GARCH variants / vol toolbox | Volatility analysis | EGARCH/GJR/HAR |
| 4 | Cointegration / Stat Arb | Spread diagnostics | Pairs trading |
| 5 | KNN/SVM | Feature / label EDA | Classification |
| 6 | Ensemble / Clustering | Regime EDA | Forest/Boosting/Clustering |
| 7 | Backtesting / real-time | Cost and leakage audit | Event-driven backtester |
| 8 | Project 1 | Strategy research report | Trading system |
| 9 | Options / Greeks | Chain/Greeks exploration | BSM/numerical pricing |
| 10 | Vol smile / local vol | IV surface | Surface/local-vol fitting |
| 11 | VaR/ES/Monte Carlo | Tail/risk diagnostics | Risk forecasting |
| 12 | Mean–Variance | Correlation/covariance | Portfolio optimizer |
| 13 | Black–Litterman | View/weight sensitivity | BL posterior |
| 14 | Agentic AI | Evidence review | Multi-agent research |
| 15 | Project 2 | Applied risk/portfolio report | Integrated investment system |

## Recommended workflow
`Data ingestion → EDA → hypothesis → model → walk-forward evaluation → signal & risk → backtest → monitoring`

Use the EDA volume first to establish evidence. Then use Models volume to implement and validate. Each contains formulas, practical cautions, code examples and checks.
