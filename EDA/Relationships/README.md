# Relationships — relationship analysis and forecasting readiness

**UNVERIFIED provenance | TradingView XAUUSD (OANDA-configured) daily close.**

Open `Gold_Relationships_Report.html` or the executed notebook. Read `Alignment_Methodology.md` and `External_Timing_Ledger.csv` before interpreting correlations. Actual historical availability is unknown; declared clocks are proxies, not point-in-time certification. CPI and COT remain monthly and weekly.

Reproduce from repository root:

```powershell
.venv/Scripts/python.exe -B EDA/Relationships/execute_relationships.py
```

The runner regenerates only its own Relationships artifacts. Dependencies use the existing project/notebook environment; versions are recorded in results JSON. `relationships_analysis.py` computes aligned changes/correlations and charts; `relationships_reports.py` renders the synthesis and readiness report. `Relationships_Verification.json` records notebook execution, recomputation, time-window and protected-file checks.

Native daily pairs sum fresh native additive returns/changes inside declared gold clock windows; no carries. Existing-wide sensitivity retains its source-date selection and carries. Shared-row comparisons control sample selection, not different native interval coverage/aggregation. Clock scenarios for DXY/rates are assumptions, not verified availability bounds. No iid significance or predictive claim.

Outputs include per-pair timing audits, Pearson/Spearman/sample counts/carry flags, native-frequency CPI/COT pairs, lag-0–5 coefficients with explicit units, rolling correlations/pair counts, alignment and clock sensitivity charts, dictionary, findings/recommendations and 1/5/20-session readiness discussion. Data Quality data-quality report is in `../Data_Quality/`; Time Series tests remain in `../Time_Series/`.

No forecasting model, final target or horizon. Optional block-bootstrap, structural-break and calendar-effect tests not run. Relationships stops for user review.
