# Time Series — gold time-series diagnostics

**UNVERIFIED provenance | TradingView XAUUSD (OANDA-configured) daily close.**

Open `Gold_Time_Series_Report.html`, the executed notebook or `Time_Series_Findings.md`. All outputs are separate from Data Quality. Source data and Data Quality files are protected by before/after SHA-256 checks.

Reproduce from repository root:

```powershell
.venv/Scripts/python.exe -B EDA/Time_Series/execute_time_series.py
```

Dependencies use the existing project environment plus the notebook-execution packages installed for Data Quality. Exact analysis versions appear in `Time_Series_Results.json`. The runner regenerates only its own Time Series outputs. No pipeline, warehouse, source-date, dependency-file or Data Quality modifications.

Mapping: preserve source date; derive next local calendar date at 17:00 America/New_York. This accepted analytical convention is not authenticated historical close or publication time. The exceptional Thanksgiving timestamp is retained. Inspect separate elapsed UTC hours and calendar-day intervals. Return formulas use consecutive native observations without imputation or resampling. Null initial return and incomplete rolling-window prefixes are intentional.

Tests: ADF/KPSS, ACF/PACF, Ljung–Box, ARCH-LM. Rolling price and log-return means/sample SD: 20/60/252 observations; no annualization. Optional formal break, calendar-effect and block-bootstrap tests are not run. No forecasting model, final target or external feature relationships. Awaiting Time Series review before Relationships.
