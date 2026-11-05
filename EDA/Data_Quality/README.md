# Data Quality — TradingView XAUUSD

**UNVERIFIED provenance: TradingView XAUUSD (OANDA-configured) daily close.** Expected USD/troy ounce; unit, quote basis, historical feed and session-close availability remain unverified.

Open `Gold_Data_Quality_Report.html` or the executed `Gold_Data_Quality.ipynb`. CSV outputs contain native-grain summaries and explicitly labeled audit diagnostics. The hypothetical next-calendar-date column is not a corrected source date and was not used to join observations.

Reproduce from repository root:

```powershell
.venv/Scripts/python.exe -B EDA/Data_Quality/execute_data_quality.py
```

The runner regenerates only its own Data Quality artifacts under `EDA/`. Dependencies: pandas, numpy, matplotlib, seaborn, scipy, sqlalchemy, psycopg2, nbformat, nbclient and ipykernel; exact core analysis versions are recorded in `Data_Quality_Results.json`. Notebook runtime dependencies were added to the local virtual environment; no dependency/lock files were edited. No statsmodels tests run in Data Quality.

`data_quality_analysis.py` performs modular analysis. `execute_data_quality.py` creates and executes the notebook, checks outputs against report data, checks figure references, and confirms source hashes. `Data_Quality_Verification.json` records execution checks. Live SQL reconciliation enforces PostgreSQL read-only transactions; credentials are never written to artifacts.

Eight charts cover native coverage, nulls/exclusions, timestamp hypothesis, gold histogram/KDE/boxplot, external market distributions, macro distributions, weekly COT distributions and annual gold level boxplots. Gold level IQR flags are descriptive, not cleaning recommendations. Calendar-grid absences remain unclassified until historical holidays/session rules are verified.

Time Series (time-series diagnostics) and Relationships (relationships/readiness/final synthesis) have not run. Awaiting user review.
