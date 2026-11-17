# Gold EDA

## Additional feature exploration, November 2026

- [Actual cleaned-data inspection and external research review (Thai HTML)](../../reports/figures/2026-11-17_gold_data_research_review/Gold_Data_Research_Review_TH.html) — actual sample rows, source gaps, 22 external pages/documents, and 12 project-only exploratory prototypes; [methods](../../reports/figures/2026-11-17_gold_data_research_review/README.md).
- [Gold yearly distributions, relationships, units, and 54 explained features (Thai HTML)](../../reports/figures/2026-11-17_gold_yearly_distribution/Gold_Yearly_Distribution_Features_TH.html) — 13 new figures and a 10-step explanation; [methods and artifacts](../../reports/figures/2026-11-17_gold_yearly_distribution/README.md).
- [Gold feature timing audit (Thai HTML)](../../reports/figures/2026-11-16_gold_timing_audit/Gold_Feature_Timing_Audit_TH.html) — release-calendar evidence and conditional clock scenarios.
- [Gold feature code and correlation review (Thai HTML)](../../reports/figures/2026-11-17_gold_feature_review/index.html) — explains all 75 features in `gold.py`, their data coverage, same-session factor correlations, redundant pairs, and timing limits.

These additions use the current cleaned snapshot through 24 September 2026. They are descriptive explorations and conditional timing sensitivity analyses; they do not certify historical availability, establish causation, or provide model training results. The historical audit context below is preserved.

**UNVERIFIED provenance: TradingView XAUUSD (OANDA-configured) daily close.** Historical external availability remains **NOT TESTABLE**; CPI/COT predictive availability is **FAIL**. Forecasting clearance remains **NOT CLEARED**.

Open [Gold_EDA_Final.ipynb](Final_Report/Gold_EDA_Final.ipynb) first for the audited synthesis. For the analytical workflow, follow Data Quality, Time Series, then Relationships.

| Previous folder | Current folder | Contents and notebook |
|---|---|---|
| `Stage_A/` | [Data_Quality/](Data_Quality/) | Data understanding, quality, timestamps, Sunday exclusions and distributions. [Gold_Data_Quality.ipynb](Data_Quality/Gold_Data_Quality.ipynb) |
| `Stage_B/` | [Time_Series/](Time_Series/) | Sessions, returns, rolling statistics and statistical diagnostics. [Gold_Time_Series.ipynb](Time_Series/Gold_Time_Series.ipynb) |
| `Stage_C/` | [Relationships/](Relationships/) | External-variable alignment, correlations and forecasting readiness. [Gold_Relationships.ipynb](Relationships/Gold_Relationships.ipynb) |
| `Final/` | [Final_Report/](Final_Report/) | English report, synthesis notebook, handover and [Thai translations](Final_Report/Thai/README_TH.md). |
| `Audit/` | [Audit/](Audit/) (unchanged) | Independent checks, limitations, dictionaries and [audit report](Audit/Independent_EDA_Audit_Report.md). |
| — | [output/](output/) | Compendium PDFs, report PDFs and the Phase 16 presentation. |

The immutable pre-correction archive [Original_Deliverables.zip](Audit/Original_Deliverables.zip) is unchanged, including historical member names. The mapping above is the intentional exception to the search for obsolete names. Audit scripts resolve archive member names to the current layout. No archived figures are used in current reports.

Run from the repository root:

```powershell
.venv/Scripts/python.exe -B EDA/Audit/reproduce_notebooks.py
.venv/Scripts/python.exe -B EDA/Audit/consolidate_audit.py
.venv/Scripts/python.exe -B EDA/Final_Report/execute_final.py
.venv/Scripts/python.exe -B EDA/Final_Report/Thai/execute_thai.py
.venv/Scripts/python.exe -B EDA/verify_layout.py
```

The rename changes names, navigation and integrity metadata only. Results, source dates, conclusions and unresolved decisions are retained. Current manifests are regenerated after execution; the archive remains the historical baseline. No source data, pipeline, warehouse or project notebooks outside EDA are modified.
