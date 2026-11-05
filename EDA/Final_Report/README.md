# Final academic EDA and forecasting handover

**UNVERIFIED provenance: TradingView XAUUSD (OANDA-configured) daily close.**

**Forecasting NOT CLEARED. Availability NOT TESTABLE; CPI/COT same-reference-period predictive-availability FAIL.** One critical issue remains unresolved. The final package completes documentation, not leakage-free certification or forecasting readiness.

- [Academic report (HTML)](Gold_EDA_Final_Report.html)
- [Academic report (PDF)](Gold_EDA_Final_Report.pdf)
- [Executed final notebook](Gold_EDA_Final.ipynb)
- [Forecasting handover](Forecasting_Handover.md)
- [Executive summary](EDA_Executive_Summary.md)
- [Findings and recommendations](EDA_Findings_and_Recommendations.md)
- [Independent audit](Independent_EDA_Audit_Report.md)

The package includes 24 current corrected figures, 20 numbered tables with full-precision CSV companions, a data dictionary, data-quality report, audit checks/issues and a predictive eligibility gate. Archive images are never used. Keep figures/ and tables/ beside the HTML when sharing it; the PDF is standalone.

Reproduce from the repository root:

```powershell
.venv/Scripts/python.exe -B EDA/Final_Report/execute_final.py
```

Only this Final_Report/ directory is regenerated. build_final.py validates audited inputs, constructs one content model and writes documents; final_documents.py provides the handover; render_final.py produces HTML/PDF; execute_final.py runs a fresh-kernel notebook and verifies content, numbering, figures and upstream hashes. PDF generation uses ReportLab; visual rendering uses PyMuPDF because Poppler is not installed. Notebook dependencies are already part of the audited execution environment; PDF packages were added to the virtual environment without editing project dependency files.

Final_Verification.json records execution/content/preservation checks; PDF visual QA is recorded separately after rendering. No source, pipeline, warehouse or earlier stage/audit artifact is modified. No model or final target/horizon is constructed.
