# Independent EDA audit

**UNVERIFIED provenance: TradingView XAUUSD (OANDA-configured) daily close.**

Start with [Independent_EDA_Audit_Report.md](Independent_EDA_Audit_Report.md) or [Consolidated_EDA_Report.html](Consolidated_EDA_Report.html). Computations/reproducibility pass after corrections; critical historical information availability remains **NOT TESTABLE**, so forecasting clearance is **NOT CLEARED**. The CPI/COT contemporaneous predictive-use criterion is **FAIL**, while their explicitly timing-unverified retrospective EDA is retained.

Audit scripts do not import the stages' calculation functions for independent verification. They read source snapshots and compare manual/independently reconstructed results with stage artifacts. All writes are inside EDA/. No original data/pipeline/warehouse changes or forecasting models.

From repository root:

```powershell
# Recompute independent checks using existing corrected stage artifacts:
.venv/Scripts/python.exe -B EDA/Audit/independent_audit.py verify
# Execute saved notebooks in distinct clean kernels (A, then B, then C):
.venv/Scripts/python.exe -B EDA/Audit/reproduce_notebooks.py
# Recheck after execution, then build the consolidated audit:
.venv/Scripts/python.exe -B EDA/Audit/independent_audit.py verify
.venv/Scripts/python.exe -B EDA/Audit/consolidate_audit.py
```

The one-time `baseline` command refuses to overwrite the original archive. Preserve `Original_Deliverables.zip`, `Pre_Audit_Source_Hashes.json` and `Before_Corrections_*` as historical evidence. Existing stage verification JSON/manifests describe earlier execution snapshots; this directory's independent checks and fresh-kernel records govern the audited revision.

The consolidated HTML links the corrected stages' existing figures; keep the EDA directory structure when sharing it. For pre-correction reproduction, extract the original archive into a separate copy, never over the corrected working tree. Dependencies use the current project virtual environment; versions are captured in `Audit_Environment.json`.
