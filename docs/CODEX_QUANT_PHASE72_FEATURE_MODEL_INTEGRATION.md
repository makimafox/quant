# Phase 72 — Feature-to-Model Integration

**Status:** `PIPELINE_SOFTWARE_VERIFIED`.  
**Empirical research status:** `EMPIRICAL_EXECUTION_BLOCKED`. No empirical targets, model fits, predictions, or performance metrics are included in this phase report.

## Scope and evidence boundary

Phase 72 integrates the Phase 71 curated matrix and operation-scoped eligibility evidence with model adapters, fold-local preprocessing, chronological evaluation, and reproducibility outputs. The experiment runner defaults to dry-run eligibility inspection. Empirical execution requires passing evidence for each applicable gate and references for those claims. Missing feature availability or target timing is not inferred from observation dates.

Existing Phase 71 source observations remain `HISTORICAL_DESCRIPTIVE_ONLY`. Recorded evidence supports feature engineering and snapshot lineage (G1/G2). Historical PIT availability (G3), predictive-use authorization (G4), and target-construction eligibility (G5) remain unknown. The current evaluation interval has prior exposure (G6 fails); empirical model execution is therefore blocked (G7). Independent research audit (G8) is not applicable before an empirical evaluation exists.

## Implemented software

- Curated feature matrices remain source-, instrument-, and snapshot-scoped.
- Model adapters provide training mean, lagged-value persistence, ridge regression, logistic regression, and EWMA volatility behavior with target compatibility checks.
- Median imputation and optional scaling fit only on each training fold; feature schema is enforced at transform time.
- The walk-forward runner validates observation, feature-availability, prediction-cutoff, target-interval, realization, and label-availability times without substituting missing timestamps.
- Dry-run mode does not invoke data or target suppliers, preprocessors, or model adapters.
- Empirical mode checks the applicable gates and evidence references before invoking any supplier.
- Software-test fixtures are explicitly `SOFTWARE_TEST_ONLY`; fixture outcomes are not research results.

## Figures

The Phase 72 figure set is stored in `reports/figures/phase72/`. Protocol figures describe proposed software and temporal behavior; the eligibility matrix summarizes the recorded Phase 71/72 evidence. No chart depicts model performance.

- [Feature-to-model architecture](../../reports/figures/phase72/2026-11-12_phase72_feature_to_model_architecture_v4.png)
- [Temporal leakage boundaries](../../reports/figures/phase72/2026-11-12_phase72_temporal_leakage_boundaries_v4.png)
- [Model adapter compatibility](../../reports/figures/phase72/2026-11-12_phase72_model_adapter_compatibility_v4.png)
- [Research eligibility gates](../../reports/figures/phase72/2026-11-12_phase72_research_eligibility_gates_v4.png)
- [Experiment lifecycle](../../reports/figures/phase72/2026-11-12_phase72_experiment_lifecycle_v4.png)
- [Reproducibility lineage](../../reports/figures/phase72/2026-11-12_phase72_reproducibility_lineage_v4.png)

## Reproduction and verification

Run the Phase 72 figure generator from the repository root:

```bash
PYTHONPATH=src ./.venv/bin/python research/benchmarks/phase72/generate_figures.py
```

The machine-readable figure manifest records source and output hashes, UTC generation time, figure type, scope, configuration, interpretation, and limitations. The reproducibility manifest records the code and generated artifact hashes. Existing figure exports are reused only when provenance and all output hashes match; otherwise the generator preserves prior files and increments the version suffix.

The focused and regression suites passed **163 tests**. An independent read-only audit found no unresolved material software defects after a matrix-to-loaded-row provenance check was added. All six current PNG exports were visually inspected; the figure suite verifies PNG resolution, SVG/PDF export, and manifest hashes. See `research/benchmarks/phase72/software_verification.json` for the detailed record. These checks establish `PIPELINE_SOFTWARE_VERIFIED`; they do not establish `MODEL_VALIDATED` or grant empirical execution authorization.
