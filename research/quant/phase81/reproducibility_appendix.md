# Reproducibility Appendix

## Scope and evidence classes

This appendix describes how to reproduce or verify the analyses reported in the Phase 81 manuscript. It does not assert that all source rows remain available for exact replay. Numerical findings are empirical descriptive analyses unless identified as software verification or protocol-only. Phase 79's synthetic fixtures test software behavior and are not market observations.

## Warehouse snapshots and coverage

Phase 80 used `quant_warehouse`, PostgreSQL snapshot `787:787:`, in a `REPEATABLE READ READ ONLY` transaction. Its catalog scope was schema `public`, with five relations enumerated and fingerprinted: `market_prices` (12,706 rows), `macro_indicators` (6,380), `cot_positioning` (522), `quant_daily_features` (2,068), and `view_gold_eda_daily` (2,068). The market cohort matches Phase 77's registered fingerprint `fa84bb9e1c77d22d0e0048f1cfc9e9c126df25f5e2e44c3a385a81186851089c`. The five relation hashes, ordered query keys, row counts, transaction metadata, and evidence hashes are recorded in `../phase80/snapshot_manifest.json` and `../phase80/warehouse_inventory.json`.

Do not merge the Phase 80/77 `787:787:` cohort with frozen feature matrices at `783:783:` as if they were a single snapshot. Phase 77 reports that frozen raw OHLC rows are unavailable for exact historical replay. Phase 80 persists no source rows. Exact replay of those raw-observation analyses therefore requires access to a source that reproduces the recorded snapshot, row counts, and fingerprints; otherwise the archived results and hashes are verifiable, but source-row replay is not.

## Feature definitions

For positive closes, native-row log return is `r_t = log(C_t / C_{t-1})`. For a trailing window of `W` returns, directional balance is `D_{t,W} = (1/W) sum_{j=0}^{W-1} sign(r_{t-j})`, with zero returns contributing zero. Path efficiency is `E_{t,W} = abs(log(C_t/C_{t-W})) / sum_{j=0}^{W-1} abs(r_{t-j})`, undefined for a zero-length path. Realized volatility is `RV_{t,W} = sqrt(sum_{j=0}^{W-1} r_{t-j}^2)` (the Phase 80 comparator uses `W=20`). Full dependency history is required; missing dependencies remain missing. Adjacent rolling endpoints share most of their input rows, so window overlap mechanically induces dependence.

Macro dynamics use adjacent native observations: first differences for DFF and DFII10 and adjacent-month percentage change for CPIAUCSL. Direction is the trailing mean of signs of these changes; volatility is the population standard deviation of native changes. The COT noncommercial spread composition is `noncomm_spread / (noncomm_long + noncomm_short + noncomm_spread)` for each report row. Report dates are not release or first-availability timestamps.

The canonical registry descriptors use version and semantic version `1.0.0` for `price_directional_balance_20`, `price_path_efficiency_20`, `realized_volatility_20`, `macro_change_directional_balance_20`, and `cot_noncommercial_spread_share`. Registry SHA-256 is `dfe70f6b010834be372e89ec3e1ea22abbc6cd8e4701c9e45c2eabc9602edcef`. The registry points to frozen matrices at `783:783:` for descriptor provenance; the Phase 80 formula checks apply the same defined transformations to the newer `787:787:` observations and do not imply those matrices are one cohort. Implementation metadata and code are in `research/features/feature_registry.md` and `src/quant/eda/features/`. Phase 80 analysis code independently checked the relevant formulas against registered implementations; see `../phase80/worker_market.json`, `../phase80/worker_macro_cot.json`, and `../phase80/macro_cot_extended_analysis.json`.

## Statistical procedures

Correlations are pairwise Pearson estimates with pairwise finite sample counts. Phase 80 used circular moving-block resampling with 300 replicates and multiple block lengths as sensitivity intervals; these are conditional resampling summaries, not guaranteed confidence coverage under nonstationarity. No p-values or pooled cross-instrument estimates were used. Market analyses include 10/20/40-row parameter checks and chronological-half comparisons. Macro/COT block lengths reflect native cadence. These procedures establish neither causation nor forecastability.

## Predictive software and experiment status

The existing Phase 72/79 software supports training-mean, persistence, EWMA, and Ridge baselines, forecast horizons 1, 5, and 20, chronological evaluation, train-only preprocessing, and feature-family ablation. Phase 79's `software_verification.json` classifies its evidence as `SYNTHETIC_SOFTWARE_TEST`; it verifies runner contracts on synthetic fixtures only. No authorized empirical target was constructed and no empirical model was fitted, scored, or evaluated. Phase 78's evaluation audit records no eligible dataset and blocked/unknown predictive gates. No synthetic score may be reported as market forecasting performance.

## Reproduction and verification commands

With the repository's configured `.venv` and a database connection to the matching warehouse snapshot, the archived Phase 80 analyses specify these commands:

```bash
.venv/bin/python research/quant/phase80/inventory_warehouse.py
.venv/bin/python research/quant/phase80/analyze_directional_balance.py
.venv/bin/python research/quant/phase80/analyze_macro_cot_sensitivity.py
.venv/bin/python research/quant/phase80/build_coverage_artifacts.py
```

The analysis must be treated as non-replayed if the snapshot identity, row count, or fingerprint differs. Phase 77 provides a prior verified raw-cohort replay command at `research/quant/phase77/analyze_raw_dependence.py`; it also fails closed on cohort mismatch. Phase 79 tests documented in its verification record concern software contracts only and are not rerun for this submission.

## Figure provenance

The Phase 80 figure manifest `reports/figures/phase80/figure_manifest_v3.json` binds source artifacts and SHA-256 hashes to two empirical descriptive figure families, each in PNG, SVG, and PDF. PNG exports are recorded at 300 DPI. Phase 81 curation and any submission-copy hashes are recorded in `reports/figures/phase81/figure_manifest.json`; the selection rationale and limitations are in `phase81/figure_selection.json`. A copied figure retains its original empirical source cohort and snapshot; the Phase 81 export date does not change that provenance.

## Environment and limitations

Archived Phase 80 manifests record code, input, output, and artifact hashes. The Phase 80 snapshot manifest does not bind an exact package-lock or environment image, so the original execution environment cannot be independently reconstructed. The current repository verification environment observed on 2026-11-13 was Python 3.13.9, NumPy 2.3.5, pandas 2.3.3, SciPy 1.18.1, Matplotlib 3.11.2, and SQLAlchemy 2.0.52. The project declares Python >=3.13; dependency constraints are in `pyproject.toml`, and `uv.lock` has SHA-256 `390577fc763556c3cc373c06c61ac76f134ac30d2a14445dc7cc09e7cbb3a3f8`. This records the current verification environment, not an unsupported claim about the historical Phase 80 process. No frozen Phase 80 raw rows are archived. Provider rights, public redistribution rights, source-level historical availability, and release/revision clocks remain unresolved. The manuscript is an internal submission candidate pending external-sharing review.
