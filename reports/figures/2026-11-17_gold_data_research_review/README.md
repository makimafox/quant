# Gold actual-data and external-research review

Open [the Thai standalone report](Gold_Data_Research_Review_TH.html). It contains actual sample rows, data-sufficiency judgments, three embedded figures, twelve calculated project-only research prototypes, and a review of22 external pages/documents. This is descriptive research, not causal identification, validated feature selection, or forecasting-model training.

## Inputs and evidence

- Empirical inputs: existing cleaned market/macro/COT CSVs, plus the saved primary clock-scenario feature/availability matrices from the timing audit. The cleaned snapshot ends24 September2026. Three cleaned-file hashes match the preceding yearly EDA's recorded inputs.
- Docker: a read-only `docker ps` retry with socket access found the daemon unavailable. No live database query or Docker/Airflow start occurred. Warehouse documentation describes a different snapshot and is not mixed into these numerical results.
- External sources: used for feature ideas, metadata, and comparison of methods only. No external observations were imported into the empirical matrix; no external repositories or model checkpoints were executed. `external_source_review.json` records URLs, access date, review depth, project mapping and limitations. Review is not a full independent audit of each source. Some publisher full pages returned403, so the accessible abstract/indexed publisher excerpts are explicitly labelled as such.
- `actual_rows_first_last.csv` contains exact copied source rows in normalised display columns; original source dates are retained and are not publication dates. `extreme_rows_for_source_review.csv` is a review queue, not a declaration that those rows are errors.

## Prototypes and limitations

P01/P02/P03 fit a descriptive regression of past5-row Gold returns on the delayed/known DXY5, real-yield5 and SP5005 features. Each fit uses only the preceding120 Gold origins and requires100 complete rows plus full rank. It estimates a relation in the available-information context, not synchronous causal sensitivities. P03 is the current past-return residual from that prior-only equation. This does fit rolling explanatory equations; it does not train/evaluate a forecasting model. `rolling_transformation_fit_audit.csv` exposes each fit interval.

P04 conditions Gold strength on two known pressures. P05/P06 distinguish changes in COT category stocks and may both be true. They do not establish individual trade openings/closings. P07/P09 measure age from the previous timing audit's availability proxies, not authenticated feed receipt. P08 applies a deliberately unvalidated seven-calendar-day exponential e-folding to COT delta4;14 days is retained for sensitivity, with neither value optimised. P10/P11/P12 use completed Gold OHLC under the same unverified bar-clock assumption. P11 already exists in the repository's snapshot feature implementation. Other prototypes also extend familiar features; no novelty claim is made.

Fixed exploratory forward outcomes are next20-row Gold log return percent and next5-row daily RMS log-return percent. All future observations are excluded from feature construction. Within-year screens require the final outcome date to be in the origin year. Screens pool serially dependent, overlapping windows and are not independent test scores or multiple-testing-adjusted discoveries. Each annual sign summary requires100 pairs in a full year2017–2025. No unseen holdout is claimed, and zero/weak Pearson correlations do not rule out nonlinear effects.

No change was made to runtime `src/quant/features/gold.py`. No source CSV was altered. More feature columns are not automatically more source information. Claims that additional data may clarify missing channels are proposals, not measured incremental forecasting gains.

## Reproduce

From the repository root:

```sh
MPLCONFIGDIR=/private/tmp/quant_matplotlib .venv/bin/python -B reports/figures/2026-11-17_gold_data_research_review/analyze.py
.venv/bin/python -B reports/figures/2026-11-17_gold_data_research_review/build_report.py
.venv/bin/python -B reports/figures/2026-11-17_gold_data_research_review/verify.py
```

The analysis and report are local. Re-running them does not re-browse external pages. `manifest.json` records input/output hashes, code identity and fixed parameters. `verification.json` reports actual arithmetic/artifact checks, not independent research certification or predictive validation. The ZIP includes code and evidence tables.
