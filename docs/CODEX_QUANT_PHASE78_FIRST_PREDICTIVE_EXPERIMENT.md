# Phase 78 — First Predictive Experiment Readiness

## Decision

`NO_ELIGIBLE_DATASET`. No empirical target was constructed, model was fit, or prediction was scored. Current internal warehouse records support descriptive research, but they do not establish the rights, point-in-time information, and evaluation isolation required by the Phase 74 execution gates.

## Evidence reviewed

- Phase 77 decision and independent audit: `RAW_DEPENDENCE_ESTABLISHED`, `HISTORICAL_DESCRIPTIVE_ONLY`, and `model_research_eligible: false`. The 12,706-row snapshot 787 cohort was a descriptive, read-only cohort; historical publication/availability times and source terms remain unverified.
- Phase 74 operation eligibility: descriptive operations are separately scoped; target construction, retrospective training and evaluation are blocked or unverified.
- Phase 73 PIT, rights/target eligibility, and evaluation-integrity evidence: no verified historical availability clocks, no operation-specific predictive rights, no authorized target contract, and no verified untouched historical interval.
- Phase 72 eligibility: its internal model runner and adapters exist, but for current candidate datasets gates G3/G4/G5/G7 are unknown and G6 fails due to exposure/integrity evidence. Software capability does not confer data-use permission.

Repository evidence was inspected without a new full-database scan. No newer verified authorization, PIT, target-construction, or exposure evidence was found that changes those gates. Phase 77’s new snapshot describes raw data quality and dependence only; it does not authorize predictive use or establish PIT timing.

## Frozen protocol

The first candidate task is five-observation realized-volatility forecasting on one eligible instrument from `public.market_prices`, with the target defined as the square root of the sum of squared next-five one-row close log returns. This is a protocol definition only; no values were computed. The frozen candidate comparison uses the existing Phase 72 runner, training-only mean and compatible EWMA baselines, and Ridge (`alpha=1.0`), followed by registered feature-family ablations. Primary metric is QLIKE on strictly positive volatility forecasts, calculated as mean(log(forecast variance) + realized variance / forecast variance), matching the existing Phase 72 implementation. MAE and RMSE are secondary. Non-finite or misaligned values and nonpositive forecasts fail metric evaluation; realized zero is allowed, with no post-hoc epsilon or clipping. Uncertainty is a paired moving-block bootstrap of chronological loss differences (block lengths 5, 10, and 20 rows; 2,000 replicates; 95% percentile interval; seed 78).

The specification hash is recorded in `research/quant/phase78/experiment_specification.json`. Dataset, instrument, snapshot, feature IDs, and split boundaries remain unset because no dataset passes eligibility. The final interval must have defensible exposure status; a previously exposed historical interval cannot be relabeled untouched. Splits must remain chronological and purge five target rows with a five-row embargo. All learned preprocessing remains training-only.

## Work completed

- Inspected the Phase 77 findings and current Phase 72–74 eligibility evidence.
- Prepared protocol-only experiment and ablation specifications; no fitting, target generation, or scoring occurred.
- Produced protocol figures for eligibility, experiment design, chronological split policy, and the research decision. No performance figures are warranted.
- Ran the scoped software and governance tests listed in the Phase 78 reproducibility manifest. Their results establish software behavior only, not dataset eligibility or predictive value.

## Resumption condition

Resume empirical work only after a reviewer can verify hash-bound evidence covering: (1) predictive training/evaluation and target-construction rights for the exact source and instrument; (2) authenticated availability/publication and revision timing for every feature dependency relative to the prediction cutoff; (3) an immutable, provenance-preserving snapshot and verified feature alignment; (4) a target contract and label-maturity rule; and (5) a defensible evaluation interval with complete exposure classification (or a separately authorized prospective process). Then rerun the Phase 74 G1–G7 checks and freeze exact dataset, feature IDs, split boundaries, and configurations before target construction. Do not infer any of these permissions from descriptive authorization.

## Limitations

This is a negative eligibility decision, not a negative predictive result. It says nothing about whether engineered features have incremental predictive value. Owner-attested authorization is not independent confirmation of provider terms. Observation dates and warehouse ingestion times do not prove when values were available to a forecaster. No empirical performance evidence or model audit exists.

Machine-readable evidence is in `research/quant/phase78/`; protocol figure provenance and hashes are in `reports/figures/phase78/figure_manifest.json`.
