# Phase 19.2 — Bounded Feature and Model Evolution

**Decision:** `EMPIRICAL_TUNING_BLOCKED_SOURCE_USE`  
**Canonical run:** [`2026-11-08_12-42-44_phase19_2_evolution`](../../reports/figures/2026-11-08_12-42-44_phase19_2_evolution/)  
**Empirical generations scored:** 0 of 3; no market model was trained in this phase.

## Evidence carried forward

- Phase 11 G1 generated six candidates and recorded 18 candidate/horizon trials. Fifteen were rejected by the train-fold redundancy guard; the sole scored candidate was inconclusive, no feature was selected, and the project checkpoint explicitly stopped G2/G3 absent a distinct research question.
- Phase 15.3 remains the latest matched continuous-variance comparison. Fixed EWMA(0.94) had the lowest pooled QLIKE at h=1, 5 and 20. This Phase 19.2 plan does not overwrite those outcomes or claim that a new feature fixes them.
- Phase 15’s related downside-share experiment used a different future-risk classification target. Its augmented logistic Brier gain over the base model was 0.000616 with a moving-block interval spanning zero (−0.000890 to 0.002064), adjusted p=1.0, and gains in only two of three folds. This is a reason for caution about related downside-asymmetry ideas, not evidence for the new candidates.
- Phase 19.1 implemented the gated offline training seam but did not access warehouse rows or produce empirical scores because the same source-use permission remained unresolved.

## Hypothesis and bounded candidates

The fixed parent panel already includes signed overnight gap, signed daily body, daily log range and total-variance features. The testable hypothesis is narrower: **the interaction between downside overnight gaps or bearish bodies and contemporaneous daily range may add information about future variance beyond the signed components and total range.** This OHLC interaction was not among the six Phase 11 close-derived G1 definitions. It is a hypothesis motivated by the recorded OHLC panel; it has no demonstrated predictive value. The related downside-share result is explicitly treated as a caution and potential redundancy.

The protocol predefines at most three generations and three candidates per generation:

| Generation | Candidate definitions |
|---|---|
| G1 | `max(-gap,0)^2`; `max(-gap,0) × log_range`; `max(-body,0) × log_range` |
| G2 | Five-observation means of each G1 value |
| G3 | Five-observation downside-gap and bearish-body interaction shares normalized by recent total close-return variance or range energy, with fixed epsilon |

All inputs are existing daily OHLC rows. Each candidate has a recorded formula, parents, lookback, hypothesized mechanism and failure modes in the run's feature catalog. Rolling features preserve warm-up missingness. The assumed origin is after completed bar t; every dependency ends at or before t; target RV begins at t+1 for h=1/5/20.

## Frozen selection protocol

The protocol caps the search at nine definitions, with Ridge and ElasticNet only, using the Phase 19.1 grids (five Ridge alphas; fifteen ElasticNet alpha/l1-ratio combinations). Nested expanding chronological evaluation uses three outer folds and two inner folds with label-end-aware purging. A candidate’s generation and model family are selected only from inner results inside that outer training partition. The selected procedure would be refit on outer training and scored once on that outer validation fold; outer outcomes must not design later generations.

Advancement requires at least 95% inner-fold coverage, maximum absolute train-only correlation below 0.95 to the current parent panel, a negative paired mean QLIKE delta and familywise upper interval below zero versus both the current parent model and EWMA(0.94), and improvement in both inner folds. Otherwise that outer partition stops with no selected feature. The full familywise budget is 108 model/candidate/horizon/reference comparisons, with dependence-aware circular moving-block intervals. Candidate-minus-reference deltas are reported so negative favors the candidate. A result would remain development-sample evidence only.

## Source gate and outcome

The source gate used the saved Phase 18 warehouse lineage and source-use checkpoint. XAUUSD is TradingView-labeled daily data; warehouse schema does not record permission, and project documentation still has no separate ML train/test authorization. The required hash-verified, scoped authorization record and evidence file were absent. The command stopped before any warehouse loader or observation access.

All nine definitions are recorded as `NOT_RUN_SOURCE_GATE`. There are no empirical fold definitions, selected parameters, predictions, metrics, figures or model claims in this run. The exact permission evidence needed is written provider authorization or institutional terms/review explicitly covering ML training and testing on TradingView-labeled XAUUSD, with scope and evidence-file hash recorded in `docs/source_use/xauusd_ml_authorization.json`. Synthetic verification is software-only and does not clear this gate.

## Verification and limitations

The command `PYTHONPATH=src python -m quant.eda.phase19_2_feature_evolution --run` wrote the frozen protocol, feature catalog, candidate ledger, source gate, run summary and manifest. The `SYNTHETIC_TEST` fixture checked nine causal feature formulas and a future-perturbation prefix; no synthetic market metrics were reported. Nine focused tests passed, covering candidate budgets/parentage, causal and repeatable features, inner-only advancement, train-only preprocessing, exact-key joins and target checks, label purging, reproducibility, and source-gate non-access. Module compilation, artifact hashes and `git diff --check` passed.

Source clocks remain unauthenticated; this does not establish Verified PIT, independent validation, profitability, or trading readiness. The planned comparisons reuse an already inspected development sample and should be interpreted as exploratory even if permission is later documented. Any future empirical execution requires fresh source evidence and protocol review; it must retain all prior negative results and stop after this fixed search budget.
