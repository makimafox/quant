# Phase 19.5 — Gate Repair and Controlled G1 Replay

**Date:** 2026-11-08 (Asia/Bangkok)  
**Decision:** `FIX_VALIDATED_G1_REPLAY_NEGATIVE`  
**Evidence label:** `UNVERIFIED_EXPLORATORY_REAL` · `NOT VALIDATED / NOT FOR TRADING`

## Finding

The repaired, train-only Pearson gate changed the *interpretation* of the historical Phase 19.3 gate table: undefined constant-pair correlations are now excluded, and candidates without any valid parent comparison are marked `NOT_COMPARABLE`. It did not produce a G1 candidate that passed all frozen inner-selection conditions. All 54 G1 candidate × model family × horizon × outer-fold identities were accounted for; 30 were comparable and evaluated, 24 were not comparable and skipped before candidate model fitting, and none was redundant. No candidate was selected in any of the nine outer folds. Therefore this replay produced **no outer candidate forecasts, QLIKE comparisons, or confidence intervals**. This is not evidence that any candidate failed on outer predictive performance; outer candidate scoring was never reached.

The historical Phase 19.3 result remains unchanged: its 0/54 result came from the old gate behavior and is retained as historical evidence. Phase 19.5 is a separately frozen replay under the repaired gate.

## Frozen source and protocol

- Empirical X and Y came only from the existing read-only PostgreSQL `market_prices` XAUUSD snapshot. The snapshot contained 2,076 daily rows from 2016-11-06 through 2024-11-19, with exclusive cutoff 2024-11-20. Canonical row SHA-256: `0e3488d253902f3dde22d898d68abdef498277b3f01db46c9785388ee097d350`.
- The warehouse read used the existing Phase 19.3 loader in a read-only `REPEATABLE READ` transaction. It verified row count, dates, OHLC validity, source labels, and the exact canonical data digest before feature preparation.
- Protocol **19.5 v1.0.0** was frozen before the empirical read. Protocol SHA-256: `8dd42a41cbca1d4b92c74f15528ed4dd7a307bfe555f4c575a6473ab6cc723c1`. It fingerprints the parent protocols and 12 frozen artifacts, as well as seven implementation files. The protocol states no empirical scoring had occurred at freeze.
- Git HEAD recorded in the run: `9e5454c07abad349c7e9669c8c08474fc9e5a970`. The manifest also records the protocol checksum, code fingerprints, and source snapshot hash.
- Owner-provided academic research permission was used as the project owner's authorization statement; this is not independently authenticated vendor documentation. No raw observations or per-origin prediction rows were persisted.

## Frozen evaluation contract

The replay retained the Phase 19.2/19.3 contract: G1 features `downside_gap_sq=max(-g_t,0)^2`, `downside_gap_range=max(-g_t,0)*q_t`, and `downside_body_range=max(-b_t,0)*q_t`, where `g_t=log(O_t/C[t-1])`, `b_t=log(C_t/O_t)`, and `q_t=log(H_t/L_t)`. Parent features were `log_gap`, `log_body`, `log_range`, `squared_return`, and `realized_variance_5`. Horizons were 1/5/20; target `RV[t,h]=sum(r[t+j]^2, j=1..h)`; three expanding outer folds; two inner folds; closed-interval label purging; and zero additional embargo. Ridge and ElasticNet used alpha values `[0.01, 0.1, 1, 10, 100]`; ElasticNet also used L1 ratios `[0.2, 0.5, 0.8]`. Each fit applied train-fold median imputation and standardization, with log-variance target and exponentiated, clipped positive forecast. EWMA(0.94), QLIKE, 10,000-replicate block bootstrap, frozen seed rules, and the 108-test familywise correction were preserved.

The repaired gate uses only the two inner-training partitions and the strict rule `max(abs(Pearson)) < 0.95`. Each parent/candidate pair uses its jointly finite training rows; constant/near-constant or insufficient pairs remain undefined and are excluded. If no comparable pair exists across the frozen parent set and inner folds, the result is `NOT_COMPARABLE` and model fitting is skipped. The evaluator retains the same fold rows and applies the frozen train-only median imputation to missing feature entries. This pairwise-correlation behavior and evaluator-imputation behavior are distinct parts of the frozen procedure.

The prepared empirical arrays and folds were recomputed from the validated source frame and matched exactly. Outer forecast origin IDs and horizon-end target values were checked against the prepared eligible rows. The evaluation remained G1-only; G2 and G3 were disabled.

## Gate and inner-selection results

There are 27 unique candidate × horizon × outer-fold geometries, each represented for two model families in the 54-row identity ledger:

| Candidate | h=1 outer folds 1/2/3 | h=5 outer folds 1/2/3 | h=20 outer folds 1/2/3 |
|---|---|---|---|
| `downside_gap_sq` | NOT_COMPARABLE / NOT_COMPARABLE / COMPARABLE | NOT_COMPARABLE / NOT_COMPARABLE / COMPARABLE | NOT_COMPARABLE / NOT_COMPARABLE / COMPARABLE |
| `downside_gap_range` | NOT_COMPARABLE / NOT_COMPARABLE / COMPARABLE | NOT_COMPARABLE / NOT_COMPARABLE / COMPARABLE | NOT_COMPARABLE / NOT_COMPARABLE / COMPARABLE |
| `downside_body_range` | COMPARABLE / COMPARABLE / COMPARABLE | COMPARABLE / COMPARABLE / COMPARABLE | COMPARABLE / COMPARABLE / COMPARABLE |

Across the 54 model-family identities: **30 COMPARABLE, 24 NOT_COMPARABLE, 0 REDUNDANT**. The 24 not-comparable rows are the two gap candidates in outer folds 1 and 2 across three horizons and two families. In those geometries, the candidate was constant or near-constant in the available inner-training pairs, leaving no valid pair to compare. In outer fold 3, each gap candidate had five valid pairs out of ten parent × inner-fold pair checks; all valid maxima were below 0.95. The body-range candidate had at least one valid pair for all 18 identities and all maxima were below 0.95.

The 30 comparable identities received inner-only evaluation. All had coverage at least 95% (30/30). Criterion pass counts, which overlap, were:

| Frozen inner criterion | Identities passing |
|---|---:|
| Mean QLIKE delta below 0 vs parent | 7/30 |
| Mean QLIKE delta below 0 vs EWMA | 4/30 |
| 108-family upper interval below 0 vs parent | 1/30 |
| 108-family upper interval below 0 vs EWMA | 2/30 |
| Both inner folds improve vs both references | 1/30 |
| **All continuation criteria together** | **0/30** |

The saved Phase 19.3 summaries had also shown 0/30 passing all repaired-gate continuation criteria before this replay. The replay recomputed these conditions; it did not copy the saved summary as a replacement for scoring.

## Gap-feature non-estimability diagnosis

The prior Phase 19.4 conditional study's six gap-feature × horizon comparisons were non-estimable because the candidate response was constant in the first inner-training context for each outer fold, not because of a target/origin alignment defect. Its saved contexts showed training sample sizes of 60, 80, and 120 by horizon, no missing candidate response, and equality with `log_gap` in those contexts. Phase 19.4 Stage 3's `n_train` and `n_validation` fields were zero placeholders written after the residualizer exception; they are not sample counts.

In the Phase 19.5 replay, the corresponding gap geometries for outer folds 1 and 2 remained `NOT_COMPARABLE` at all three horizons. Their pair diagnostics show only constant/near-constant classifications (no valid Pearson pairs); fold 3 is comparable. This explains why the gap candidates could not be evaluated in 24 identities. No opens were fabricated or backfilled. Because the source is labeled daily and no authenticated session calendar is available, `g_t` is described as an **open-to-prior-close interbar discontinuity**, not asserted to be an economically meaningful overnight gap.

## Model fits, outer scoring, and reproducibility

- Inner candidate evaluations: 30; inner model fit calls: 1,200 (one sklearn estimator fit per configuration/inner fold/model variant, as defined in the run counts).
- Inner candidate/reference comparison units: 120 (30 evaluations × two references × two inner folds).
- Outer candidate selections: 0/9 outer folds; outer candidate model fits: 0; matched outer reference comparisons: 0; origin-key hashes for candidate predictions: 0.
- No outer interval exists for any candidate. The aggregate QLIKE interval plot was correctly omitted; the aggregate gate-status chart was saved.
- The full computation was repeated against the same in-memory prepared snapshot. Aggregate result hashes matched: `c00f8577506ebd0fa853102cb0fd027e71c78908a71c01cd106c9bace3f1b4e0` on both passes. This verifies deterministic same-snapshot computation, not a second independent PostgreSQL snapshot read.
- Run manifest verification passed for all five listed artifacts. The run has no raw-row export and no per-origin predictions.

## Verification and artifacts

- Tests: Phase 19.5 synthetic tests **13/13 passed**; Phase 19.2 gate tests **21/21 passed**; repository suite **395 passed, 1 skipped**. The skipped `CleanPipelineContractTests` provider integration remains disabled pending source-rights evidence.
- Static checks: Python compile, CLI `--help`, and `git diff --check` passed.
- Protocol and run folder: `reports/figures/2026-11-08_15-38-55_xauusd_phase19_5_gate_replay/`.
- Run artifacts: `runs/run_20261108T083934448996Z_000/` (`summary.json`, `gate_ledger.json`, `outer_fold_scores.json`, `outer_inference.json`, `gate_status_summary.png`, `manifest.json`).
- Runner: `src/quant/eda/phase19_5_gate_replay.py`; synthetic regressions: `tests/eda/test_phase19_5_gate_replay.py`.

## Limits and next action

This result validates the repaired gate and the controlled G1 replay procedure; it does not establish independent predictive validity, profitability, source-feed authenticity, or point-in-time availability. Historical PIT remains unverified, and all results remain `NOT VALIDATED / NOT FOR TRADING`. Do not resume G1 or run G2/G3 under this protocol. Any next feature/model search requires a materially distinct hypothesis and a separately frozen protocol before empirical scoring.
