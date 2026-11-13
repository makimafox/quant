# Phase 19.4 — Feature Redundancy and Conditional Information Audit

**Decision: `FIX_GATE_OR_ALIGNMENT_BUG`**  
**Classification:** `UNVERIFIED_EXPLORATORY_REAL`  
**Claim status:** `NOT VALIDATED / NOT FOR TRADING`

## Scope and data

This bounded academic research phase used the existing PostgreSQL warehouse as its only empirical source, with read-only access. Owner authorization was already provided and is recorded as an owner attestation, not independently authenticated vendor evidence. The frozen source snapshot contains 2,076 daily XAUUSD observations from 2016-11-06 through 2024-11-19, with exclusive cutoff 2024-11-20 and canonical row SHA-256 `0e3488d253902f3dde22d898d68abdef498277b3f01db46c9785388ee097d350`. Raw rows and matched per-origin predictions were not persisted. Synthetic data was used only for software tests. Historical point-in-time availability remains unverified; no holdout, independent validation, or trading claim is made.

Frozen Phase 19.4 protocol and pre-score amendments are in the run folder. Stage 1 reconstructed all 54 Phase 19.3 identities and matched every recorded maximum exactly; 270 candidate-parent-inner-context pair attributions were emitted. Stage 2 used only the exact inner-training contexts. The historical Phase 19.3 finding remains **0/54 passed the correlation gate**, with no candidate proceeding to outer scoring; G2/G3 were not run.

## Why the frozen gate failed

All 54 historical maxima were 1.0 because the Phase 19.2 implementation converted undefined Pearson correlations for zero-variance pairs to a numeric `1.0` and used the same value when no valid correlation existed. In the reconstructed attribution, each identity’s winning statistic was a constant-pair fallback in inner fold 1. This is not evidence that all candidates were direct duplicates. Across nonconstant pairs, maximum absolute Pearson values were 0.179–0.880, below the frozen 0.95 threshold. The gap-square and gap-range candidates were near rank-equivalent when nonconstant (Spearman approximately 0.999998 in one eligible context) but were constant in most early contexts. No insufficient-N pair caused the historical fallback.

This is a verified gate implementation defect/metric ambiguity: an undefined statistic was interpreted as observed perfect correlation. The original Phase 19.3 result is preserved and has not been retroactively changed.

## Conditional diagnostics

The frozen Stage 2 trigger was met by `downside_body_range`, so the predeclared all-or-none nine-question Stage 3 family was run. Training residual-variance fractions for this candidate had medians 0.08637, 0.08661, and 0.07735 at horizons 1, 5, and 20. The two gap candidates had too few eligible nonconstant contexts and all six of their forecast comparisons were unavailable due to degenerate residualization; unavailable means non-estimable, not a win.

Only `downside_body_range` produced valid matched comparisons across three outer development folds. Augmented-minus-parent mean QLIKE deltas were +25.44059 (h=1, n=1,873), +0.0019635 (h=5, n=1,801), and +0.0357749 (h=20, n=1,645); positive means worse augmentation. Corresponding medians were −0.0001272, +6.85e-7, and +0.0000510. The Bonferroni familywise intervals were [−262.9083, 389.8801], [−0.005103, 0.007064], and [−0.02682, 0.16431]. Centered bootstrap p-values were 0.827834, 0.310938, and 0.228754; Holm-adjusted p-values were 1.0 for all three. Intervals cross zero and results are adaptive development diagnostics. No stable conditional forecast benefit was established. The very large h=1 mean is highly tail-driven; the top positive 1% contributes 99.93% of positive delta.

Same-snapshot recomputation matched associations, paired summaries, and in-memory matched prediction hashes. Shuffled-label and future-bar perturbation controls passed in synthetic-only software tests; these controls do not prove empirical leakage absence.

## Post-run correction and verification

`evaluate_candidate_inner` now excludes constant/insufficient pairs from Pearson maxima, records comparable and invalid pair counts, and returns `NOT_COMPARABLE` when no valid pair exists. The generation selector fails closed on `NOT_COMPARABLE`. Regression tests cover a constant candidate and a constant parent. This is a post-run correction only: no empirical Phase 19.3 or Phase 19.4 rerun was made, and the historical 0/54 ledger remains untouched.

Stage 3 is reproducible through `PYTHONPATH=src python -m quant.eda.phase19_4_conditional --run-stage3` (the frozen runner intentionally refuses a second write once scores exist). Stage 1/2 can be rerun via `PYTHONPATH=src python -m quant.eda.phase19_4_redundancy`; saved aggregate plots can be regenerated with `--plots-only`. All empirical artifacts carry exploratory/non-trading labels; `manifest.json` inventories every run file by byte size and SHA-256. The corrected residual-variance plot reports undefined counts in a separate strip and keeps the plotted ratio scale at or above zero.

Focused verification: Phase 19.2 tests 11 passed; Phase 19.4 conditional tests 10 passed; Python compilation passed. See the run folder for protocols, gate attributions, conditional tests, paired losses, reproducibility record, post-run correction note, figures, and manifest. PIT status remains unverified.
