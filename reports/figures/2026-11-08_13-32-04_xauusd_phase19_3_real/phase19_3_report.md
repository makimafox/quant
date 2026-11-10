# Phase 19.3 — Real PostgreSQL Feature Evolution

## Outcome

G1 completed on the frozen PostgreSQL snapshot. No G1 candidate passed all frozen inner-fold advancement rules, so G2 and G3 were not run. The empirical stop is the prescribed evolution stop, not a source or permission block.

- Rows: 2076 (XAUUSD, daily; 2016-11-06 through 2024-11-19)
- Canonical source SHA-256: `0e3488d253902f3dde22d898d68abdef498277b3f01db46c9785388ee097d350`
- G1 candidate/family evaluations: 54 across 3 horizons × 3 outer folds × 3 candidates × 2 model families
- G1 advances: 0
- G2/G3: not run because no G1 candidate passed
- PIT: unverified; daily date labels do not establish completed-bar or label-availability clocks

## G1 Gate Counts

Counts are out of 54 candidate/family evaluations; each rule must pass together for advancement.

| Inner gate | Passed |
|---|---:|
| coverage ge 95 | 54 |
| max abs correlation lt 095 | 0 |
| mean delta parent negative | 7 |
| mean delta ewma negative | 12 |
| familywise upper parent negative | 1 |
| familywise upper ewma negative | 5 |
| both inner folds improve vs both | 1 |

The binding gate was train-only candidate/parent redundancy: 0/54 evaluations were below the frozen 0.95 correlation limit. Separately, 1/54 had a negative familywise upper interval against the parent, and 1/54 improved against both references in both inner folds; no evaluation passed every gate.

## Metrics and interpretation

Matched outer-fold parent Ridge and EWMA forecasts and QLIKE losses are included in `matched_predictions.csv` and `matched_losses.csv`. No candidate cleared G1, so there are no selected-candidate outer predictions and no outer candidate-vs-reference paired comparison. The 54 inner candidate/family evaluations retain paired QLIKE deltas and familywise moving-block bootstrap bounds in `candidate_generation_ledger.json`; those are tuning diagnostics, not independent validation.

Results are exploratory and development-only. They do not establish independently validated predictive performance or trading profitability. Owner-provided PostgreSQL research authorization was recorded in the frozen protocol and was not independently verified against vendor documentation.

## Reproducibility artifacts

`protocol.json`, `data_snapshot.json`, matched prediction/loss CSVs, fold/evolution ledger, QLIKE figure, `reproducibility_check.json`, and `manifest.sha256` are retained in this run directory. A repeated full run reproduced the predictions, losses, fold ledger, candidate ledger, comparison file, and figure byte-for-byte. Raw warehouse rows were not written to disk.
