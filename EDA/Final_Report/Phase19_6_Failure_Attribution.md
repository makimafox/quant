# Phase 19.6 — Feature Failure Attribution

**Decision:** `G1_DIAGNOSTICS_NEGATIVE`  
**Status:** retrospective inner-development diagnostics; no feature/model search, promotion, G2/G3, or outer candidate scoring.  
**Source:** read-only PostgreSQL warehouse; owner-provided academic-use authorization is recorded in `EDA_MISSION.md` as an attestation. No raw rows, per-origin losses, forecasts, labels, or credentials were persisted.

## Question and frozen scope

This phase explains the Phase 19.5 replay outcome without changing its criteria or historical result. It used the frozen 2,076-row XAUUSD snapshot (`0e3488d253902f3dde22d898d68abdef498277b3f01db46c9785388ee097d350`) and the 54 frozen candidate/family/horizon/outer-fold identities. The protocol and amendments are checksummed in the run manifest: protocol `84656c…7709`, A1 `b8c259…5032`, A2 `8922e9…7dc2`, A3 `350a8c…feb`. A3 records the zero-count reconciliation fix and strict saved-ledger key/size validation; it did not alter research criteria.

The successful run is `reports/figures/2026-11-08_16-01-49_xauusd_phase19_6_failure_attribution/runs/diagnostic_20261108T162910529978_000/`. The exact source snapshot hash matched Phase 19.5. The deterministic diagnostic digest was `8d50e8a2fd46b9108c64f2d308d21700b78b17683ea2eec038a0fbbbb2b9458d`; same-snapshot repeatability is recorded as identical.

## Findings

### Reconciliation and non-comparability

The frozen ledger has 54 unique identities: 30 `COMPARABLE`, 24 `NOT_COMPARABLE`, 0 `REDUNDANT`, and 0 selected. All 24 non-comparable identities carry the overlapping flags `CANDIDATE_CONSTANT`, `PARENT_CONSTANT`, `BOTH_CONSTANT`, and `NO_VALID_PAIR`. These flags are not mutually exclusive. Pair diagnostics show actual constant-vector cases with zero joint-mask loss: candidate and/or parent vectors have one unique finite value and zero variance. The diagnostics report no all-missing vectors, insufficient finite overlap, zero overlap, or numerical undefined cases. Thus the cause is non-estimability of Pearson comparisons for constant inputs, rather than missing data or an alignment failure. It is correct for the repaired gate to fail closed; `NOT_COMPARABLE` is not a finding of redundancy or forecast failure.

### Comparable identities and gate waterfall

All 30 comparable identities passed the frozen coverage threshold (≥0.95) and maximum absolute training-only correlation threshold (<0.95). The ordered cumulative waterfall was:

| Frozen gate | Marginal pass | Marginal fail | Survivors after gate |
|---|---:|---:|---:|
| Comparable | 30 | 0 | 30 |
| Coverage ≥0.95 | 30 | 0 | 30 |
| Max absolute correlation <0.95 | 30 | 0 | 30 |
| Mean paired QLIKE delta vs parent <0 | 7 | 23 | 7 |
| Mean paired QLIKE delta vs EWMA <0 | 4 | 26 | 2 |
| Familywise upper endpoint vs parent <0 | 1 | 29 | 0 |
| Familywise upper endpoint vs EWMA <0 | 2 | 28 | 0 |
| Both inner folds improve vs both references | 1 | 29 | 0 |

These are conjunctive gates. Marginal pass counts after the first loss gate do not imply the same identities pass later gates. First-failure counts are 24 `NOT_COMPARABLE`, 23 parent mean delta, 5 EWMA mean delta, and 2 parent familywise upper endpoint. No identity survives all gates. The waterfall reproduces the frozen Phase 19.5 outcome; the run created no outer candidate forecast or candidate confidence interval.

### Loss scale and tail sensitivity

The fixed saved configurations were recomputed on the exact two inner folds for 30 comparable identities; parity with saved inner values passed at absolute tolerance `1e-10`. Candidate forecasts were finite and strictly positive in the recorded checks. The pooled descriptive distribution contains 30,512 paired loss values per reference across identities and overlapping origins. These observations are strongly dependent and are not an independent-sample estimate.

With sign `candidate_minus_reference` (positive is worse), pooled mean/median delta was −2.4975/0 vs parent, and +36.4326/+0.000914 vs EWMA. The absolute largest 5% of values accounted for 99.989% of the absolute pooled parent delta and 98.628% of the absolute pooled EWMA delta. Removing those 5% by absolute magnitude changes the pooled means to +0.000200 and +0.06697 respectively. These tail-trimmed numbers are sensitivity descriptions only: no new inferential test or confidence interval was calculated, and trimming is not a replacement gate. The frozen familywise bounds remain the original Phase 19.5 inner-development results. Therefore the pooled negative mean against the parent is not evidence of a robust general improvement; it is highly tail-dominated, while EWMA's pooled mean is positive (worse).

### Alignment and timing

Target alignment audits passed for horizons 1, 5, and 20 against the frozen formula (sum of squared close log returns over `t+1…t+h`), checking 1,449, 1,465, and 1,487 development origins respectively. No outer validation labels were used. Saved fold contracts retain expanding chronological splits, closed-interval label purge, and no added embargo. Date spacing is reported as calendar spacing only: among 2,076 rows, 2,075 intervals had gaps of 1 day (1,653), 2 days (3), 3 days (400), or 4 days (19). Without an authenticated exchange calendar this does not identify missing sessions or data defects.

## Interpretation and limits

**Demonstrated:** constant vectors explain non-estimable comparisons; the 30 estimable identities meet data-coverage and redundancy screens but do not pass the existing predictive continuation conjunction; pooled loss effects are exceptionally tail-sensitive. The successful run reproduced the frozen identity totals and decision.

**Not demonstrated:** why the constant masks arise economically, whether a gap effect exists at another frequency or in another regime, whether effects are unstable, or whether volatility/EWMA already absorbs a conditional signal. Those remain hypotheses. These diagnostics do not establish historical point-in-time availability: source event/availability clocks remain unverified. There was no untouched forward-sample validation or independent performance validation, and this is not evidence of executable profitability.

## Traceability and verification

An initial permitted read-only run computed diagnostics in memory but stopped before writing artifacts because an output reconciliation assertion compared an omitted zero-count `REDUNDANT` key against an explicit zero. No artifacts were emitted by that attempt. A3 froze the narrow fix (zero normalization plus exact 54-key ledger validation); the successful run then passed reconciliation. This is an implementation/reporting correction, not a gate or result change.

The run manifest verifies all eight artifact hashes, including the identity ledger and three grounded figures. The ledger contains 54 aggregate identity records; the report artifacts persist no raw observations or per-origin predictions/losses. Run decision is `G1_DIAGNOSTICS_NEGATIVE`; Phase 19.5 remains `FIX_VALIDATED_G1_REPLAY_NEGATIVE`. Focused Phase 19.6 tests passed 19/19; Phase 19.2 focused tests passed 21/21; the full repository suite passed 414 tests with 1 skipped. Compilation, CLI help, protocol checksum loading, manifest hash verification, and `git diff --check` passed.

## Next justified action

Stop this frozen candidate family on the existing development sample. Reopen feature evolution only under a separately frozen protocol after obtaining genuinely distinct evidence, such as authenticated historical availability clocks and an untouched forward sample; any proposed mechanism or new feature family must be preregistered before that evidence is inspected. No change to thresholds or retrospective retuning is justified here.
