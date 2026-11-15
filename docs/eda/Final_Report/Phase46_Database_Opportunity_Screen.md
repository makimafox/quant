# Phase 46 — Database Opportunity Screen

**Decision:** `BLOCKED_TEMPORAL_VALIDITY`  
**Independent review:** `PASS_WITH_LIMITATIONS`  
**Scope:** Read-only screen of existing internal warehouse data and prior research. No synthetic/external observations, targets, feature vectors, model fits, scores, or database writes.

## Executive decision

The live Docker database has one materially distinct lead not found in the reviewed Phase23 feature catalog: an abnormal reported-volume feature for XAUUSD. The database shows 2,582 gold rows, each volume marked observed, with 2,570 distinct values. But the internal data dictionary does not verify what this volume represents economically, and the warehouse does not record the historical time the completed bar/volume became available. There is also no genuinely unexposed evaluation interval with access history. H46-1 therefore cannot pass the temporal and sample gates.

Two other candidate concepts were screened and not advanced: a silver-to-gold lagged spillover is close to prior cross-asset spread work and has unresolved timing plus an unresolved silver extreme; COT positioning was previously screened and has no release/vintage availability timestamp. Co-jump remains unavailable because the warehouse contains no intraday quote/event records.

The independent reviewer initially requested small protocol clarifications. Before any target/outcome construction, the lookback was corrected to an unambiguous 20-row set, the falsification criterion was fixed, and the sealed-sample gate was added. The reviewer then passed the no-fit decision with limitations.

## Database and integrity findings

- **Docker connection:** `quant_warehouse`, role `quant`, internal server `172.18.0.4:5432`; `REPEATABLE READ, READ ONLY`, snapshot `783:783:`.
- **Market tables:** XAUUSD/XAGUSD 2,582 rows each (2016-11-06–2026-11-05); `^GSPC` 2,513; `^VIX` 2,515; DXY 2,514. Inspected price rows had no null closes or invalid OHLC flags.
- **Volume:** XAUUSD 2,570 distinct reported values, range 4–2,759,675; XAGUSD 2,521, range 3–907,179. The values are feed-reported but their economic meaning is not verified.
- **Metals timestamps:** XAU/XAG same-date derived and raw timestamps match on 2,582/2,582 rows. This does not prove first availability or bar completion.
- **Other markets:** S&P/VIX/DXY provider interval, venue, and raw provider timestamps are `not_supplied`; their derived timestamps do not recover availability.
- **Wide table:** all 2,068 rows are marked non-PIT-safe; 93 outlier reviews are unresolved.
- **Macro/COT:** CPIAUCSL 118 rows/1 null, DFF 3,653/0, DFII10 2,609/110, GOLD COT 522 reports. These tables have observation/report and ingestion dates but no release/vintage/first-available timestamps.
- **Silver event:** XAGUSD's 2026-01-29 log return of −0.3050537 remains `UNVERIFIED`; observed status and valid OHLC do not prove it is a genuine market move or a source error. The row was preserved.
- **Intraday:** no quote/minute/MBP/tick event data exists in the inspected warehouse tables.

## Candidate eligibility

| ID | Hypothesis | Distinct? | Main failed gate | Decision |
| --- | --- | --- | --- | --- |
| H46-1 | Reported XAU volume surprise predicts next-observation gold variance. Feature proposal: `log(1+volume_t) - median({log(1+volume_{t-j}) : j=1,...,20})`; h=1 squared log-return target. | Potentially distinct; prior feature catalog had no volume candidate. | Volume semantics and first availability are unverified; no sealed/unexposed sample. | Retain as a future lead, not eligible for fitting. |
| H46-2 | Lagged silver-minus-gold return predicts gold variance. | Fail/unverified; close to prior cross-asset spread work. | Source timing and XAG integrity unresolved; no fresh sample. | Reject or leave unverified. |
| H46-3 | Net speculative position/open interest predicts next-week gold variance. | Fail/unverified; same positioning mechanism was screened. | COT report date is not release time; no vintage/availability field. | Reject or leave unverified. |

The h=1 falsification criterion for any future eligible H46-1 study is fixed: paired OOS QLIKE difference (candidate minus EWMA(0.94)); claim improvement only if the upper endpoint of a two-sided 95% circular moving-block bootstrap interval is below zero, using 10,000 replicates and a fixed 20-native-row block. This is a future criterion only; Phase46 did not construct targets or compute scores.

## Research history and delegation

The research-history audit found prior work on XAU close-return/momentum/distribution, rolling/downside/regime volatility, OHLC range estimators, cross-source VIX/macro/COT, downside risk-state and gap/body/range features; Phase15.3 XAU, Phase28.2 S&P, and Phase33 DXY model studies; and Phase34 architecture review. Phase45's prior negative decision is preserved. The Phase46 database analyst, research-history auditor, and integrity investigator returned separate read-only findings; the independent reviewer assessed the final candidates after protocol corrections.

## Reproducibility and artifacts

- Phase protocol: [`docs/CODEX_QUANT_PHASE46_DATABASE_OPPORTUNITY_SCREEN.md`](../../docs/CODEX_QUANT_PHASE46_DATABASE_OPPORTUNITY_SCREEN.md)
- Opportunity matrix and candidate formulas: [`research/data/opportunity_matrix.md`](../../research/data/opportunity_matrix.md)
- Query: [`research/data/phase46_queries.sql`](../../research/data/phase46_queries.sql)
- Snapshot/query manifest: [`research/data/phase46_snapshot_manifest.json`](../../research/data/phase46_snapshot_manifest.json)
- Phase artifact hash index: [`research/reports/phase46_reproducibility_manifest.json`](../../research/reports/phase46_reproducibility_manifest.json)
- Hypothesis registry: [`research/hypotheses/hypothesis_registry.md`](../../research/hypotheses/hypothesis_registry.md)
- Feature registry: [`research/features/feature_registry.md`](../../research/features/feature_registry.md)
- Integrity and independent review: Phase23 outlier audit, [`research/audits/phase46_independent_review.md`](../../research/audits/phase46_independent_review.md)

The live database snapshot itself is not archived immutably. The manifest records snapshot identity and SQL hash but cannot reconstruct source rows if the live database changes.

## Reopening conditions

1. Store and verify source volume semantics and its completed-bar/first-available timestamp in the internal database.
2. Establish an auditable sealed evaluation interval that has not guided feature discovery.
3. Resolve or document the XAG source anomaly before any silver-linked target is eligible.
4. Add internal intraday quote/event records with event/availability/revision lineage before reopening co-jump work.

**Long-term objective status:** not achieved. Phase46 completes this bounded opportunity-screening cycle with `BLOCKED_TEMPORAL_VALIDITY`; it does not approve a feature or establish model performance.
