# Phase 45 — Candidate Deduplication and Research Decision

**Status:** Complete  
**Decision:** `RESEARCH_NEGATIVE_RESULT` — no currently supported, database-ready novel feature/model candidate  
**Evidence type:** Documentary review of prior empirical phases plus Phase 44's actual-database inventory. No new empirical calculations, target construction, model fits, synthetic inputs, or external data.

## Objective

Check Phase 44's database-supported candidates against the repository's prior research before any new feature/model work. Prevent a familiar feature or model from being relabeled as new merely because it uses a new phase number or a different parameter.

## Frozen review rules

Advance a candidate only if the record supports all of the following:

1. Required source observations exist in the internal database.
2. Its mechanism or feature definition is materially distinct from the tested families in Phases 9–34.
3. Source quality and event/availability timing permit the proposed target and information cutoff.
4. A sample and evaluation procedure can be designated without reusing exposed outcomes as a new holdout.

An unverified assumption, prior exposure, or duplicate family means `REVISE` or `BLOCKED_VALIDATION`, not an empirical run. No new score is requested to decide novelty.

## Candidate reconciliation

| Candidate | Prior evidence | Current database/evaluation status | Decision |
| --- | --- | --- | --- |
| H44-1: lagged XAUUSD return/volatility for next-observation variance | Phases 9–20 tested return-derived, rolling/downside/regime volatility, HAR/Ridge, EWMA/GARCH, and related families. Phase 15.3 explicitly compared rolling-20, fixed EWMA, fixed-panel Ridge, and daily HAR-style Ridge. Phase 23 deduplicated 46 definitions across eight families; Phase 34 found no distinct model hypothesis. | Available in daily XAUUSD, but history has been repeatedly used and source bar/availability clock is unauthenticated. | `REJECT_AS_NOVEL_CANDIDATE`; do not rerun as a new hypothesis. Existing historical results remain exploratory, not independent validation. |
| H44-2: intraday co-jump intensity | Phase 40 is a draft; Phases 38/42 are synthetic-only and excluded as market evidence. | Required synchronized intraday quote/event observations are absent from `market_prices` and `quant_daily_features`. | `BLOCKED_DATA`; retain only as a future candidate if eligible internal observations and lineage are added. |
| H44-3: VIX level/change for gold variance | Prior Phase 9–20 feature screening includes VIX/cross-source signals; Phase 23 reiterates timing problems for VIX and other cross-assets. | Raw provider event time is `not_supplied`; the wide table is explicitly not PIT-safe. | `BLOCKED_VALIDATION`; no same-origin VIX feature claim. |
| Silver/XAGUSD own-variance extension | Phase 23 identified silver as a possible asset-specific question, not a new predictive mechanism; it also recorded an unresolved extreme return. | Daily data exists, but the extreme's source cause is unresolved and prior XAG dates were inspected. No untouched sample is evidenced. | `BLOCKED_VALIDATION`; first resolve the existing anomaly and sample-exposure/provenance gates. |
| State-aware/HMM or nonlinear architecture | Phase 34 reviewed a bounded set of architecture options and found no distinct hypothesis supported by existing evidence. | No new dataset or validated state-label process was identified in Phase 44. | `NO_ADVANCE`; do not reopen without new source/evaluation evidence and a distinct falsifiable mechanism. |

## Independent review

An independent reviewer compared the candidate history with Phase 23, Phase 34, and its independent review. Verdict: `PASS_WITH_LIMITATIONS`. The reviewer found H44-1 duplicates previously studied volatility families and identified no defensible untested candidate ready to advance. The review was documentary only: it did not query PostgreSQL, recalculate old scores, access protected ledgers, or establish source rights/PIT/holdout status. Full scope and limits are recorded in [`research/audits/independent_audit.md`](../research/audits/independent_audit.md).

## Research decision and reopening evidence

`RESEARCH_NEGATIVE_RESULT` for the current candidate set: no feature/model is approved for new predictive validation from the present evidence. This does not show that all such features fail; it records that the current candidates are previously tested, unavailable, or not validation-ready.

Reopen only when there is material new evidence, such as:

- new internal intraday quote/event records with stable instrument/session identity, bar/event time, first-available time, ingestion time, correction history, and reproducible query lineage;
- or a genuinely new, unexposed prospective observation interval with authenticated source clocks and custody/access history;
- or a demonstrably distinct feature mechanism supported by fields already in the database and not covered by the existing feature registry.

Until then, do not fit another retrospective XAU model, claim a new held-out result from exposed dates, or promote synthetic co-jump demonstrations as evidence. Phase 34's `NO_DISTINCT_MODEL_HYPOTHESIS_SUPPORTED`, Phase 37's `DATA_HOLDOUT_NOT_READY`, and Phase 44's data limitations remain unchanged.
