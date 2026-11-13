# Phase 46 — Database Opportunity Screen

**Status:** Complete — screening only; no experiment run  
**Decision:** `BLOCKED_TEMPORAL_VALIDITY`  
**Data policy:** Existing internal PostgreSQL observations only; source access read-only. No synthetic or external observations.  
**Protected evidence:** Do not access Phase 21/24 ledgers or labels.

## Objective

Determine whether current internal database fields support any new, scientifically distinct, temporally testable feature hypothesis not adequately evaluated in prior work. Stop after at most five candidates. Do not fit or score a model during screening.

## Preserve prior decision

Phase 45's `RESEARCH_NEGATIVE_RESULT` for the then-current candidate set is preserved. Phase 46 may add new evidence about database fields and candidate eligibility; it must not rewrite prior results or relabel duplicates as novel.

## Frozen rules

1. Read only documented internal database tables; use `REPEATABLE READ, READ ONLY` transactions.
2. Do not fetch external data or use generated/synthetic observations.
3. Do not modify source tables, historic reports, protocols, or manifests.
4. Do not inspect protected Phase 21/24 ledgers or labels.
5. Generate at most five candidates. Each needs a concrete mechanism, source fields, deterministic formula, target/horizon, availability rule, prior-work crosswalk, and falsification criterion.
6. A database column, correlation, or available row is not evidence of prediction-time availability.
7. A candidate is eligible for model research only if internal observations exist, it is materially distinct, data integrity is adequate, its prediction-time information set is defensible, and an unexposed/sealed evaluation interval with access history can be established. If no candidate meets all gates, stop without target construction or model fitting.
8. Do not use post-hoc metrics to change acceptance thresholds. No model fit or result-driven candidate iteration is allowed in this phase.

## Workstreams

- **Research-history audit:** map prior tested, rejected, and blocked hypotheses from immutable reports and registries.
- **Database opportunity inventory:** read-only schema/grain/coverage/missingness/availability audit of authorized tables.
- **Integrity review:** assess the recorded XAG extreme, cross-source clock gaps, and absence of intraday co-jump data. Do not remove/correct rows.
- **Hypothesis review:** produce no more than five candidates using only the above evidence.
- **Independent review:** challenge distinctness, lineage, timing, quality, and falsifiability before assigning a final decision.

## Candidate screening matrix

Each candidate receives `PASS`, `FAIL`, or `UNVERIFIED` for:

| Gate | Pass condition |
| --- | --- |
| Internal availability | Required native fields/observations are present in an authorized table at the needed grain. |
| Prior-work distinctness | Mechanism and transformation are materially distinct from Phases 9–45, not merely a new asset, parameter, or name. |
| Integrity | Source anomalies, missingness, units, and joins do not invalidate the proposed calculation. |
| Temporal validity | Feature is available at the stated origin using source evidence, not just `trade_date`, current row alignment, or batch ingestion time. |
| Falsifiability | Target, horizon, baseline, rejection condition, and bounded evaluation are concrete and fixed before target construction. |
| Evaluation sample | Any claimed out-of-sample/confirmatory experiment has a genuinely unexposed, sealed interval and auditable access history; previously inspected history cannot be relabeled as a fresh holdout. |

Any `FAIL` or `UNVERIFIED` at a mandatory gate prevents model experimentation in this phase.

### Protocol clarification before target construction

The independent reviewer identified that the initial matrix did not state the evaluation-sample gate explicitly. This is clarified before any Phase46 target construction or scoring; no statistical outcomes were accessed. Candidate h=1 falsification is frozen as: paired OOS QLIKE difference (candidate minus fixed EWMA(0.94)); claim improvement only if the upper endpoint of a two-sided 95% circular moving-block bootstrap interval is below zero, using 10,000 replicates and a fixed block length of 20 native observations. H46-1's rolling median uses exactly the set `{t-j : j=1,...,20}` of 20 prior native rows. This clarification does not authorize fitting; data and timing eligibility must still pass.

## Required outputs

- `research/data/opportunity_matrix.md`
- Updated `research/hypotheses/hypothesis_registry.md`
- Integrity findings for known blockers
- Candidate eligibility table and final decision
- Independent review record
- Phase report under `EDA/Final_Report/Phase46_Database_Opportunity_Screen.md`
- This protocol in `docs/` and a Phase 46 checkpoint in `EDA_MISSION.md`

## Final decision

`BLOCKED_TEMPORAL_VALIDITY`. H46-1 is novel enough to retain as a lead but fails the source-meaning, prediction-time availability, and sealed evaluation sample gates. H46-2/H46-3 do not pass novelty/timing/integrity. Independent review: `PASS_WITH_LIMITATIONS`; full record at `research/audits/phase46_independent_review.md`.

The research cycle is complete for the current database state. No target was constructed, no feature vector was calculated, and no model was fit or scored. This does not complete the long-term feature-discovery objective. Reopen only with verified event/availability clocks and an unexposed sample, or materially new internal fields.
