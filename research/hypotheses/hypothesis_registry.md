# Hypothesis Registry — Current and Archived Screens

The Phase45 section below preserves the earlier screen. Phase46 adds the opportunities found from a fresh read-only live database inventory. None of these hypotheses is a validated feature.

## Phase45 archive

| ID | Hypothesis | Target / horizon | Available internal fields | Status | Main unresolved issue |
| --- | --- | --- | --- | --- | --- |
| H44-1 | Daily gold volatility clusters: lagged XAUUSD return magnitude or rolling squared returns may contain information about next-observation gold variance. | Next XAUUSD daily squared log return; one native gold observation ahead. | `market_prices` XAUUSD `close`, ordered by `trade_date`. | `REJECT_AS_NOVEL_CANDIDATE`; do not rerun under a new phase label. | Prior phases already tested return-derived volatility, rolling/downside/regime features, HAR/Ridge, EWMA/GARCH and related families. No new score is justified by this duplicate hypothesis. |
| H44-2 | Co-jump intensity may explain subsequent variance. | Existing draft uses a next-session variance target. | Required synchronized intraday quote events are absent from current warehouse tables. | `BLOCKED_DATA`. | No intraday observations, event-time/correction lineage, or point-in-time source record in the DB. Daily OHLC cannot stand in for quote events. |
| H44-3 | VIX level/change may add information to gold variance forecasts. | Next gold variance at a fixed forecast origin. | Daily `^VIX` close or aligned wide-table field. | `BLOCKED_VALIDATION`. | `provider_timestamp_raw='not_supplied'`; wide table is explicitly not PIT-safe and carries observations. Availability at the gold cutoff is unverified. |
| H45-1 | Silver own-series variance forecast extension. | Next XAGUSD daily squared log return. | `market_prices` XAGUSD `close`. | `BLOCKED_VALIDATION`. | Existing unresolved extreme and repeated history exposure; no source correction evidence or untouched interval. |

**Phase 45 decision:** no screened hypothesis is approved for a new predictive model run. H44-1 duplicates prior families; H44-2 lacks source observations; H44-3 and H45-1 fail validation readiness. See [Phase 45 candidate review](../../docs/CODEX_QUANT_PHASE45_CANDIDATE_DEDUPLICATION.md). Phase 34's `NO_DISTINCT_MODEL_HYPOTHESIS_SUPPORTED` and Phase 37's `DATA_HOLDOUT_NOT_READY` remain unchanged.

## Phase46 candidates

| ID | Hypothesis | Deterministic candidate feature | Target / horizon | Prior-work result | Phase46 eligibility |
| --- | --- | --- | --- | --- | --- |
| H46-1 | Unusually high reported XAU activity precedes next-interval gold variance. | `log(1+volume_t) - median({log(1+volume_{t-j}) : j=1,...,20})`; exactly 20 prior native rows, only if every volume is positive and observed. Not computed. | Next native XAUUSD squared close-log-return, h=1. | No volume feature located in the Phase23 dedup catalog reviewed; materially distinct lead, but prior-work search cannot prove absence of undocumented research. | `BLOCKED_TEMPORAL_VALIDITY`; source volume meaning and first-available/bar-completion time are unresolved; no untouched sample. |
| H46-2 | Silver return leads gold variance through precious-metal price discovery. | Strict-prior silver-minus-gold log return, `r_XAG,t-1 - r_XAU,t-1`. Not computed. | Next XAUUSD squared log-return, h=1. | Close to earlier cross-asset spreads and price-relationship research; not demonstrated materially novel. | `REJECT_OR_UNVERIFIED_NOVELTY`; XAG extreme unresolved, availability clock not verified, no untouched sample. |
| H46-3 | Crowded speculative positioning precedes gold risk through liquidation pressure. | `net_speculative_position / open_interest`, evaluated only after verified publication time. Not computed. | Cumulative XAUUSD squared log-return over next five native bars, h=5. | COT/cross-source families were screened before; this is likely a formula variant of a previously explored mechanism. | `BLOCKED_TEMPORAL_VALIDITY`; report-date is not availability and no vintage/release clock is stored. |

**Phase46 decision:** `BLOCKED_TEMPORAL_VALIDITY`. H46-1 is the only materially distinct lead identified, but the database does not establish what `volume` economically measures or when the completed value was available. H46-2/H46-3 are duplicates or close variants and have additional integrity/timing gates. Independent review was `PASS_WITH_LIMITATIONS`. No model fit or target construction was authorized. Full definitions and database evidence are in [Phase46 opportunity matrix](../data/opportunity_matrix.md).

## Phase48 engineered snapshot feature

| ID | Feature | Source and formula | Result/status | Scope limit |
| --- | --- | --- | --- | --- |
| H48-XAU-SNAPSHOT-RV20 | Current snapshot descriptor of recent XAUUSD return dispersion. | The 21 latest XAUUSD `market_prices` rows visible in a repeatable-read, read-only DB snapshot; square root of summed squared adjacent close log returns (20 returns). | Implemented using the existing `realized_volatility_20` builder and replayed from saved DB dependencies. `ENGINEERED_FEATURE`; not statistically or model validated. | Not a novel predictive hypothesis. No historical availability assertion, target, or model comparison. |

See the [Phase 48 implementation record](../../docs/CODEX_QUANT_PHASE48_ENGINEERED_DATABASE_SNAPSHOT_FEATURE.md) and the actual dependency artifact in `../features/implementations/`.

## Phase66 snapshot descriptive feature

| ID | Feature | Source and formula | Result/status | Scope limit |
| --- | --- | --- | --- | --- |
| DESCRIPTIVE-XAU-CLOSE-LOCATION | Current-row close position within the stored OHLC range. | Latest visible XAUUSD OHLC row from `market_prices`; `(2*close-high-low)/(high-low)`, bounded `[-1,1]`, undefined for zero range. | Implemented and replayed from its one-row dependency; `0.0552067827` at database snapshot `783:783:`. `ENGINEERED_FEATURE`; not statistically validated or approved for prediction. | Descriptive snapshot transform. Does not establish bar-completion or historical availability. Formula and software correctness tests do not establish predictive value. |

The implementation, tests, source-row artifact, and hash manifest are linked in the [Phase66 report](../../docs/CODEX_QUANT_PHASE66_CLOSE_LOCATION_SNAPSHOT_FEATURE.md). This adds no model experiment or new claim about the previously evaluated OHLC predictive families.

## Phase49 prospective hypothesis

| ID | Hypothesis | Feature / target | Baseline and falsification | Status |
| --- | --- | --- | --- | --- |
| H49-XAU-REPORTED-VOLUME-SHOCK | A positive shock in the provider-reported XAUUSD volume field adds information about the next native XAUUSD squared return beyond an EWMA(0.94) variance state. | `ln(volume_t / median(volume_{t-20},...,volume_{t-1}))`; h=1 next native XAU squared log return. Economic volume unit is not assumed. | One fixed Ridge model of log next squared return on `log(EWMA variance)` and volume shock; fit once using historical development labels ending no later than the frozen pre-protocol maximum date. Compare against fixed EWMA via paired QLIKE. Evaluate only the first 252 prospective mature origins, with a 10,000-replicate circular block bootstrap (block 20, seed 49048). Improvement only if the 95% interval upper endpoint is below zero. | `BLOCKED_SOURCE_RIGHTS`; no forecast, target, model fit, or score. Resume only after hash-verified written permission for ML training and testing. |

The active protocol is [`volume_shock_protocol_v8.json`](../prospective/volume_shock_protocol_v8.json); v7 is superseded. V8 starts strictly after 2026-11-12 and adds a fail-closed source-rights gate. No v8 event ledger exists. See [Phase 56](../../docs/CODEX_QUANT_PHASE56_SOURCE_RIGHTS_GUARD.md) for live database evidence and the exact authorization dependency.


## Phase 57 continuation audit

The Phase 57 source-rights/PIT audit reconfirmed the registry decision: `H49-XAU-REPORTED-VOLUME-SHOCK` is the only retained materially distinct candidate, but is `BLOCKED_SOURCE_RIGHTS`. No authorized forecast, target, model fit, or score exists. RV20 remains an engineered duplicate of prior return-derived volatility research. Phase 58 verified that the software enforces the documented human-review fields (`review_status`, nonempty `reviewed_by`, timezone-aware `reviewed_at`) and requires `reviewed_evidence_sha256` to equal the present evidence bytes. This does not validate the legal meaning of any future grant. See [Phase 57 audit](../../docs/CODEX_QUANT_PHASE57_RIGHTS_AND_PIT_AUDIT.md) and [Phase 58 attestation audit](../../docs/CODEX_QUANT_PHASE58_SOURCE_USE_ATTESTATION_AUDIT.md).


## Phase 59–60 readiness updates

Phase 59's live metadata-only inventory found no source publication, first-seen, or revision/vintage clock for the stored market/macro/COT series; it adds no eligible hypothesis. See [the timestamp metadata audit](../../docs/CODEX_QUANT_PHASE59_INTERNAL_TIMESTAMP_METADATA.md). Phase 60 found the most recent scheduled ETL failed before the feature and H49 tasks. The current scheduler now has the revised loader policy, but a normal successful run remains unobserved. H49 remains `BLOCKED_SOURCE_RIGHTS`; neither finding changes the hypothesis registry's zero forecast/target/model/score counts. See [the scheduler runtime audit](../../docs/CODEX_QUANT_PHASE60_SCHEDULED_LOAD_RUNTIME_AUDIT.md).

## Phase61 database recheck

The Phase61 read-only query returned the same snapshot ID, source groups, per-group ingestion-time cardinality, and latest market date recorded above. It did not add evidence to or change the status of any hypothesis. H49 remains `BLOCKED_SOURCE_RIGHTS`; no forecasts, targets, fits, or scores exist. See [Phase61 live database inventory](../../docs/CODEX_QUANT_PHASE61_LIVE_DOCKER_DATABASE_INVENTORY.md).


## Phase63 authorization and warehouse checkpoint

The Phase63 key reconciliation found later date labels in the cleaned pipeline artifact, but the live PostgreSQL warehouse remains through 2026-11-05; these local keys do not create prospective database origins. No hypothesis status changed. H49 remains blocked by the current source/protocol-specific authorization contract; other screened hypotheses retain their prior rejection or timing/data blockers. See [Phase63 recovery](../../docs/CODEX_QUANT_PHASE63_AUTONOMOUS_BLOCKER_RECOVERY.md).
