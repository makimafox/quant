# Phase 34 — Multi-Asset Model Architecture Selection

**Decision:** `NO_DISTINCT_MODEL_HYPOTHESIS_SUPPORTED`  
**Status:** design-only synthesis; no Phase 35 protocol draft; no execution authorization.

## Executive summary

Across XAUUSD, `^GSPC`, and DXY, existing evidence does not justify spending another repeatedly inspected development sample on any of the four proposed non-Ridge families. HAR-like features overlap the existing fixed realized-variance panel; state-aware and kernel designs lack a defensible effective-sample and temporal-source contract; EWMA conditioning is baseline retuning unless an untouched calibration and evaluation period is available. The statistical results are negative for Ridge versus EWMA under the frozen gates, but they do not establish that EWMA is universally superior. Phase 29.2 independently certified Phase 28.2 archived row scores and recorded bootstrap bounds; Phase 29's original exception remains unexplained. DXY and XAU provenance/PIT limitations remain, and the three assets are not pooled replications.

No candidate passed the hard distinctness and information-set gates. Therefore there is no exact falsifiable Phase35 hypothesis to register from current evidence. Reopen only after obtaining a source-authenticated, temporally valid, genuinely new evaluation sample and a separately reviewed protocol. This is a research-stop decision, not evidence that nonlinear models cannot work.

**Phase34 execution boundary:** zero model fits, zero new target scoring, zero forecast commitment, and zero independent performance claims. No PostgreSQL, protected labels, or ledgers were accessed in this phase.

## Evidence and historical results

| Asset / phase | Existing evidence | Finding | Limits |
|---|---|---|---|
| XAUUSD / 15.3 | `reports/figures/2026-11-07_10-26-13_xauusd_phase15_3_fair_cutoff_repro/independent_audit.json`; manifest has 36 artifacts | Common forecast origins h1/5/20: 1,874 / 1,802 / 1,646 per model. Seven models included persistence, rolling variance, EWMA(.94), Gaussian GARCH, fixed-panel Ridge, and HAR daily Ridge. Existing report says EWMA had lowest pooled QLIKE among tested baselines. | Classified `UNVERIFIED_EXPLORATORY_REAL`; independent row-score replay discrepancy max absolute `9.899958968162537e-07`. An independent row-score replay was performed, but its maximum absolute discrepancy was nonzero (`9.899958968162537e-07`); source/PIT authentication and independent confirmatory validation are not established. Not directly comparable with GSPC. |
| `^GSPC` / 28.2 | `reports/figures/2026-11-09_10-36-00_phase28_2_gspc_variance_execution/model_results.json`; Phase29.2 independent review | 3,727 paired origins (h1/5/20: 1,246/1,244/1,237), 63 Ridge fits, 7,454 row scores. Ridge−EWMA mean QLIKE: +4.5913132729688995 / +0.6109157690897665 / +0.30092118400417744. One-sided adjusted upper bounds: +5.55409230759547 / +0.856966532241623 / +0.5329297046829354. | All frozen improvement criteria failed; positive upper bounds do not prove EWMA superiority. Independent Phase29.2 replay matched every saved row score and paired delta exactly; source timing/PIT is a separate question. Original Phase29 mismatch cause remains unknown. |
| DXY / 33 | `reports/figures/2026-11-09_09-09-53_phase33_dxy_frozen_offline_execution/final_decision.json` | 3,727 paired origins, 7,454 scores, 99 Ridge fits. Ridge−EWMA mean / one-sided adjusted upper bound: h1 +2.076013256031379 / +2.505058181742007; h5 +0.10858602238821445 / +0.17519450904068326; h20 +0.0758154604087654 / +0.15041506679369546. | `BOUNDED_OFFLINE_NEGATIVE_RESULT`; all improvement gates failed. Independent row-score replay exact, bootstrap replay exact under recorded RNG stream. Phase32 omitted portable RNG stream/order/interpolation details. Development history was inspected; provider/product/session/availability and PIT remain unauthenticated. |

These are within-study results on different asset/source snapshots and targets. Raw QLIKE levels are not pooled across assets or horizons. Phase30 explicitly labels XAUUSD versus GSPC `NOT_COMPARABLE` (`EDA/Final_Report/Phase30_Model_Failure_Attribution.md`, cross-asset review). Phase30 tail attribution is descriptive and does not identify a causal feature mechanism.

## Tested versus unexplored inventory

Deduplication follows `reports/figures/2026-11-09_01-12-39_phase27_feature_readiness/historical_dedup_audit.json` (94 mappings; formula history indexed through Phase19.6, later phases reconciled as no new predictive feature search) and Phase31's `prior_hypothesis_dedup_matrix.csv`.

| Deduplicated family | Target/setting | Prior phases and outcome | Status for new work |
|---|---|---|---|
| Own-close returns, momentum, technical/distribution summaries | Forward returns / volatility, mostly XAUUSD | Phases 9–11; many window variants, no separate independent family per parameter | Tested/reused; no new mechanism established |
| Lagged OHLC body, range, Parkinson estimators | XAU forward variance/volatility | Phase12 and Phase23; mostly inconclusive or redundancy rejected | Tested; formulas/windows are not novel candidates |
| VIX lags and VIX×own RV interactions | XAU variance | Phase14.1; 18 configurations, 0/54 continuation gates under assumed timing | Tested and failed; cross-asset timing remains unverified |
| Risk-state controls and variance baselines (persistence, rolling, EWMA, GARCH, Ridge/HAR) | XAU cumulative forward RV h1/5/20 | Phases15–15.3; EWMA lowest pooled loss in Phase15.3; intervals overlap zero | Tested on exploratory XAU sample |
| Downside gap/body/range interactions and feature evolution | XAU forward outcomes | Phases19.2–19.6; several inconclusive/redundant; continuation failed | Tested/rejected; not evidence for a different architecture |
| Four own-close variance features | `^GSPC` and DXY cumulative forward RV h1/5/20 | Phases28.1–28.2 and 32–33; both fixed Ridge candidates failed frozen improvement gates vs EWMA | Reused across separate assets; DXY pairing is distinct asset-target, not untouched evidence |
| HMM / causal state-conditioned variance | None evidenced as executed frozen model | Phase27 forbade global HMM; no frozen causal HMM outcome located | Conceptually different, but not ready: source clocks, effective-state sample, and untouched confirmation absent |
| Kernel/nonparametric conditional variance | None evidenced as executed frozen model | No distinct frozen study located | No defensible fixed bandwidth/distance mechanism and excessive researcher degrees of freedom on inspected history |
| EWMA calibration/conditioning | Same variance target family | EWMA(.94) already comparator; retuning lambda/initialization after outcomes would be adaptive | Not a distinct architecture without separate untouched calibration and test samples |
| Macro/COT joins; VIX→GSPC; XAG anomaly-aware modeling | Potential cross-asset targets | Phase31 selected zero protocols; release/session clocks unavailable, XAG Jan 29 anomaly quarantined | Unexplored in a valid predictive sense; timing/source gates block protocol |

Phase23's “six” counts refer to candidate definitions/trials and feature-horizon trials, not six unique additions to the Phase28/32 four-feature panel. The panel is exactly `squared_return_lag1`, `realized_variance_5_lag1`, `realized_variance_20_lag1`, `volatility_of_variance_20_lag1`; see Phase32 `feature_panel_contract.json`.

## Candidate family cards and decision rubric

The rubric weights are prioritization heuristics only: distinctness 25%, temporal/data feasibility 25%, falsifiability 20%, power/complexity 15%, interpretation/cost 15%. Hard gates require substantive novelty and a definable leakage-controlled information set. Because every candidate fails a hard gate, weighted totals cannot rescue one.

| Candidate | Distinctness | Timing/data | Falsifiability | Power/complexity | Outcome |
|---|---|---|---|---|---|
| Fixed HAR-like linear | FAIL: overlaps lagged RV5/RV20 and dispersion panel; Phase15.3 already included HAR | CONDITIONAL: own-close features possible, but source-clock caveat persists | Conditional only with fixed aggregation and EWMA comparison | Poor value after repeatedly inspected negative Ridge/HAR history | FAIL; a re-expression is not a new hypothesis |
| HMM/state-aware | CONDITIONAL mechanistic novelty | FAIL readiness: no authenticated clocks or untouched sample | Possible with causal train-only filtering and fixed state count | FAIL: few expanding folds and rare-state effective counts; high estimation uncertainty | FAIL for Phase35 now; conceptually distinct but speculative |
| Kernel/nonparametric | FAIL readiness/distinct mechanism on this information set | FAIL source and independent sample | Could be fixed, but bandwidth/distance choices create search degrees | FAIL: local/tail sample sparsity and complexity | FAIL |
| EWMA calibration/conditioning | FAIL: baseline tuning/reweighting | FAIL: no untouched calibration/evaluation split | Requires predeclared map and new evaluation period | Low complexity but high adaptive-reuse risk | FAIL |
| NONE | PASS: avoids manufacturing novelty | PASS: makes no prediction | PASS: explicit reopen conditions | PASS: no added fits/search | SELECTED |

**Candidate dissent:** HMM is the strongest conceptual alternative because filtered latent-state probabilities could change the conditional variance mechanism rather than merely rename the fixed linear panel. It is still rejected now: source availability is not authenticated, effective state counts are unknown, repeated samples are not independent, and a causal filter/regularization/failure budget would need a new untouched sample. This is a readiness rejection, not a claim that HMMs cannot improve variance forecasts.

No candidate has a justifiable exact falsifiable prediction under the available verified information set. The smallest reopening question is not a model comparison; it is whether an independently auditable new data slice exists with provider/product/session identity, bar completion and availability clocks, revision history, and untouched evaluation dates.

## Asset/data feasibility

- **XAUUSD:** extensive reuse; Phase15.3 remains exploratory and its independent row replay has a nonzero discrepancy. Phase21 prospective forecasts remain pending; do not treat legacy records as authenticated PIT.
- **`^GSPC`:** archived four-feature contract and independently replayed scores are usable for arithmetic reproducibility, but repeated development inspection makes another candidate test adaptive.
- **DXY:** Phase32/33 have a frozen native-row contract and verified arithmetic. Source label is yfinance and alias is `DX-Y.NYB`; provider symbol, interval, session and actual close/availability time remain unknown. Not an untouched holdout.
- **XAGUSD:** Jan 29 2026 return `−0.3050536542944089` remains quarantined; do not remove/repair it for predictive selection.
- **VIX:** levels and close-time joins need unit/horizon and session availability contracts; prior XAU family failed gates under assumptions.
- **CPI/DFF/DFII10/COT:** observation/report dates are not release or vintage availability; no predictive join is timing-valid until those clocks and revisions are specified.

## Protocol and provenance constraints

Phase28.1/32 contracts provide exact feature and fold details for their own fixed Ridge protocols, not an automatic transfer to a different family. Phase32 source fingerprint: 2,514 DXY ordered rows, 2016-11-07–2026-11-05; date-key SHA `23a35c2312b96c1e94e9e26b1cd548fb12cb53df7401c0140ba5cd971c93a152`; ordered-close SHA `32cda574bf34af05026e2318e423acf863452672c39281c74d9013d13a20f482`. Fingerprints identify bytes/order, not upstream authenticity or PIT. Phase33 run manifest has 33 entries and artifact manifest has 34 entries, all verified in the historical audit; failed pre-fit validator and post-run serializer attempts are retained, while final metrics derive from one model execution.

No Phase35 draft is included. Before reopening, require: authenticated source and event clocks; a genuinely new untouched evaluation sample; a frozen causal feature/information contract; exact chronological folds, purge and target maturity; candidate-specific fit/complexity cap and deterministic failure rule; fixed EWMA comparator; paired-key proper-loss test with full confidence intervals and tail diagnostics; and independent preregistration review. Execution still requires separate owner authorization.

## Independent review

**Verdict: `PASS_DRAFT_ONLY`.** A separate skeptical reviewer inspected claim-to-artifact links, Phases 9–33 deduplication, cross-asset non-comparability, CI interpretation, timing constraints, and the relationship between hard gates and the `NONE` decision. The reviewer found no material unsupported candidate claim and agreed that no Phase35 protocol is approved. Reviewer-requested clarifications were incorporated: Phase15.3 did have an independent row-score replay with a nonzero discrepancy; the DXY h20 mean now matches saved precision. Detailed review notes are in `reports/figures/2026-11-09_10-01-44_phase34_architecture_selection/independent_review.json`.

## Preservation and verification

No source, frozen Phase9–33 report/protocol/result, forecast, original manifest, or ledger was edited. The only shared checkpoint change is this Phase34 appendix in EDA_MISSION.md. Phase21/24 ledgers and PostgreSQL were not accessed. The worktree was already dirty at entry (452 status entries; HEAD `9e5454c07abad349c7e9669c8c08474fc9e5a970`); this phase must not clean or reset it. Phase32 deliverable manifest has a known `EDA_MISSION.md` mismatch because that shared checkpoint was appended after its bundle; do not interpret that as a historical data-artifact failure. No full test suite was run for this documentation-only phase.

**Final decision:** `NO_DISTINCT_MODEL_HYPOTHESIS_SUPPORTED`. No Phase35 draft. No Phase34 model fit, new target scoring, forecast commitment, or independent performance claim.
