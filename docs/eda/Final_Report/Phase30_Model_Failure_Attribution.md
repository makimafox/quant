# Phase 30 — Certified-Artifact Model Failure Attribution

**Asset/study:** ^GSPC, frozen Phase 28.2 Ridge versus EWMA(0.94)
**Final decision:** `DIAGNOSTIC_ATTRIBUTION_COMPLETE_NO_NEW_MODEL_EVIDENCE`
**Evidence class:** post-hoc descriptive attribution on fixed development-sample OOF rows
**Run directory:** `reports/figures/2026-11-09_15-00-50_phase30_model_failure_attribution/`

## Executive result

Gate A passed. The only empirical rows used were the certified 3,727-row Phase 28.2 `paired_forecasts.csv`. Phase 28.2’s saved row losses and paired deltas were independently rechecked before diagnostics: all 7,454 model scores and all 3,727 deltas matched exactly at absolute tolerance `1e-12`, with zero mismatches. The Phase 28.2, 29.1, and 29.2 manifests verified 26/26, 13/13, and 15/15 entries. The Phase 29 quarantine index was inspected to exclude its 11 entries; no quarantined output values were read.

Ridge’s mean paired QLIKE loss is positive relative to EWMA at h=1, 5, and 20: `+4.5913132729688995`, `+0.6109157690897665`, and `+0.30092118400417744`. The row signs are near-even overall (50.08%, 54.18%, and 51.82% positive); the medians are small (`+0.0139965`, `+0.0158866`, `+0.00342414`). The mean disadvantage is therefore tail-sensitive rather than a broad win-rate separation. The largest five positive rows account for 11.65%, 11.32%, and 8.84% of the signed total; the largest positive 5% of rows account for 55.23%, 61.18%, and 66.23%. Removing the five largest positive rows still leaves positive mean differences at all horizons.

The exact QLIKE identity is

\[
\Delta L=\log(f_R/f_E)+y(1/f_R-1/f_E).
\]

Across all rows the inverse-forecast component sums to `+7903.988489` at h=1, `+1509.487112` at h=5, and `+781.687422` at h=20, while the log component offsets `−2183.212151`, `−749.507895`, and `−409.447918`; the component sums reproduce the signed totals. Ridge forecasts are below actual variance more often than EWMA forecasts at every horizon. This describes how the saved QLIKE arithmetic accumulates; it does not establish why Ridge forecasts were low or identify a causal mechanism.

The mean gap is temporally uneven. Fold 1 has the largest mean at each horizon; h=20 fold 2 is negative. The positive-tail rows at h=5 and h=20 cluster around late March/early April 2025, and their forward targets overlap. Treat them as dependent forecast origins, not independent events. The fixed 20- and 60-origin rolling chart is descriptive and carries no inferential claims.

Historical result remains `BOUNDED_OFFLINE_NEGATIVE_RESULT`; this analysis did not fit, tune, select, or promote a model. The original Phase 29 mismatch remains unexplained. Phase 15.3 XAUUSD is not comparable and is used only as explicitly unverified context.

## 1. Scope, inputs, and exclusions

The analysis answers: **where and how did Ridge accumulate greater saved QLIKE than EWMA(0.94) under the frozen Phase 28.2 development protocol?** It does not re-evaluate the protocol or seek a winning model.

The primary input is [`paired_forecasts.csv`](../../reports/figures/2026-11-09_10-36-00_phase28_2_gspc_variance_execution/paired_forecasts.csv), SHA-256 `f0f1cba361517939d06fc14b58297e95bc037a2d7861c1808bb03c23d543ac07`, 574,714 bytes. The 10 columns are `horizon, outer_fold, origin_date, target_end_date, actual_rv, ridge_forecast, ewma_forecast, ridge_qlike, ewma_qlike, delta_ridge_minus_ewma`. The composite key is `(horizon, outer_fold, origin_date, target_end_date)`. The Phase 21 and Phase 24 ledger states are separate from this model-evidence analysis; no SQLite ledger was accessed, and the Phase 24 ledger remains absent per its preserved lifecycle record.

| Horizon | Rows | Fold counts (1 / 2 / 3) |
|---|---:|---:|
| h=1 | 1,246 | 423 / 424 / 399 |
| h=5 | 1,244 | 422 / 423 / 399 |
| h=20 | 1,237 | 420 / 421 / 396 |
| **Total** | **3,727** | |

The Gate A row audit found 3,727 unique keys, no missing/duplicate keys, canonical order, strictly increasing origin dates by horizon, and no invalid or nonfinite targets/forecasts/scores. It independently recomputed all saved Ridge and EWMA scores and deltas using scalar binary64 Python and `math.log`, with no production scorer import; maximum absolute errors were all `0.0`, and no row exceeded `1e-12`. Gate A details and embedded replay source are in [`gate_a_reconciliation.json`](../../reports/figures/2026-11-09_15-00-50_phase30_model_failure_attribution/gate_a_reconciliation.json).

| Frozen evidence | Bytes | SHA-256 | Use/status |
|---|---:|---|---|
| Phase 28.2 manifest | 7,346 | `30afa0bd87673172716640686ac588a79163d4a485112759486a80b2c5258587` | 26/26 entries verified |
| Phase 28.2 protocol | 3,884 | `f8b09ef895df3caace5effd2621352c3111e4d5fc1efe0b35648aa6847f99c39` | Frozen QLIKE/horizon/split contract |
| Phase 28.2 fold metrics | 1,321 | `8cdf5747e1a020048e7187b965c572cf7b50dce9a4abfba41b6e7d8df24fb2fc` | Original summary comparator |
| Phase 28.2 model results | 13,733 | `02bd8e49790d00154d340d52d53aa051e3c7372548b311fcc3bd2ff2ad14eeef` | Original pooled and bootstrap comparator |
| Phase 28.2 scorer | 17,889 | `237cabe35efaefe36066325672e33988bebc87de968079d8d7c2278df74a1302` | Formula inspected; not called by Phase 30 scripts |
| Phase 29.1 manifest | 4,069 | `bce3fa22961815db7107281179a4a7f9277d5cf4ef888af9ed953840eaad608c` | 13/13 entries verified |
| Phase 29.2 manifest | 3,975 | `5925727a7926fbbc03ea27e7f8338394aa65aea0192909d3039b4a107e883daf` | 15/15 entries verified |
| Phase 29 quarantine index | 14,102 | `2d15fe438b509a1d51f5d92d7277c4f6a91b752f960676f5d9b17cc6f3f63edd` | Index only; its 11 listed outputs excluded |

The full evidence inventory, with exact paths, sizes, producer/origin, hash, and evidence status, is [`source_evidence_index.json`](../../reports/figures/2026-11-09_15-00-50_phase30_model_failure_attribution/source_evidence_index.json). No PostgreSQL query, provider fetch, ledger access, target construction, training, tuning, fit, or forecast edit occurred.

## 2. Frozen scoring contract and baseline

The frozen target is cumulative unannualized realized variance over the next h native observations. QLIKE is

\[
L(y,f)=\log(\max(f,10^{-12}))+y/\max(f,10^{-12}),
\]

with lower loss better. The paired value is Ridge minus EWMA on the same origin/target key. The original decision required a negative paired mean and a negative one-sided Bonferroni upper bound at each co-primary horizon. Phase 28.2’s certified saved means and upper bounds are:

| Horizon | Mean Ridge−EWMA QLIKE | Frozen adjusted upper bound |
|---|---:|---:|
| h=1 | +4.5913132729688995 | +5.55409230759547 |
| h=5 | +0.6109157690897665 | +0.856966532241623 |
| h=20 | +0.30092118400417744 | +0.5329297046829354 |

All six values remain positive, so the frozen continuation gate remains failed. Phase 30 adds no significance test or alternative interval.

## 3. Loss distributions and tail concentration

`delta = ridge_qlike − ewma_qlike`; positive favors EWMA. Quantiles are empirical linear-interpolated summaries over saved rows, not confidence limits.

| h | n | Mean | Median | SD | Positive / zero / negative | Positive share | q05 | q95 | q99 | Positive / negative subtotal | Net / absolute total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,246 | 4.591313 | 0.0139965 | 13.706282 | 624 / 0 / 622 | 50.08% | −2.075834 | 25.966601 | 59.443155 | +6,439.391603 / −718.615265 | 0.7992 |
| 5 | 1,244 | 0.610916 | 0.0158866 | 2.007209 | 674 / 0 / 570 | 54.18% | −0.562726 | 3.784276 | 9.069114 | +910.364266 / −150.385050 | 0.7165 |
| 20 | 1,237 | 0.300921 | 0.00342414 | 1.106189 | 641 / 0 / 596 | 51.82% | −0.582161 | 2.398531 | 5.814796 | +515.923587 / −143.684082 | 0.5643 |

Shares below use the signed net total as denominator for positive-contribution shares, and total absolute delta as denominator for absolute-contribution shares. Percentile counts use `ceil(percentage × n)`: top 1% is 13 rows at each horizon; top 5% is 63 / 63 / 62 rows.

| h | Top 1 positive row share of signed net | Top 5 | Top 10 | Top positive 1% | Top positive 5% | Top absolute 5% of total absolute delta |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 3.94% | 11.65% | 18.56% | 21.94% | 55.23% | 55.23% |
| 5 | 4.14% | 11.32% | 19.23% | 23.05% | 61.18% | 58.07% |
| 20 | 1.81% | 8.84% | 17.39% | 22.25% | 66.23% | 59.10% |

The largest single positive row is not dominant on its own; the largest five contribute roughly 9–12% of the signed net. The positive 5% tail is material, while the overall sign split remains close to even. The top-rank CSV contains the complete top 10 positive rows (and top 63/63/62), with keys, target, forecasts, saved losses, and cumulative shares: [`tail_contributions_by_horizon.csv`](../../reports/figures/2026-11-09_15-00-50_phase30_model_failure_attribution/tail_contributions_by_horizon.csv).

Largest positive row at each horizon:

| h | Fold / origin → target end | Actual RV | Ridge forecast | EWMA forecast | Ridge−EWMA loss |
|---|---|---:|---:|---:|---:|
| 1 | F1 / 2022-11-09 → 2022-11-10 | 0.00291087394656024 | 0.0000121207424674974 | 0.000246596314087211 | +225.33936435062452 |
| 5 | F3 / 2025-04-02 → 2025-04-09 | 0.014774183901412608 | 0.000260326130901353 | 0.0006045016462677847 | +31.469856692960533 |
| 20 | F3 / 2025-03-25 → 2025-04-23 | 0.01899835156682968 | 0.001290131809845691 | 0.0026068918835505765 | +6.734744875601614 |

For the 2025 h=5/h=20 cluster, target windows overlap substantially. The nearby origins are not independent episodes. Full rows and rankings remain in the CSV.

Post-hoc top-positive masking is explicitly counterfactual, not a replacement baseline. Leave-top-k-out means (denominator n−k) remain positive: h1 `4.414005601420581` (k=1; n=1,245) / `4.072704602938231` (k=5; n=1,241); h5 `0.5860895897463468` / `0.5439246425235645`; h20 `0.29571582503039306` / `0.2754227075974359`. For h1, k=1 matches the earlier rounded Phase 28.2 sensitivity (`4.414006`). The companion fixed-n zeroing values and exact denominators are in [`posthoc_sensitivity.csv`](../../reports/figures/2026-11-09_15-00-50_phase30_model_failure_attribution/posthoc_sensitivity.csv).

## 4. QLIKE component decomposition

For every saved pair,

\[
L(y,f_R)-L(y,f_E)=\log(f_R/f_E)+y(1/f_R-1/f_E).
\]

The identity was evaluated on all 3,727 rows. Maximum absolute row residuals are `2.842170943040401e-14` (h1), `3.552713678800501e-15` (h5), and `1.7763568394002505e-15` (h20). The separate reviewer found maximum difference from the saved decomposition `0`.

| h | Sum of log-ratio component | Sum of realized-variance/inverse-forecast component | Sum of paired delta |
|---|---:|---:|---:|
| 1 | −2,183.212151 | +7,903.988489 | +5,720.776338 |
| 5 | −749.507895 | +1,509.487112 | +759.979217 |
| 20 | −409.447918 | +781.687422 | +372.239505 |

The inverse-forecast term is the larger positive aggregate component; the log forecast-ratio term offsets some of it. For the largest row (h1, F1, origin 2022-11-09), the inverse component is `+228.35219875585426`, the log component `−3.0128344052297664`, and the sum `+225.3393643506245` versus saved delta `+225.33936435062452`. Ridge’s forecast is lower than EWMA’s on that row (`1.2121e-5` vs `2.4660e-4`) against target `0.00291087`. This is an exact arithmetic explanation for that row, not a claim about a feature or causal mechanism. All row components are in [`qlike_component_decomposition.csv`](../../reports/figures/2026-11-09_15-00-50_phase30_model_failure_attribution/qlike_component_decomposition.csv).

## 5. Forecast scale, extremes, and calibration descriptors

For forecast/actual ratio, the denominator is `max(actual_rv, 1e-12)`; all observed actuals are positive and exceed the floor. “Over” means forecast greater than actual; “under” means forecast less than actual. These are descriptive comparisons, not calibration probabilities.

| h | Model | Median forecast / actual | Over count / share | Under count / share | Median log(f/y) | q95 ratio | Targets ≤1e-8 | Floor hits |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Ridge | 0.482263 | 457 / 36.68% | 789 / 63.32% | −0.729265 | 114.8274 | 25 | 0 |
| 1 | EWMA | 2.608465 | 867 / 69.58% | 379 / 30.42% | +0.958756 | 546.3026 | 25 | 0 |
| 5 | Ridge | 0.714044 | 445 / 35.77% | 799 / 64.23% | −0.336811 | 3.8249 | 0 | 0 |
| 5 | EWMA | 1.243728 | 763 / 61.33% | 481 / 38.67% | +0.218114 | 5.9931 | 0 | 0 |
| 20 | Ridge | 0.865821 | 515 / 41.63% | 722 / 58.37% | −0.144077 | 2.3998 | 0 | 0 |
| 20 | EWMA | 1.080451 | 674 / 54.49% | 563 / 45.51% | +0.077378 | 3.6215 | 0 | 0 |

Near-zero means the predetermined descriptive threshold `actual_rv <= 1e-8`; 25 h1 rows meet it, while no h5/h20 rows do. The h1 target maximum is `0.0082618791798621371`; h5 maximum is `0.014774183901412608`; h20 maximum is `0.01931773213102075`. The corresponding top 1% target counts are 13 per horizon. Forecast and target ranges, quantiles, ratio quantiles, and absolute log errors are in [`forecast_scale_diagnostics.csv`](../../reports/figures/2026-11-09_15-00-50_phase30_model_failure_attribution/forecast_scale_diagnostics.csv).

Ridge’s median forecast/actual ratio is below one at each horizon and it underpredicts more often than EWMA. The ratio gap is largest at h1. The distribution is highly skewed near small h1 targets, as shown by the very large q95 ratios; that statistic should not be mistaken for a typical error. No forecast reached the frozen floor. The observed pattern is associated with the saved loss arithmetic; it does not establish why Ridge’s fitted forecasts have this scale.

## 6. Fold, time, and horizon stability

### Outer folds

| h | Fold | n | Mean delta | Median delta | Positive share | Top 5 absolute rows / total absolute delta |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 423 | +9.096159 | +1.982266 | 60.28% | 13.77% |
| 1 | 2 | 424 | +2.559011 | −0.149259 | 46.70% | 21.52% |
| 1 | 3 | 399 | +1.975139 | −0.260117 | 42.86% | 25.03% |
| 5 | 1 | 422 | +1.594771 | +0.915353 | 76.30% | 8.35% |
| 5 | 2 | 423 | +0.096715 | −0.001534 | 47.99% | 23.91% |
| 5 | 3 | 399 | +0.115478 | −0.035766 | 37.34% | 38.71% |
| 20 | 1 | 420 | +0.865717 | +0.426266 | 78.33% | 5.94% |
| 20 | 2 | 421 | −0.083283 | −0.013896 | 38.24% | 20.99% |
| 20 | 3 | 396 | +0.110355 | −0.021713 | 38.13% | 18.76% |

Fold 1 has the largest mean delta for all horizons. h1 remains positive in mean across all folds, but folds 2 and 3 have negative medians and fewer than half positive rows. h5’s aggregate positive mean is much larger in fold 1; folds 2 and 3 have small positive means despite negative medians and sign majorities favoring Ridge. At h20 fold 2 mean is negative, while fold 3’s small positive mean coexists with a negative median and 38.13% positive share. Thus positive pooled means do not describe a uniform fold-level pattern. Exact subtotals and all fold metrics are in [`fold_horizon_attribution.csv`](../../reports/figures/2026-11-09_15-00-50_phase30_model_failure_attribution/fold_horizon_attribution.csv).

Validation-origin date ranges differ across horizon because each horizon has its own eligible sample and purge rule; fold number is not the same calendar span at every h.

| h | Fold 1 origins | Fold 2 origins | Fold 3 origins |
|---|---|---|---|
| 1 | 2021-11-17–2023-07-26 | 2023-07-27–2025-04-03 | 2025-04-04–2026-11-04 |
| 5 | 2021-11-15–2023-07-21 | 2023-07-24–2025-03-28 | 2025-03-31–2026-10-29 |
| 20 | 2021-11-03–2023-07-07 | 2023-07-10–2025-03-12 | 2025-03-13–2026-10-08 |

### Calendar and common-origin views

The 20- and 60-origin rolling means were fixed before inspecting the rolling output. The chart [`rolling_paired_delta_means.png`](../../reports/figures/2026-11-09_15-00-50_phase30_model_failure_attribution/rolling_paired_delta_means.png) shows larger positive windows around 2022 and early 2025, followed by smaller oscillating windows. These are descriptive clusters in the saved sequence; no market-event explanation is assigned. There are 7,220 rolling windows in [`rolling_time_diagnostics.csv`](../../reports/figures/2026-11-09_15-00-50_phase30_model_failure_attribution/rolling_time_diagnostics.csv). Adjacent windows overlap, and h5/h20 forward labels overlap, so they are not independent events or uncertainty estimates.

There are 1,227 origin dates shared by all three horizons (`2021-11-17` through `2026-10-08`). Their horizon-specific mean deltas are h1 `4.5474551555790335`, h5 `0.62106063549536816`, and h20 `0.30567049280767034`; positive shares are 50.04%, 54.77%, and 52.24%. QLIKE targets and scales differ by horizon, so these values are not pooled or interpreted as a direct horizon ranking. Full shared-origin results are in [`horizon_common_origin_comparison.csv`](../../reports/figures/2026-11-09_15-00-50_phase30_model_failure_attribution/horizon_common_origin_comparison.csv).

## 7. XAUUSD historical context

The reproduced Phase 15.3 run’s manifest has 36/36 verified entries, but its saved classification is `UNVERIFIED_EXPLORATORY_REAL`; its recorded row-score replay maximum absolute discrepancy is `9.899958968162537e-07`. Its summary shows a positive Ridge-minus-EWMA mean at h1/h5/h20 and a negative h1 median. Because the asset, sample, source/provenance, features, model suite, and protocol differ—and the XAU evidence itself is unverified—the Phase 30 cross-asset status is `NOT_COMPARABLE`. No QLIKE scores are combined and no shared mechanism or replication is claimed. Details and hashes are in [`cross_asset_context.json`](../../reports/figures/2026-11-09_15-00-50_phase30_model_failure_attribution/cross_asset_context.json).

## 8. Independent review, execution, and integrity

The skeptical reviewer used a separate standard-library implementation, did not import Phase 28 production scoring or Phase 30 diagnostic code, and independently verified key uniqueness, all horizon means, top-five positive keys/values, all nine fold cells, scale descriptors, all 7,220 rolling-window counts, component identity, and original input hashes. The independent reviewer verdict is `PASS_WITH_LIMITATIONS`; exact recalculations, embedded reviewer source/hash, command/runtime, and interpretation checks are in [`independent_review.json`](../../reports/figures/2026-11-09_15-00-50_phase30_model_failure_attribution/independent_review.json).

Calculation sources and commands:

- Gate A: standalone scalar `csv`/`math.log` replay source is embedded at `#/independent_qlike_reconciliation/source_code` in `gate_a_reconciliation.json`; zero mismatch result recorded there.
- Loss distribution, tails, QLIKE decomposition, post-hoc sensitivity: [`loss_attribution.py`](../../reports/figures/2026-11-09_15-00-50_phase30_model_failure_attribution/loss_attribution.py), run with `python3 reports/figures/2026-11-09_15-00-50_phase30_model_failure_attribution/loss_attribution.py` (Python 3.14.5, macOS arm64).
- Scale, fold, rolling, and common-origin diagnostics: [`phase30_scale_stability.py`](../../reports/figures/2026-11-09_15-00-50_phase30_model_failure_attribution/phase30_scale_stability.py), run with `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python reports/figures/2026-11-09_15-00-50_phase30_model_failure_attribution/phase30_scale_stability.py` (Python 3.13.9, Matplotlib 3.11.2, macOS 26.6.2 arm64).
- Focused integrity tests: `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m unittest reports/figures/2026-11-09_15-00-50_phase30_model_failure_attribution/test_loss_attribution.py -v` — 4 passed, 0 failed.

Run chronology: Gate A passed before B diagnostics; each B track used only the frozen CSV. During the first attempts, both tracks briefly wrote the overlapping component/sensitivity paths. The final files were regenerated by their named owners, then the independent reviewer recomputed the component identity and sensitivity-related summaries. These ownership corrections did not touch historical inputs. No placeholder or Phase 29 quarantine metric is used. `compileall` over `src/quant`, `tests`, and the Phase 30 run files passed using a cache outside the repository; `git diff --check` passed. The full repository test suite was not run because this bounded evidence-only task did not change application code, and broad tests were outside the no-database diagnostic scope. The run manifest at [`run_manifest.json`](../../reports/figures/2026-11-09_15-00-50_phase30_model_failure_attribution/run_manifest.json) lists and verifies all 19 generated deliverables, including this report; its own hash is omitted to avoid self-reference.

Original Phase 28.2 inputs remained byte-identical before/after the run; Phase 28.2, 29.1, and 29.2 manifests verified at 26/26, 13/13, and 15/15. The Phase 21 ledger was not opened or queried. Phase 29’s historical score mismatch remains unknown; source completeness, provider identity/clock, point-in-time semantics, and untouched holdout status remain unverified.

## 9. Evidence ledger and research decision

- **OBSERVED:** row-wise loss distributions, positive/negative contribution totals, forecast/actual ratios, fold summaries, origin dates, and rolling summaries in the preserved development-sample rows.
- **DERIVED:** QLIKE component identity and aggregate decomposition; independent sums, medians, sign shares, and contribution ranks.
- **POST_HOC_HYPOTHESIS:** low Ridge forecast scale relative to realized variance is associated with the positive inverse-forecast loss component in this sample. This is an arithmetic association, not a causal explanation or a tested predictive hypothesis.
- **UNKNOWN:** why Ridge forecasts took those values; source/PIT and holdout validity; the original Phase 29 mismatch cause.
- **NOT_COMPARABLE:** Phase 15.3 XAUUSD versus ^GSPC.

**Terminal decision: `DIAGNOSTIC_ATTRIBUTION_COMPLETE_NO_NEW_MODEL_EVIDENCE`.** The certified frozen result is explained descriptively: a near-even row sign split and small medians coexist with positive means because positive tail losses are larger, the inverse-forecast QLIKE component dominates the negative log component, and the pooled effect is fold/time uneven. No feature is blamed, no causal market mechanism is established, and no new model evidence or future hypothesis is advanced. Keep Phase 28.2’s historical `BOUNDED_OFFLINE_NEGATIVE_RESULT` unchanged. Stop this frozen candidate family. If research continues, the next useful step is to establish authenticated point-in-time source and holdout evidence from independent prospective observations before drafting a separately preregistered protocol; this diagnostic supplies no confirmatory hypothesis to test.
