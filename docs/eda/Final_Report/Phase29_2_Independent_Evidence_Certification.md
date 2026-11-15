# Phase 29.2 — Independent Evidence Certification

**Run:** `reports/figures/2026-11-09_14-00-00_phase29_2_independent_certification/`  
**Scope:** saved Phase 28.2 evidence replay (Track A), Phase 21 ledger byte preservation (Track B), and bounded Phase 29 failure-log search.  
**Decision:** Track A `QLIKE_EVIDENCE_CERTIFIED` against the hash-verified Phase 28.2 source and recorded runtime. Track B `LEDGER_BYTES_UNCHANGED` at the observed path; logical ledger integrity was not revalidated. Historical Phase 29 cause remains `HISTORICAL_FAILURE_CAUSE_UNKNOWN`.

## 1. Executive summary

Two separately authored implementations independently recomputed all 7,454 saved Phase 28.2 model-row QLIKE scores and all 3,727 paired Ridge-minus-EWMA deltas from the preserved CSV. Both found zero row mismatches at the frozen absolute tolerance `1e-12`; the maximum absolute score and delta errors were `0.0`. The score-only replay used Python scalar floats and `math.log`, without importing the production scorer. A separate reviewer implementation independently confirmed the rows, paired summaries, and bootstrap results.

The independently recomputed paired mean deltas are positive at all three horizons: h=1 `+4.5913132729688995`, h=5 `+0.6109157690897665`, h=20 `+0.30092118400417744`. The saved 10,000-replicate, one-sided Bonferroni upper bounds are also positive: `+5.55409230759547`, `+0.856966532241623`, and `+0.5329297046829354`. The frozen improvement rule therefore remains unmet. The historical decision remains `BOUNDED_OFFLINE_NEGATIVE_RESULT`.

The bootstrap replay matches the saved source/runtime behavior; the separate reviewer reproduced all saved bounds exactly. The scalar independent implementation differed from the saved h=5 bootstrap mean and upper bound by at most `1.1102230246251565e-16`, consistent with floating-point reduction. The protocol JSON does not itself name the RNG algorithm or quantile interpolation; those are recoverable from the hash-verified producer source and recorded NumPy 2.3.5 runtime. This is certification against those preserved implementation artifacts, not a portable RNG contract independent of that source/runtime.

The current Phase 21 file hashed to its saved anchor `657f679a…` on repeated reads. An earlier `e5e3d918…` value recorded in `EDA_MISSION.md` was not reproduced; its cause is unknown. The main database was not opened or copied. A 32,768-byte SHM sidecar remains, and no safe consistent SQLite snapshot was established, so logical chain and event contents remain unverified.

## 2. Evidence inventory

All sizes and hashes below are exact byte-level observations. Manifest consistency verifies listed bytes, not mathematical validity.

| Evidence | Size / schema | SHA-256 | Result |
|---|---:|---|---|
| Phase 28.2 manifest: [`run_manifest.json`](../../reports/figures/2026-11-09_10-36-00_phase28_2_gspc_variance_execution/run_manifest.json) | 7,346 B; 26 file entries | `30afa0bd87673172716640686ac588a79163d4a485112759486a80b2c5258587` | 26/26 entries verified; manifest self-hash `c18b3f1d10da63db9a260c308c4d348d47fcc35c7d6f4392ead231e32ee99ca2` |
| Phase 28.2 frozen protocol: [`frozen_protocol.json`](../../reports/figures/2026-11-09_10-36-00_phase28_2_gspc_variance_execution/frozen_protocol.json) | 3,884 B; protocol JSON | `f8b09ef895df3caace5effd2621352c3111e4d5fc1efe0b35648aa6847f99c39` | Embedded canonical protocol digest `a6bdecf41d55ce99dbeb06a177936fd8c785b846269469743a8179fc53b447ef` |
| Phase 28.2 paired rows: [`paired_forecasts.csv`](../../reports/figures/2026-11-09_10-36-00_phase28_2_gspc_variance_execution/paired_forecasts.csv) | 574,714 B; 10 columns, 3,727 rows | `f0f1cba361517939d06fc14b58297e95bc037a2d7861c1808bb03c23d543ac07` | Inputs sufficient for offline row-score replay |
| Phase 28.2 fold summaries: [`fold_metrics.csv`](../../reports/figures/2026-11-09_10-36-00_phase28_2_gspc_variance_execution/fold_metrics.csv) | 1,321 B; 11 columns, 9 rows | `8cdf5747e1a020048e7187b965c572cf7b50dce9a4abfba41b6e7d8df24fb2fc` | Compared against independent fold means |
| Phase 28.2 results: [`model_results.json`](../../reports/figures/2026-11-09_10-36-00_phase28_2_gspc_variance_execution/model_results.json) | 13,733 B; JSON | `02bd8e49790d00154d340d52d53aa051e3c7372548b311fcc3bd2ff2ad14eeef` | Compared against pooled and bootstrap replay |
| Phase 28.2 scorer: [`model_execution.py`](../../reports/figures/2026-11-09_10-36-00_phase28_2_gspc_variance_execution/model_execution.py) | 17,889 B; Python source | `237cabe35efaefe36066325672e33988bebc87de968079d8d7c2278df74a1302` | Hash matches the historical bundle |
| Phase 28.2 Gate E: [`independent_reviews.json`](../../reports/figures/2026-11-09_10-36-00_phase28_2_gspc_variance_execution/independent_reviews.json) | 2,448 B; JSON | `694f4234292006a23c920e9bb4f9a7e821653e0880653460fa305779dbe4657e` | Prior attestation; executable reviewer code absent |
| Phase 29 source: [`phase29_diagnostics.py`](../../reports/figures/2026-11-09_11-54-44_phase29_baseline_failure_attribution/phase29_diagnostics.py) | 33,913 B; Python source | `3408e4b51ef6277483c67556276099b65048b378ce2717b23aadf999165082c7` | Failure gate and source path inspected |
| Phase 29.1 manifest: [`run_manifest.json`](../../reports/figures/2026-11-09_12-42-54_phase29_1_qlike_provenance_audit/run_manifest.json) | 4,069 B; 13 artifacts | `bce3fa22961815db7107281179a4a7f9277d5cf4ef888af9ed953840eaad608c` | 13/13 entries verified |
| Phase 29.1 review: [`independent_review.json`](../../reports/figures/2026-11-09_12-42-54_phase29_1_qlike_provenance_audit/independent_review.json) | 9,840 B; JSON | `029d04e177f59c3241f946ca85cc34b84cb86045ae7030c109dac79aa3bb782a` | `AUDIT_TRAIL_UNCERTIFIED`; did not recompute rows |
| Phase 29.2 independent score source: [`independent_qlike_audit.py`](../../reports/figures/2026-11-09_14-00-00_phase29_2_independent_certification/independent_qlike_audit.py) | 17,180 B; Python | `34f4d2de839eb5b341605158881921c7725f5ccf747b36178cac37b51a95b1c1` | Independent scalar scorer and bootstrap reconstruction |
| Separate reviewer source: [`independent_reviewer_replay.py`](../../reports/figures/2026-11-09_14-00-00_phase29_2_independent_certification/independent_reviewer_replay.py) | 4,756 B; Python | `6a3d5c4cdca571150681b03ca03d340cc0166fe9f59d10a9d88989ddcdfd3c76` | Separate independently executed replay |
| Separate reviewer decision: [`independent_review.json`](../../reports/figures/2026-11-09_14-00-00_phase29_2_independent_certification/independent_review.json) | 7,203 B; JSON | `4c121bc1a6a7a15319403620d871118226da22010f2b257dc5da2a893b50e625` | Track A passes; Track B bytes match, logical state unverified |

The full run-folder file inventory and hashes are in [`run_manifest.json`](../../reports/figures/2026-11-09_14-00-00_phase29_2_independent_certification/run_manifest.json); the preflight inventory is [`preflight_evidence_inventory.json`](../../reports/figures/2026-11-09_14-00-00_phase29_2_independent_certification/preflight_evidence_inventory.json). Original Phase 28.2 and 29.1 manifests were rechecked after execution. Phase 28.2 input hashes recorded before and after Track A were identical (`INPUTS_UNCHANGED` in [`input_integrity.json`](../../reports/figures/2026-11-09_14-00-00_phase29_2_independent_certification/input_integrity.json)).

## 3. Original Phase 29 failure reconstruction

**Recovered observation:** the preserved `EDA_MISSION.md` checkpoint records the Phase 29 invocation error `ValueError: row score mismatch (ridge)` at a threshold of `1e-12`. The raise is at [`phase29_diagnostics.py:436–437`](../../reports/figures/2026-11-09_11-54-44_phase29_baseline_failure_attribution/phase29_diagnostics.py). It follows a maximum absolute comparison between each same-row saved score and a newly scored value (`:424–440`). The code uses the same row’s `actual_rv` and model forecast; it does not join the model score series by positional row order. The frame validator checks key nulls, duplicates, allowed horizons/folds and canonical sort (`:105–120`).

No failing horizon, fold, origin key, saved or recomputed score, absolute/relative error, stdout/stderr, traceback, or Phase 29 runtime banner was found. The bounded repository search found no contemporaneous failure log. Later Phase 29.1 and 29.2 passes concern the preserved data and do not reconstruct the earlier process state. Exact evidence and missing fields are recorded in [`phase29_historical_failure_evidence.json`](../../reports/figures/2026-11-09_14-00-00_phase29_2_independent_certification/phase29_historical_failure_evidence.json). Therefore the cause remains `HISTORICAL_FAILURE_CAUSE_UNKNOWN`; rounding, parsing, runtime, or ordering explanations would be speculation.

Phase 29 calls `_reconcile` before tail, magnitude, fold, and numerical output generation (`phase29_diagnostics.py:477–515`). Its 11 post-stop derivatives remain quarantined under [`phase29_quarantine_index.json`](../../reports/figures/2026-11-09_12-42-54_phase29_1_qlike_provenance_audit/phase29_quarantine_index.json): score/tail JSON status records, two CSVs with blank metric fields, a numerical status audit, three not-estimable figures, a cross-asset matrix and its Markdown rendering, and a planning registry. They are not certified empirical results. Their file names and hashes are preserved in the quarantine index; no consumer was found in the inspected artifacts.

## 4. QLIKE numerical contract

The frozen score is implemented at [`model_execution.py:28–35`](../../reports/figures/2026-11-09_10-36-00_phase28_2_gspc_variance_execution/model_execution.py):

\[
L(y,f)=\log(\max(f,10^{-12}))+\frac{y}{\max(f,10^{-12})}.
\]

Inputs are cast to binary64. The scorer requires aligned, nonempty one-dimensional vectors, finite nonnegative targets, and finite positive forecasts. It floors positive forecasts below `1e-12`; it permits target zero; negative target, nonpositive forecast, NaN, or infinity raises. The logarithm is NumPy `log` in production; independent implementations used scalar `math.log`. Row CSV floats use `%.17g` serialization. Ridge training transforms the target with `log(max(y,1e-12))` and clips predicted log variance before exponentiation (`model_execution.py:38–48`).

The study target is cumulative, unannualized realized variance over the next h native observations, as specified in `frozen_protocol.json`. The comparison is Ridge QLIKE minus EWMA QLIKE on paired rows. Fold aggregation and pooled summaries use matched row counts. The bootstrap is 10,000 circular moving-block replicates, seed 2701, independently within each fold; block length is `min(n,max(h,ceil(n^(1/3)))`; fold means are pooled by row count; the one-sided Bonferroni percentile is 98.333333% for three horizons.

## 5. Forecast-level replay and results

The saved table schema is `horizon, outer_fold, origin_date, target_end_date, actual_rv, ridge_forecast, ewma_forecast, ridge_qlike, ewma_qlike, delta_ridge_minus_ewma`. Its unique key is `(horizon, outer_fold, origin_date, target_end_date)`. There are 3,727 unique keys and no duplicates; origin dates are strictly increasing within each horizon. The saved table contains enough information to independently recompute every score without PostgreSQL.

| Horizon | Rows | Fold counts (1 / 2 / 3) |
|---|---:|---:|
| 1 | 1,246 | 423 / 424 / 399 |
| 5 | 1,244 | 422 / 423 / 399 |
| 20 | 1,237 | 420 / 421 / 396 |
| **Total** | **3,727** | |

All 3,727 Ridge scores, 3,727 EWMA scores, and 3,727 paired deltas matched exactly in the scalar replay: maximum absolute, relative, and ULP errors all `0`; count above `1e-12` was `0`; no first mismatch key exists. The separate reviewer independently confirmed the same. The recomputed score digests are Ridge `69fedd8f7733f4746f3a502d4f7bdac8281380d4e64657f79c3289fd69f1869f`, EWMA `e4a1e4fe9e762526d63bad9a13f534ffa70bcc6a7aa2ff3f9829f7b13b85cf3d`.

Finite positive ranges: target `1.8775862872214475e-12`–`0.01931773213102075`; Ridge forecast `9.87399188368279e-06`–`0.036137564908009824`; EWMA forecast `2.1406585536523562e-05`–`0.01847037534163523`. No target or forecast was nonfinite; no target or forecast was nonpositive; neither model had a forecast-floor activation. The file has internal row-key integrity, but source completeness against an independent original market-source keyset cannot be proved without that source snapshot.

### Fold-level means

Each cell below is `Ridge mean / EWMA mean / mean paired delta` for the indicated saved fold rows.

| Horizon | Fold 1 | Fold 2 | Fold 3 | Pooled paired mean |
|---|---|---|---|---:|
| 1 | `1.3362194490706707 / -7.7599395472727286 / 9.096158996343398` (n=423) | `-5.9412246728396472 / -8.5002352604822509 / 2.5590105876426033` (n=424) | `-6.4382444370820222 / -8.4133837691760753 / 1.9751393320940542` (n=399) | **4.5913132729688995** |
| 5 | `-4.5364114816943824 / -6.1311823690486795 / 1.5947708873542965` (n=422) | `-6.8410340414475552 / -6.9377487429808822 / 0.096714701533326036` (n=423) | `-6.6109414188203699 / -6.7264190717916978 / 0.11547765297132712` (n=399) | **0.6109157690897665** |
| 20 | `-3.8319854239191544 / -4.6977025480755605 / 0.865717124156406` (n=420) | `-5.548086951407071 / -5.4648037377193246 / -0.083283213687746591` (n=421) | `-5.1525600669687774 / -5.2629149796708434 / 0.11035491270206631` (n=396) | **0.30092118400417744** |

Independent fold and pooled summaries differ from saved summaries by at most `1.7763568394002505e-15`. Small absolute mean variations are reduction-order floating-point effects; paired deltas reproduce at the shown precision.

### Frozen uncertainty replay

| h | Block lengths by fold | Replicates / seed | Paired point mean | Bootstrap mean | Saved/replayed one-sided upper bound |
|---|---|---|---:|---:|---:|
| 1 | 8 / 8 / 8 | 10,000 / 2701 | 4.5913132729688995 | 4.592900577797478 | 5.55409230759547 |
| 5 | 8 / 8 / 8 | 10,000 / 2701 | 0.6109157690897665 | 0.6114542562327205 | 0.856966532241623 |
| 20 | 20 / 20 / 20 | 10,000 / 2701 | 0.30092118400417744 | 0.29983283750582684 | 0.5329297046829354 |

The separate reviewer replayed the saved bootstrap means and bounds exactly. The independent scalar implementation’s maximum absolute discrepancy was `1.1102230246251565e-16` (h=5); other reported values matched exactly. Producer source uses `numpy.random.default_rng` and `np.quantile`; the recorded historical runtime is Python 3.13.9, NumPy 2.3.5, pandas 2.3.3, scikit-learn 1.9.1. The protocol-only RNG/quantile contract is not portable without those source/runtime details, but the frozen source/runtime replay is independently reproduced.

## 6. Model, source and provenance limits

The recorded model is Ridge versus EWMA, horizons 1, 5 and 20, with four frozen features; alpha grid `{0.1, 1, 10}`; scaling fit inside training; log-variance target; and prediction clipping at the frozen floor/upper log cap. EWMA lambda is `0.94`. The preserved protocol, fold contract and source hashes were verified; this certification does not refit or validate those models.

Source is labelled `yfinance`, while provider symbol, exchange, and interval were not supplied. Raw prices are not persisted. The artifacts do not establish point-in-time availability/revision clocks, bar completion, session/calendar rules, or an independently authenticated holdout. The score table therefore certifies its saved arithmetic and comparisons; it does not certify source completeness or PIT correctness.

## 7. Independent reviewer readiness and decisions

The separate reviewer executed `independent_reviewer_replay.py` (exit 0) in Python 3.13.9 / NumPy 2.3.5 and independently recomputed all 7,454 scores, paired deltas, fold/pooled metrics, and 10,000-replicate uncertainty. The reviewer’s JSON records exact input digests, command, method, results, test command, and track-specific conclusions. Focused tests passed: 3 run, 3 passed, 0 failed. An initial attempt with system Python 3.14 could not import NumPy; the successful prescribed project-environment command was then run and recorded.

- **Track A:** `QLIKE_EVIDENCE_CERTIFIED` for the preserved Phase 28.2 scores, paired results, fold/pooled summaries, and bootstrap replay against the hash-verified source and recorded runtime. This does not change the historical `BOUNDED_OFFLINE_NEGATIVE_RESULT`, promote Ridge, or certify data lineage/PIT.
- **Track B:** `LEDGER_BYTES_UNCHANGED` for the observed Phase 21 file versus saved anchor, while logical integrity remains `NOT_REVALIDATED_IN_THIS_AUDIT`.
- **Historical Phase 29:** `HISTORICAL_FAILURE_CAUSE_UNKNOWN`.

## 8. Phase 21 preservation status

Current ledger path: `reports/figures/2026-11-08_18-42-00_xauusd_phase21_forward/forecast_ledger.sqlite`. The saved Phase25 byte anchor, reiterated in Phase28.2 and Phase29.1, is `657f679a5f9380b6643669a954674d9cc6937deb0a1e22585953b124cd509d72` (98,304 B). Phase29.2 hashed that exact path twice; both reads returned that SHA, 98,304 B, same inode/device and unchanged file times. The earlier `e5e3d9185bb3932742b02b13ad69b9d85448a0adac28c60f358bb093bf2478ef` note in `EDA_MISSION.md` has no contemporaneous hash-command log and was not reproduced. Do not infer why it differs.

Sidecars: WAL exists, 0 B, SHA-256 `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`; SHM exists, 32,768 B, SHA-256 `fd4c9fda9cd3f9ae7c962b0ddf37232294d55580e1aa165aa06129b8549389eb`; rollback journal absent. `lsof` saw no open descriptor at one observation, which does not establish writer absence at other times. Because SHM persisted and no authenticated complete-snapshot procedure was established, no forensic copy was made and SQLite was not opened. Chain head, schema, logical event content, and record links were not revalidated.

## 9. Preservation and execution record

Phase 28.2 manifest entries verified 26/26 before and after. Phase 29.1 manifest entries verified 13/13 before and after. Critical Track A input hashes and sizes match in [`input_integrity.json`](../../reports/figures/2026-11-09_14-00-00_phase29_2_independent_certification/input_integrity.json); both manifest rechecks and the postflight hash comparison are in [`postflight_evidence_integrity.json`](../../reports/figures/2026-11-09_14-00-00_phase29_2_independent_certification/postflight_evidence_integrity.json). The Phase 21 main file was only hashed/stat-ed; no SQLite operation occurred. No PostgreSQL access, provider fetch, model fitting, tuning, new target construction, forecast commitment, or source/ledger mutation occurred.

Repository HEAD remained `9e5454c07abad349c7e9669c8c08474fc9e5a970`. Pre-existing worktree status was 441 entries at preflight; the Phase29.2 artifacts and this report are new, and the shared `EDA_MISSION.md` checkpoint was appended by the Chief. No historical result, protocol, original manifest, or ledger was changed by this run.

## 10. Evidence-backed answers and minimum next steps

1. **Did all 7,454 independent QLIKE scores match?** Yes. 3,727 Ridge plus 3,727 EWMA; max absolute, relative, and ULP error `0`; zero mismatches above `1e-12`; no first mismatch key.
2. **Were paired differences and full-precision per-horizon point estimates independently reproduced?** Yes. All 3,727 deltas had zero error. Pooled paired means are `4.5913132729688995`, `0.6109157690897665`, and `0.30092118400417744`; fold/pooled summary discrepancies are at most `1.7763568394002505e-15`.
3. **Could the frozen bootstrap bounds be reproduced?** Yes, against the preserved source and recorded runtime. The separate reviewer exactly reproduced all saved means/bounds; the scalar implementation differs by at most `1.11e-16`. The protocol JSON alone omits RNG and interpolation identity, so this is not a portable protocol-only guarantee.
4. **Can the Phase 28.2 score/uncertainty evidence status be upgraded?** Yes: `QLIKE_EVIDENCE_CERTIFIED` for saved-score, paired, aggregate, and source/runtime bootstrap arithmetic. The historical research decision remains `BOUNDED_OFFLINE_NEGATIVE_RESULT`; no promotion follows.
5. **Is the original Phase 29 failure cause proved?** No. `HISTORICAL_FAILURE_CAUSE_UNKNOWN`; the failing row and captured traceback/output were not preserved.
6. **What is the current ledger hash and sidecar state?** Current repeated SHA-256 is `657f679a…` (98,304 B), matching the saved anchor. WAL is empty, SHM is 32,768 B, journal absent. Earlier `e5e3…` observation remains unreproduced.
7. **Was a safe SQLite copy made and chain verified?** No. SHM remained and a complete stable snapshot could not be established. Original SQLite was not opened; logical chain and events remain unverified.
8. **Were original files unchanged?** All Phase 28.2 listed artifacts (26/26), Phase 29.1 artifacts (13/13), and Track A critical inputs remained hash-identical across the audit. Phase21 main-file hash matched its saved anchor on two current reads. The earlier `e5e3…` note is an unresolved, unreproduced exception in the prior checkpoint, not a current measured change.
9. **What data limitations remain?** Provider identity details, source-origin completeness, PIT/revision clocks, bar completion, and authenticated holdout provenance remain unverified; raw prices are not saved.
10. **Smallest safe next action per track?** Track A: retain the arithmetic certificate and historical negative decision; if broader empirical validity is needed, run a separately scoped source/PIT provenance audit with authenticated source evidence, without new feature/model work. Track B: no further byte action is required for the current anchor match; if logical ledger verification is required, first establish a safe, complete sidecar-aware copy method, inspect only that copy read-only, and keep the original untouched.

**Overall:** Phase 28.2’s saved numerical comparison is independently reproducible and certified against the preserved implementation/runtime. The earlier Phase 29 exception, source/PIT provenance, and Phase 21 logical chain remain unresolved in their separate scopes.
