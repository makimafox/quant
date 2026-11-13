# Phase 29.1 — QLIKE Provenance Audit

## Executive decision

**Terminal Phase 29.1 decision: `REPLAY_MATCH_PRIOR_FAILURE_UNEXPLAINED`.** The current hash-verified Phase 28.2 paired artifact reproduces exactly under the frozen formula: 3,727 Ridge and 3,727 EWMA row scores, with absolute error 0 for every row; no duplicate composite keys; paired delta identities also match. The prior Phase29 run reported a Ridge error greater than `1e-12`, but neither the exact magnitude, first/worst key, nor a preserved execution log exists. Its cause remains unknown.

**Frozen data identity (metadata only):** the original ^GSPC snapshot records 2,513 rows from 2016-11-07 through 2026-11-05, in a read-only repeatable-read transaction. Full row-key digest is `db306fe4d60067d9d00f85968c5cdee9c90dbb904728ad79a90159cd5eb43bf1`; ordered-close digest is `a8a294ea0cccd4942edf79500d23733c0ac144a45e457859df357c1fd8ffc534`. These are prior frozen claims; Phase29.1 did not query PostgreSQL or revalidate the live warehouse. The target remains forward cumulative realized variance over the next `h` native observations.


**Independent reviewer verdict: `AUDIT_TRAIL_UNCERTIFIED`.** The reviewer verified source and artifact hashes but did not independently recompute the rows. Therefore this is a successful current replay with an unresolved prior incident, not a certified reconciliation of the earlier Phase29 process.

**Phase 28.2 archived decision:** remains `BOUNDED_OFFLINE_NEGATIVE_RESULT`. Its evidence status is `UNDER_INTEGRITY_REVIEW` until the earlier Phase29 exception is explained or separately adjudicated. Reported means and upper bounds remain historical recorded figures; this audit did not recompute pooled scores, intervals or bootstrap results and does not change the archived decision.

## Gate summary

| Gate | Result | Evidence and limits |
|---|---|---|
| 0 — inventory / integrity | `PASS_WITH_LIMITATIONS` | Phase28.2 manifest self-hash and all 26 entries verify. Phase28.1’s manifest is 16/17 only because its `EDA_MISSION.md` digest is stale after later checkpoint updates; the other 16 match. Full inventory covers 71 sources. |
| 1 — formula contract | `PASS` | Both frozen protocol copies are byte-identical (raw file SHA-256 `f8b09ef895df3caace5effd2621352c3111e4d5fc1efe0b35648aa6847f99c39`; embedded canonical protocol digest `a6bdecf41d55ce99dbeb06a177936fd8c785b846269469743a8179fc53b447ef`). Frozen, Phase28.2 scorer and Phase29 replayer use `log(max(f,1e-12)) + y/max(f,1e-12)` and binary64 `float` inputs. |
| 2 — row reconciliation | `CURRENT_REPLAY_EXACT; HISTORICAL_FAILURE_UNEXPLAINED` | Inline NumPy implementation, no scorer/replayer import. 3,727 keys unique, expected horizon counts match, all row QLIKE errors exactly 0, all paired delta checks match. The executed Phase29.1 snapshot did not itself explicitly guard saved-score/delta finiteness before arithmetic. The original Phase29 pre-score validator reportedly did so before the recorded exception, but that check survives only in transcript; reviewer did not independently recompute. External source-native complete keyset is unavailable without a prohibited requery. |
| 3 — runtime / chain of custody | `PARTIAL` | Phase28.2 scorer, row CSV and results match manifest hashes. Current Python/NumPy/Pandas match recorded Phase28.2 versions. The prior Phase29 process runtime, executed byte hash at invocation, first mismatch key and exception payload are not preserved. |
| 4 — Phase29 quarantine | `PASS_WITH_LIMITATIONS` | Eleven stopped-gate stubs and post-gate derivatives are individually hash-indexed and blocked from empirical use. No prior files were deleted or rewritten. |
| 5 — bounded reproduction | `CURRENT ARTIFACTS REPLAY; PRIOR EVENT UNRESOLVED` | Two targeted passes maximum were observed: an initial scalar attempt ended before persisting metrics; the final saved keyed replay has exact results. No third row pass was performed. |
| 6 — independent review | `AUDIT_TRAIL_UNCERTIFIED` | Reviewer did not open Phase28 row values or rerun a numerical implementation; no independent numeric certificate is claimed. |

## Formula and score provenance

| Source | Expression / stored quantity | Precision and trust |
|---|---|---|
| Frozen Phase28.1/28.2 protocol | `log(max(f,1e-12)) + y/max(f,1e-12)` | Byte-identical protocol copies, raw file SHA-256 `f8b09ef895df3caace5effd2621352c3111e4d5fc1efe0b35648aa6847f99c39` (embedded digest `a6bdecf41d55ce99dbeb06a177936fd8c785b846269469743a8179fc53b447ef`); lower is better on matched origin/target keys within horizon. |
| Phase28.2 scorer `model_execution.py::qlike` | `np.log(safe) + y/safe`, `safe=np.maximum(f,1e-12)` | NumPy `dtype=float`; outputs stored as Python floats. CSV uses `float_format="%.17g"`. Source SHA-256 `237cabe35efaefe36066325672e33988bebc87de968079d8d7c2278df74a1302`. |
| Phase29 original replayer | Same formula and floor; compares saved row score with absolute error threshold `1e-12` | On failure raises `ValueError` without persisting the actual maximum or key. Source SHA-256 `3408e4b51ef6277483c67556276099b65048b378ce2717b23aadf999165082c7`. |
| Phase29.1 independent inline replay | Same frozen expression, inline; does not import either scoring function | Uses the exact manifest-verified saved CSV. Executed source snapshot SHA-256 `b9964d9f576faa8172a742c931809f481d7c9f1204e5539f9240f0395e6cebeb`. |

The common alternative `y/f - log(y/f) - 1` differs by a target-only term for positive `y`; it is not the frozen row-score expression. No formula discrepancy was found in the inspected code copies. Exact present-row matches also disfavor CSV decimal truncation as an explanation for the present data. Neither finding reconstructs the failed Phase29 process.

## Row-level reconciliation

| Horizon | Rows | Folds (1 / 2 / 3) | Ridge mismatches `>1e-12` | Ridge max absolute error | EWMA mismatches | EWMA max absolute error |
|---|---:|---|---:|---:|---:|---:|
| 1 | 1,246 | 423 / 424 / 399 | 0 | 0 | 0 | 0 |
| 5 | 1,244 | 422 / 423 / 399 | 0 | 0 | 0 | 0 |
| 20 | 1,237 | 420 / 421 / 396 | 0 | 0 | 0 | 0 |
| **Total** | **3,727** | **1,265 / 1,268 / 1,194** | **0** | **0** | **0** | **0** |


### Frozen outer-fold windows (from Phase28.2 metadata)

These date windows, purges and validation target-end windows are copied from the verified `dataset_fold_audit.json`/`fold_contract.json`, not rebuilt from prices.

| h | Fold | Train origin range (n) | Purge origins | Validation origin range (n) | Validation target-end range |
|---:|---:|---|---|---|---|
| 1 | 1 | 2016-12-06..2021-11-15 (1,245) | 2021-11-16 (1) | 2021-11-17..2023-07-26 (423) | 2021-11-18..2023-07-27 |
| 1 | 2 | 2016-12-06..2023-07-25 (1,668) | 2023-07-26 (1) | 2023-07-27..2025-04-03 (424) | 2023-07-28..2025-04-04 |
| 1 | 3 | 2016-12-06..2025-04-02 (2,092) | 2025-04-03 (1) | 2025-04-04..2026-11-04 (399) | 2025-04-07..2026-11-05 |
| 5 | 1 | 2016-12-06..2021-11-05 (1,239) | 2021-11-08..2021-11-12 (5) | 2021-11-15..2023-07-21 (422) | 2021-11-22..2023-07-28 |
| 5 | 2 | 2016-12-06..2023-07-14 (1,661) | 2023-07-17..2023-07-21 (5) | 2023-07-24..2025-03-28 (423) | 2023-07-31..2025-04-04 |
| 5 | 3 | 2016-12-06..2025-03-21 (2,084) | 2025-03-24..2025-03-28 (5) | 2025-03-31..2026-10-29 (399) | 2025-04-07..2026-11-05 |
| 20 | 1 | 2016-12-06..2021-10-05 (1,216) | 2021-10-06..2021-11-02 (20) | 2021-11-03..2023-07-07 (420) | 2021-12-02..2023-08-04 |
| 20 | 2 | 2016-12-06..2023-06-07 (1,636) | 2023-06-08..2023-07-07 (20) | 2023-07-10..2025-03-12 (421) | 2023-08-07..2025-04-09 |
| 20 | 3 | 2016-12-06..2025-02-11 (2,057) | 2025-02-12..2025-03-12 (20) | 2025-03-13..2026-10-08 (396) | 2025-04-10..2026-11-05 |

The saved composite key `(horizon, outer_fold, origin_date, target_end_date)` is unique for every record. Paired delta was recomputed as saved Ridge QLIKE minus saved EWMA QLIKE and had zero mismatches. Because no independent full expected key list survives outside the row artifact and source querying is forbidden, omitted or extra source-origin records cannot be ruled out solely by this check. Date ranges and purge rules remain those in the frozen fold/source contracts; current source-native index membership was not rebuilt.

**Current worst absolute error:** `0` (tie across all rows). The deterministic first row in saved canonical CSV order is `h=1, fold=1, origin=2021-11-17, target_end=2021-11-18`; saved and replayed Ridge score are both `-10.369617495294493`. It is not a mismatch. **Current first mismatch:** none. **Prior Phase29 first/worst mismatch:** unavailable; only `>1e-12` was retained, with no key or exact max.

## Provenance chain and hypotheses

Phase28.1 protocol → Phase28.2 scorer → saved forecasts/targets/losses → current Phase29.1 replay is supported by byte-identical protocol, a valid 26-entry Phase28.2 manifest, and exact current row-level equality. Phase28.2 recorded Python 3.13.9, NumPy 2.3.5, Pandas 2.3.3 and scikit-learn 1.9.1; current audit runtime reports the same versions. Current `uv.lock` (SHA-256 `390577fc763556c3cc373c06c61ac76f134ac30d2a14445dc7cc09e7cbb3a3f8`) pins the same NumPy/Pandas/scikit-learn/SciPy/Matplotlib versions observed now, but no evidence binds that lockfile to either historical process. Phase28 platform/BLAS/hash-seed details and the prior Phase29 runtime remain unknown.

The prior Phase29 command is known only from the executor’s tool transcript: `PYTHONPATH=reports/figures/2026-11-09_11-54-44_phase29_baseline_failure_attribution python -m phase29_diagnostics`. Its traceback reportedly reached the Ridge score identity at line 437 after artifact and paired-frame validation. No standalone stdout/traceback, runtime banner, process hash log, or row-level max/key was saved. That prevents attribution among transient invocation/runtime state, unbound source bytes, or an unrecorded process/input condition. Formula mismatch and serialization truncation are disfavored for the current preserved bytes; no cause is proven.

## Quarantine and preservation

The original Phase29 stopped-gate outputs and derivatives remain unchanged, individually hash-indexed in `phase29_quarantine_index.json`, and blocked downstream. Their status-only CSV/JSON records and text-card PNGs are not empirical results. The independent Phase29 review remains `FAIL`; this audit does not retroactively repair that audit trail.

No PostgreSQL/provider query, model fit/tune, forecast, bootstrap, target rebuild, Phase21/24 SQLite open, or ledger write occurred. Phase21 file hash matches its saved anchor `657f679a5f9380b6643669a954674d9cc6937deb0a1e22585953b124cd509d72`; it was hashed without opening SQLite. Phase24 ledger remains absent. All Phase28.2 manifest bytes remain unchanged. The pre-existing dirty worktree was preserved.

## Tests and next action

Eleven synthetic unit tests passed. `compileall` and `git diff --check` passed. Tests exercise formula variants, floor/zero handling, invalid targets/forecasts, float32 drift, decimal round-trip, target mutation, shuffle and key-set failures, duplicate/missing rows, horizon/fold/date/unit/model identity, corrupt/truncated hashes, and crash-safe staged bundle publication.

The smallest next step is to retrieve a contemporaneous Phase29 stdout/traceback/runtime capture if it exists. If it does not, resolving the historical discrepancy requires a **separately authorized reviewer-led keyed replay** with fail-closed structured error logging; this Phase29.1 audit has exhausted its two-pass limit.

## Evidence paths

Run bundle: `reports/figures/2026-11-09_12-42-54_phase29_1_qlike_provenance_audit/`.

Primary artifacts: `evidence_inventory.json`, `formula_provenance.json`, `alignment_audit.json`, `row_reconciliation_summary.json`, `mismatch_examples.csv`, `code_environment_provenance.json`, `phase29_quarantine_index.json`, `root_cause_hypotheses.json`, `independent_review.json`, `audit_commands.md`, and `run_manifest.json`.
