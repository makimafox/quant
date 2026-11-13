# Phase 43 — Source-Neutral MBP-1 to Paired Minute Returns

**Status: implementation proposal with a frozen synthetic software-validation contract; no synthetic run executed and no empirical source is authorized.** This phase adds the timing adapter between canonical decoded MBP-1 rows and the Phase 40 co-jump feature. It does not parse provider files, select a source, or establish that any real clock, contract, session, or quote-age validation has passed.

## Basis and boundary semantics

Phase 39 identifies MBP-1 as a plausible event stream for reconstructing best bid/ask state and cautions that a timestamp label does not prove subscriber availability. Phase 40 requires synchronized minute-boundary midquotes, a frozen freshness rule, no forward fill beyond that rule, and no return across invalid/missing observations. This adapter therefore accepts only rows already normalized to the reviewed common receive-clock grid:

`ts_recv_ns`, `sequence`, `bid_px`, `ask_px`, `quote_state_updated`.

The explicit `quote_state_updated` field distinguishes best-quote changes from trade-only MBP-1 records. A trade-only row may carry unchanged bid/ask fields, but it does not reset quote age.

## Adapter contract

`src/quant/eda/features/mbp1_minute_returns.py` samples each supplied exact one-minute boundary `b` by consuming rows satisfying `ts_recv_ns <= b`, ordered by `(ts_recv_ns, sequence)`. No later record can contribute to that boundary state. The latest row marked `quote_state_updated=true` supplies the midpoint and quote timestamp. The sampled state is valid only when the quote is finite, positive, non-crossed, and its age `b - quote_update_ts` is within the caller-supplied positive `max_quote_age_ns`.

For each stream, a log return is computed only between two adjacent valid boundary samples. The paired interval is retained only when both the GC and VX return for that same interval are valid. Missing or stale boundaries invalidate their incident intervals; the algorithm never skips a bad boundary to join nonadjacent samples. It returns aligned GC/VX vectors, exact interval-end timestamps, an interval-validity mask and coverage diagnostics, then calls `intraday_cojump_feature` with the explicit upstream-validation results.

The caller must explicitly pass true results for common-clock alignment and the GC and VX contract/session checks. The function rejects absent/non-boolean/false validations and does not infer validation from row values. The maximum quote age and minimum coverage are explicit call arguments; there is no empirical-source default. The feature call retains Phase 40's fixed session MAD multiplier and 4x threshold, and requires the configured coverage (synthetic contract: 95%).

## Synthetic software-validation package

`reports/figures/2026-11-12_17-57-49_phase43_mbp1_minute_adapter/` contains a pre-execution contract, deterministic demo script and README. The fixture generates canonical rows, includes trade-only records that must not reset freshness, and deliberately omits the GC quote update at boundary index `25`. Immediately after generation, before adapter execution or acceptance checks, the script persists all GC/VX canonical events and minute boundaries to round-trip-safe CSV replay inputs. Frozen observable acceptance conditions are stale boundary `[25]`, invalid paired interval indices `[24, 25]`, exactly `78/80` valid paired returns, and `0.975` coverage. At boundary 24, the quote age must remain 20 seconds even though a later trade-only row is present; at boundary 25 it must be 80 seconds and stale. Every retained GC and VX return must match the generated exact-grid return for that same interval within absolute tolerance `1e-12` and relative tolerance `0`. The adapter computes the feature, then the demo checks all conditions before writing success artifacts.

The contract permits one deterministic synthetic execution only after review. The demo has not been executed. It uses no provider data, network, database, or ledger. Success writes separate synthetic result, diagnostics, runtime metadata and a manifest hashing the contract, script, adapter, feature, replay inputs, and those outputs. Exceptions write `exact_failure.json` with the exception, traceback and replay-input hashes when fixture generation completed. Any eventual output is software-plumbing evidence only, not empirical/predictive evidence. Do not tune or retry after execution; preserve the exact failure if it stops.

## Out of scope and current decision

No event-file decoder, exchange book reset/recovery logic, cross-feed clock estimator, symbol mapper, calendar, contract-roll policy, quote-age threshold recommendation, or empirical readiness gate is implemented. A future vendor-specific adapter must prove that its normalized rows preserve the semantics above and must obtain written source rights and clock evidence first. Phase 37 remains `DATA_HOLDOUT_NOT_READY`; Phase 40 remains a draft; empirical execution and prospective forecasting remain unauthorized.
