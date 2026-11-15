# Phase 42 — Synthetic Co-Jump DGP Validation

**Decision: `SYNTHETIC_SOFTWARE_VALIDATION_PASS; EMPIRICAL_FEATURE_VALUE_UNKNOWN`.** This phase validates the co-jump feature/model software path against a separately specified synthetic data-generating process. It makes no claim about real-market predictiveness.

## Question and implementation

The candidate feature is a session co-jump fraction from paired one-minute GC/VX returns. The model is a single-feature Ridge regression on log next-session GC realized variance, with training-only feature standardization, an unpenalized intercept, and fixed `alpha=1`. The comparator is EWMA(0.94).

Phase42 uses the same generated latent state `J_t` to create paired co-jumps for feature `t` and GC-only return jumps in session `t+1` that contribute to `RV_(t+1)`. The generator checks the feature-to-next-target relationship before fitting or scoring. This is a deliberate synthetic software check and is not empirical confirmation.

## Result

- 800 generated sessions; 560 chronological training origins and 239 test origins.
- Pre-score correlation of `J_t` with `RV_(t+1)`: `0.9395452254974712`.
- Pre-score correlation of feature `t` with `RV_(t+1)`: `0.9395452254974712`.
- Test mean QLIKE: Ridge `−4.555377493433388`; EWMA(0.94) `−4.490683187989762`.
- Mean paired Ridge−EWMA QLIKE: `−0.06469430544362571`.

The planted relationship explains why the feature can appear useful in this generated sample. The score does not estimate market performance, statistical power, or expected future benefit.

## Audit and limitations

The 239 saved origin/target keys were checked for exact chronological alignment (`target = origin + 1`). Row QLIKE values and paired differences were recalculated from saved targets and forecasts; the mean paired difference matched the result file. All nine entries in the run manifest matched their recorded SHA-256 and byte counts. No test suite was run.

The earlier Phase40 synthetic run remains a separate `FAILED_ACCEPTANCE_REVIEW` artifact because its feature state and next-session target state were independent. Phase42 has its own contract and was not a retry or retune. No real market data, provider, database, protected labels, or Phase21/24 ledgers were accessed.

## Decision and next gate

The software path is ready for source-specific design review; empirical feature value remains unknown. Phase37 is still `DATA_HOLDOUT_NOT_READY`, Phase40 is still draft-only, and Phase34 remains `NO_DISTINCT_MODEL_HYPOTHESIS_SUPPORTED`. `EMPIRICAL_EXECUTION_AUTHORIZED=false`, `PROSPECTIVE_READY=false`, and `MODEL_SUPERIORITY_ESTABLISHED=false`.

Next, resolve written source/use rights, actual schema and cross-feed clock/availability evidence, GC/VX contract and session handling, and custody of a genuinely untouched future interval. Only after those gates pass should an independent reviewer assess a frozen empirical protocol and separate execution authorization.

## Artifacts

- Run contract, generator, raw synthetic returns, session DGP, keyed scores, result, and manifest: `reports/figures/2026-11-12_17-45-00_phase42_cojump_synthetic_dgp_v1/`.
- Reusable feature: `src/quant/eda/features/intraday_cojump.py`.
- Reusable model: `src/quant/models/cojump_variance.py`.
