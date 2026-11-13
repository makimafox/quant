# Phase 42 — Synthetic Co-Jump DGP Validation

**Status:** complete for synthetic software validation only. This phase does not establish empirical feature value, forecast superiority, trading usefulness, source readiness, or authorization for market-data access.

## Objective

Validate the reusable co-jump feature and fixed variance-model path against a newly specified synthetic data-generating process with a correctly aligned temporal link: latent state `J_t` drives the co-jump feature at origin `t` and GC-only jumps contributing to next-session realized variance `RV_(t+1)`.

This was separately specified from the Phase 40 run. It is not a retry or retune of that run.

## Frozen synthetic design

- 800 generated sessions with 80 paired one-minute bins per session; seed `4012`.
- Feature: normalized synchronized co-jump fraction, with per-session `1.4826 × MAD` scales and fixed `4×` threshold.
- Model: one-feature Ridge on `log(max(RV, 1e-12))`, training-only sample SD (`ddof=1`), unpenalized intercept, fixed `alpha=1.0`, then exponentiation.
- Comparator: fixed EWMA(0.94), updated only with target history available at each origin.
- Split: 560 training origins and 239 chronological test origins, with exact origin/target keys.
- One execution; no tuning or retry. All inputs are generated; no market data or provider access.

## Results

The pre-score correlation between latent `J_t` and `RV_(t+1)` was `0.9395452254974712`; between reconstructed feature `t` and `RV_(t+1)` it was also `0.9395452254974712`. This confirms the intended synthetic timing relation before model fitting and scoring.

On the synthetic test split, mean QLIKE was `−4.555377493433388` for Ridge and `−4.490683187989762` for EWMA(0.94). The mean paired Ridge-minus-EWMA difference was `−0.06469430544362571`. Because the data generator deliberately planted the relation, these scores are a software-path demonstration only and do not support any claim about real markets.

## Verification and boundaries

- Checked 239 saved score rows; every target session equals origin session + 1.
- Recomputed saved row QLIKE values and paired differences; the mean paired difference matched the result artifact.
- Verified all nine manifest entries by SHA-256 and byte count.
- `git diff --check` passed for the phase files. No test suite was run.
- The separate Phase 40 synthetic attempt remains `FAILED_ACCEPTANCE_REVIEW` and unmodified; its origin state and next-session target state were independent.
- No market observations, provider, database, protected labels, or Phase 21/24 ledgers were accessed.

## Artifacts

- Research summary: [Phase 42 final report](../EDA/Final_Report/Phase42_Synthetic_CoJump_DGP_Validation.md)
- Evidence bundle: [`reports/figures/2026-11-12_17-45-00_phase42_cojump_synthetic_dgp_v1/`](../reports/figures/2026-11-12_17-45-00_phase42_cojump_synthetic_dgp_v1/)
- Feature: [`src/quant/eda/features/intraday_cojump.py`](../src/quant/eda/features/intraday_cojump.py)
- Model: [`src/quant/models/cojump_variance.py`](../src/quant/models/cojump_variance.py)

## Next gate

Stop synthetic score demonstrations. Establish use-specific source rights, confirm the GC/VX schema and exact contract coverage, document cross-feed timing and availability, and obtain independent custody of a genuinely untouched future evaluation interval. Then obtain independent review and separate authorization before any empirical data access or fit.

Current flags remain `EMPIRICAL_EXECUTION_AUTHORIZED=false`, `PROSPECTIVE_READY=false`, and `MODEL_SUPERIORITY_ESTABLISHED=false`. Phase 37 remains `DATA_HOLDOUT_NOT_READY`; Phase 40 remains draft-only; Phase 34 remains `NO_DISTINCT_MODEL_HYPOTHESIS_SUPPORTED`.
