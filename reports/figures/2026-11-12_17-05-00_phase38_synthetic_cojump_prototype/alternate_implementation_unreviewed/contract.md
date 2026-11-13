# Phase 38 — Synthetic Co-Jump Prototype Contract (revision 2)

**Frozen before execution.** This is a deterministic software/pipeline demonstration using generated values only. It is not empirical validation, a novel market feature claim, or a market holdout.

## Question

Can a one-feature Ridge workflow consume a causally available daily co-jump intensity calculated from synchronized synthetic intraday returns and predict a deliberately planted next-day realized-variance relationship, with keyed comparison against fixed EWMA(0.94)?

## Synthetic fixture

- Seed: `38001`; Python standard-library `random.Random`; float64 Python `float` arithmetic.
- 800 sequential synthetic days, 96 bars/day, two synchronized streams named `synthetic_xau` and `synthetic_vol`.
- Each day's latent co-jump count is sampled from `{0,1,2}` with probabilities `{0.72,0.23,0.05}`.
- Synchronous jump bars are chosen uniformly without replacement. Each stream receives a same-bar signed jump with magnitude `8 × current-day intraday scale`; XAU's jump sign is random and volatility-stream sign is aligned with probability 0.75.
- The next day's XAU background intraday scale is planted as `base_scale × (1 + 2 × current_day_latent_cojump_count)`. This construction intentionally makes current-day co-jump activity predictive of next-day realized variance. Non-jump intraday innovations are independent Gaussian draws at the resulting day scale.
- Synthetic values have no mapping to any actual market instrument, provider, date, or market distribution.

## Feature definition

For each day and stream independently, compute the within-day robust scale as `1.4826 × median(|r_i − median(r)|)`. A bar is a co-jump when both synchronized absolute returns are strictly greater than four times their respective within-day robust scales. Daily feature `cojump_intensity_t` is the count of those bars. The feature uses only bars from day `t`; it is joined to the realized-variance target of day `t+1` by an explicit consecutive synthetic-day key.

Fail closed if any stream or scale is nonfinite, a scale is nonpositive, the feature is nonfinite, or the resulting feature has zero variance.

## Target and forecast origin

`RV_(t+1) = Σ_(j=1..96) r_XAU,(t+1,j)^2`. Origin is the end of synthetic day `t`; every feature input is generated no later than that origin. The first target day is day 1 and last origin is day 798, yielding 799 keyed origin/target pairs before the split.

## Frozen model and baseline

- Train origins: first 560 eligible pairs, in chronological order.
- Test origins: all remaining 239 eligible pairs, in chronological order; no shuffling or refitting.
- Model: one-feature ordinary Ridge with intercept, training-only standardization of the feature, fixed `alpha=1.0`; closed-form scalar solution. No hyperparameter search.
- Fail closed if test predictions are nonfinite or nonpositive; no post-hoc clipping.
- Baseline: EWMA(0.94) of daily synthetic XAU realized variance. At each origin, update through that origin's observed day RV, then forecast the next day's RV as the updated EWMA state. Initialize with day 0 realized variance. This baseline is fixed, with no tuning.

## Metric and reporting

Per-row QLIKE is `log(f) + y/f` for positive finite forecast `f` and finite nonnegative target `y`; lower is better. Report keyed row scores and mean test QLIKE for Ridge and EWMA, plus paired mean `Ridge − EWMA`. This planted synthetic mechanism is expected to make the feature model's paired mean favorable, but the sign is not an acceptance criterion and no model-selection claim is made. No uncertainty intervals, significance tests, trading strategy, or empirical inference are in scope.

## Reproducibility and failure policy

The initial implementation attempt is preserved under `attempt_1_invalid/` and is invalid because its EWMA baseline skipped the training-period observations before the test segment. Its metrics must not be used. Revision 2 corrects only that state-recursion defect: EWMA processes every observed day sequentially, with the same fixed lambda, then emits forecasts for the declared test origins. The feature formula, generator, split, candidate model and evaluation metric remain frozen. One corrected run is executed under this revision. Preserve exact command, exit status, source SHA-256, Python/runtime version, deterministic seed, and output hashes. If the corrected implementation produces invalid/degenerate values, emit diagnostics and a failed run status without fallback, replacement fixture, parameter tuning, or fabricated score files.
