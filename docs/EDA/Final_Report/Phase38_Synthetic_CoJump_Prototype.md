# Phase 38 — Synthetic Co-Jump Feature and Model Prototype

**Decision: `SYNTHETIC_COPJUMP_PIPELINE_DEMONSTRATION_COMPLETE; QUANT_FEATURE_NOT_EMPIRICALLY_VALIDATED`.** A worker implemented a single co-jump intensity feature and one-feature Ridge prototype on generated synchronized intraday returns. The simulation deliberately plants a link from current-day co-jump intensity to next-day realized variance. The result demonstrates code-path behavior only. It does not establish market predictiveness, feature novelty, point-in-time validity, trading value, or model superiority.

## Feature and model

For each synthetic day and each of two synthetic streams, compute robust scale as `1.4826 × median(|r_i − median(r)|)`. The feature is the count of synchronized bars where both absolute returns exceed four times their own stream's daily robust scale. It uses day `t` only and is paired to the following synthetic day's XAU-like realized variance, `sum(r²)`.

The fixed simulation contains 800 days × 96 bars, with seed `38001`. The generator deliberately makes day `t` co-jump intensity affect day `t+1` background scale. A one-feature Ridge model (`alpha=1.0`, training-only standardization, intercept) trains on the first 560 origins and evaluates on the next 239. The fixed comparator is sequential EWMA(`0.94`) updated through each origin. The metric is QLIKE `log(f) + y/f`. Contract and implementation are in the [run bundle](../../reports/figures/2026-11-12_17-05-00_phase38_synthetic_cojump_prototype/).

## Result and review

On the synthetic evaluation segment, mean QLIKE was Ridge `−10.494223966212198` and EWMA `−9.854181209336994`; paired mean Ridge−EWMA was `−0.6400427568752023`. Since the generator planted the feature-target relationship, this favorable result is expected by construction and cannot support any claim about actual markets.

The independent worker review returned `PASS_WITH_LIMITATIONS` for the prototype plumbing. It checked all 239 keyed outputs, feature/target alignment, training-only fit inputs, sequential EWMA state, score arithmetic, and hashes. Limitations include no preserved raw synthetic intraday bars for reconstructing the feature, underspecified `ddof` and Ridge penalty normalization in the contract, and local unauthenticated reviewer identity. See [reviewer verdict](../../reports/figures/2026-11-12_17-05-00_phase38_synthetic_cojump_prototype/reviewer_verdict.md).

The folder also contains `alternate_implementation_unreviewed/`, a separate assistant-authored variant and an invalid initial attempt. Those files are explicitly excluded from the primary run and result; do not combine their metrics with the worker's experiment.

## Research implication

Phase 18 identified intraday co-jump activity as a distinct mechanism but found no eligible synchronized warehouse feed. Phase 37 found no candidate source with evidenced rights, authenticated availability/revision clocks, and untouched sample custody. Phase 38 resolves none of those gates. The next step toward a real Quant feature/model is to obtain a licensed, versioned synchronized intraday source and auditable exposure/holdout records, then preregister an empirical protocol before looking at the new outcomes. Until those conditions and separate execution authorization are met, empirical execution, prospective readiness, and model superiority remain false.

No database, provider, market observations, protected labels, or Phase 21/24 forecast ledgers were accessed. No empirical model was fitted.
