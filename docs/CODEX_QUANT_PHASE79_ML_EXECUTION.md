# Phase 79: ML execution readiness

## Decision

The single Phase 74 `model_execution` eligibility check for `public.market_prices` returned `INELIGIBLE`. G3 point-in-time availability, predictive operation authorization, target-construction eligibility and model execution eligibility are unknown; G6 fails because the historical evaluation interval is exposed. The check is recorded in `research/quant/phase79/execution_results.json`. No restricted warehouse observations were used to construct targets or fit models.

Phase 79 therefore uses the synthetic software-verification path. Synthetic targets and scores are tests of implementation only. They cannot establish whether XAUUSD features predict realized volatility.

## Frozen experiment contract

`research/quant/phase79/experiment_specification.json` freezes the future empirical task: XAUUSD realized-volatility forecasting at horizons 1, 5 and 20; training mean, persistence, EWMA and Ridge; expanding rolling-origin evaluation; QLIKE primary metric with strict positive forecast handling; MAE and RMSE secondary; train-only preprocessing; deterministic features frozen from the existing feature registry; and feature-family ablations on common origins. Hyperparameters and seed are fixed, without tuning. No historical holdout is described as untouched absent independent exposure evidence.

The Phase 72 runner and Phase 74 gates remain authoritative. Future empirical execution requires all applicable existing G1-G7 gates to pass with verified evidence bound to the exact dataset, source, instrument, snapshot, target protocol and evaluation design. Do not replace the dataset ID, synthesize gate evidence, or interpret `SOFTWARE_TEST_ONLY` as empirical authorization.

## Software verification

The deterministic software run completed with all 12 independent audit checks passing. `software_verification.json` reports `ML_PIPELINE_VERIFIED`; the numerical oracle, temporal cutoffs, chronological purge/embargo, all 12 horizon/adapter combinations, QLIKE domain handling, paired feature ablations, replay hashes and empirical-gate rejection are covered. `model_comparison.json`, `feature_ablation.json`, `reproducibility_manifest.json` and `independent_audit.json` hold the detailed outputs. The figure manifest binds the 300 DPI PNG, SVG and PDF exports, all labeled `SYNTHETIC_SOFTWARE_TEST`.

## Future execution

Once eligible data and evidence exist, bind the existing runner request to a verified immutable snapshot, frozen feature IDs, the protocol hash in `research/quant/phase79/experiment_specification.json`, and explicit prediction-time clocks. Then invoke the current runner with the existing Phase 74 evidence and dataset-specific suppliers:

```python
from quant.eda.features.benchmark.runner import run_experiment

result = run_experiment(
    runner_spec,
    phase74_eligibility_evidence,
    mode="empirical",
    load_features=verified_feature_loader,
    build_targets=authorized_target_builder,
    artifact_dir=unique_output_dir,
)
```

The experiment specification records this binding and the corresponding synthetic software command. The Phase 72 runner checks eligibility before it calls either supplier. A frozen target protocol does not authorize target construction; all existing Phase 74 gates must independently pass. The synthetic fixture is never an input to empirical execution.

## Status dimensions

- Software execution: `ML_PIPELINE_VERIFIED`.
- Empirical research: `EMPIRICAL_ML_BLOCKED` by the current authorization, PIT, target and evaluation-integrity gates.
