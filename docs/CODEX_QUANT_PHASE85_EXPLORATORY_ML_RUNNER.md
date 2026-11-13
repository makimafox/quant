# Phase 85 — Exploratory ML Runner and Feature–Model Execution

## Status

**Runner status:** `EXPLORATORY_RUNNER_VERIFIED`  
**Empirical status:** `EMPIRICAL_ML_BLOCKED`

The existing Phase 72 runner now distinguishes retrospective exploratory claims from strict historical PIT-valid claims. Exploratory mode can represent unknown PIT and previously exposed evaluation intervals, while preserving chronological splits, timing/overlap checks, train-only preprocessing, explicit target/model-operation authorization, and hash-bound evidence records. Strict mode retains its verified PIT and untouched evaluation interval requirements.

## Authorization decision

No warehouse target generation or model training was performed. `research/features/data_use_authorization.json` authorizes feature engineering, descriptive statistics, and reproducibility analysis. The Phase 74 operation gate leaves target construction/model training/scoring blocked or unverified, and Phase 82/83 model execution is ineligible. `EDA_MISSION.md` contains a broader owner-provided attestation, but that scope is not reconciled into the structured authorization record consumed by the runner. Phase 84 found no alternate eligible dataset. The existing decision is preserved; authorization files and warehouse records were not changed.

## Implemented path

- `RETROSPECTIVE_EXPLORATORY` separates PIT/exposure claim checks from source and operation authorization. Availability assumptions are required and remain assumptions; unknown PIT is never converted to verified timing.
- The temporal helper performs backward-only assumed-availability as-of joins, preserves unknown PIT status, and creates group-local forward log-return targets with explicit cutoff, target interval, realization, availability, and origin price fields.
- Existing model adapters and benchmark runner are reused. Price reconstruction and return diagnostics support horizons 1, 5, and 20 in the protocol.
- Feature ablation defines market, macro, COT, cross-asset, combined, full-library, and development-selected arms. Empirical arms use separate non-overwriting artifact directories. Before comparing them, the runner checks target hashes and exact prediction-origin identities. Development selection accepts empirical one-feature runner artifacts, revalidates operation/gate/protocol records and hashes, recomputes the configured metric from hashed `VALIDATION` prediction rows, and returns an explicitly labeled validation-only record with source manifest references. The planner reopens and revalidates those source artifacts before using selected features. It does not use `FINAL_TEST` metrics.
- Software verification inputs are generated deterministically inside the runner. `software_test` rejects caller-supplied feature/target callbacks and uses a reserved synthetic dataset identity, preventing mislabeled warehouse suppliers from entering the fixture path.
- Dry-run readiness checks evidence hashes, reviewer-bound records, operation grants, exposure consistency, and the frozen target protocol without invoking suppliers.

## Verification

Focused Phase 72/74, Phase 79, Phase 82/83, and Phase 85 regression tests: **107 passed**. Command and result are recorded in `research/quant/phase85/execution_results.json`. The suite exercises synthetic fixtures only and provides no market-performance evidence.

## Empirical outputs

No leaderboard scores, prediction files, empirical ablation scores, or market figures were generated. `model_leaderboard.json` records configured adapters with null scores; `feature_ablation.json` records planned arms with no empirical results; the figure manifest records no figures. The smallest enabling change is for the authorized reviewer/owner to reconcile explicit `target_generation`, `model_training`, and `model_evaluation` permission for the frozen protocol into the existing structured source-use control, then re-run the existing gates.

## Limitations

The availability lags are date-based assumptions inherited from Phase 84, not row-level publication/revision evidence. They do not establish historical PIT. No empirical nested feature-selection outputs are available because model operations remain blocked. Runner evidence records and source-use review rely on the existing authorized human review process; no cryptographic identity system was added.

Independent audit is recorded in `research/quant/phase85/independent_audit.json`; its bounded caveats are included in that artifact.
