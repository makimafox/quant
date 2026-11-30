# Proposed online-residual ablation protocol

**Status: NOT EXECUTED.** This is a design for the requested follow-up; it does not supply results, establish data eligibility, or authorize treating the previously inspected evaluation block as untouched. Execution requires the correctness gates to pass and a separate genuinely unexposed chronological test period. The current HMM convergence check and point-in-time/source-availability evidence remain unresolved. See `validation_gates.json` and `research/eligibility/phase73/evaluation_integrity.json`.

## Data and selection

Use actual Gold observations and the verified feature and target contracts. Before scoring any new test outcome, freeze the model list, source snapshot hashes, feature registry/order, horizon-specific selected panel, dates, horizons, candidate grid, evaluation protocol, source availability evidence and code/runtime fingerprints in a new immutable run manifest. Record any pre-test exposure and rights constraints. If no period can be verified unexposed, leave final testing BLOCKED. No synthetic data or relabeling of the exposed evaluation block is permitted.

Use chronological training and validation data only to select settings; every fitted preprocessing transform, feature selection and model selection step must use information available before its corresponding assessment period. In particular, fit the selector's preprocessing on its fit portion, rather than allowing the selector ranking block into that preprocessing fit. Use purged target boundaries on the original Gold timeline. Produce chronological validation base forecasts with fixed provenance before residual learner selection; for online base models retain the prediction actually made at each origin and its own update-state history. Generate test forecasts only after the validation choice and test protocol have been frozen. Use the same ordered origins and targets for all paired candidates within a horizon. Explicitly label any model or period that cannot meet this contract INCOMPARABLE.

## Event model

For each model and horizon, isolate base-model state, residual parameters and pending events. Each forecast record contains original timeline index, horizon, target index, features available at origin, base forecast, correction, final forecast and source/version fingerprints. At each canonical observation event, consume eligible queued labels in origin order at most once when `origin+h <= current`; only then predict, storing the immutable base forecast used for its eventual residual. Record every queue operation, update time, label time, parameter and update norm and any nonfinite value. No future targets may enter prediction or state updates.

Choose the policy for validation-to-test handoff before running: persist and audit the validation forecast/update queue and residual state across the boundary, or explicitly reset and label the result as a cold-start evaluation. The existing run chose an evaluation-only cold start and did not carry validation updates; it also did not flush the final matured queue after its last forecast. For a persistent implementation, process the remaining queue as labels mature, write a final checkpoint and verify resume matches uninterrupted execution. The choice must be identical across paired alpha candidates.

## Candidate factors

Evaluate on validation, without using the previously inspected holdout to choose:

- Learning rates: 0.1, 0.01, 0.001 and 0.0001.
- Output shrinkage: alpha 0, 0.1, 0.25, 0.5 and 1.0, applying `base + alpha*correction`. Keep the underlying base trajectory and residual-update trajectory identical when isolating alpha; alpha 0 must reproduce base predictions bit-for-bit.
- Update schedule: every matured label, or at every fifth or twentieth **canonical observation event**. For periodic schedules, queue matured labels and process them once in origin order at the next scheduled event; never consume an immature label. Document a fixed schedule origin and what happens at missing-feature observation events.
- Stability: record per-update gradient and parameter-update norms, state norm, correction magnitude and nonfinite values. Compare a predeclared clipping rule with unclipped normalized LMS; clipping bounds must be chosen using development data only. Do not report a nonexistent clipping threshold as a result.
- Horizon isolation: verify independent h=1, h=5 and h=20 state, targets and queues; perturbing a different horizon's labels must not alter a forecast.

Treat factors as separately specified comparisons or a predeclared factorial grid; state the exact selection rule and compute budget in the experiment manifest before running. Record all attempted combinations and failures. For every candidate, report RMSE and the squared-error decomposition and validate alpha-zero parity, identical IDs and mature-label causality. Monitor queue counts and ensure that no eligible event is dropped or duplicated.

## Statistical analysis and final test

On each horizon, compare paired squared errors on the same origins using a predeclared time-block bootstrap whose block length is at least the horizon, with a stated sensitivity analysis for longer dependence. Report confidence intervals, improvement/degradation shares and rolling loss differences. Correct across the planned model/horizon family or clearly label unadjusted results exploratory; do not treat 120 model/horizon pairs as independent. Predeclare seed, replicate count, confidence level and multiple-comparison method before opening the new test. A selected validation candidate is assessed once on the sealed test; conclusions remain conditional on data availability and source-rights evidence.
