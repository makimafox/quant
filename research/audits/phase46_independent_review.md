# Phase 46 Independent Research Review

**Final verdict:** `PASS_WITH_LIMITATIONS` for the no-model screening decision.  
**Reviewer scope:** documentary review of Phase46 protocol, opportunity matrix, hypothesis/feature registries, and prior evidence. No database query, external source, synthetic data, protected ledger, target construction, or model scoring was used by the reviewer.

## Candidate verdicts

- **H46-1 reported-volume surprise → XAU variance:** `REVISE / NOT ELIGIBLE`. The proposed volume-shock mechanism is distinct from the reviewed prior feature catalog, but volume semantics and prediction-time availability are unverified, and there is no sealed evaluation interval. The lookback is exactly `{t-j : j=1,...,20}`. Improvement criterion is fixed before any targets: candidate-minus-EWMA QLIKE must have a two-sided 95% circular moving-block bootstrap upper endpoint below zero (10,000 replicates, 20-row block). No fit is authorized.
- **H46-2 XAG-to-XAU spillover:** `REJECT_OR_UNVERIFIED_NOVELTY`. Prior cross-asset relationship work, unverified availability timing, and the unresolved XAG extreme prevent advancement. The XAG event remains `UNVERIFIED`, not asserted to be bad data.
- **H46-3 COT positioning crowding:** `REJECT_OR_UNVERIFIED_NOVELTY`. Positioning features were previously screened, report date is not first availability, release/vintage history is absent, and the candidate ratio is only defined when open interest is positive.

## Decision audit

The frozen gates require internal data, material distinctness, adequate integrity, verified prediction-time availability, falsifiability, and an unexposed/sealed evaluation interval for any out-of-sample claim. No candidate passes all gates. `BLOCKED_TEMPORAL_VALIDITY` is supported; no Phase46 target, feature vector, model fit, or score should be produced.

**Limitations:** this review does not authenticate source rights, historical feed identity, volume meaning, provider clocks, or future data custody. It supports only the screening decision, not feature validity or performance.
