# Phase 86 source-rights evidence request

**Purpose:** resolve source-specific rights for the already frozen Phase 84 XAUUSD research protocol. This package is for the data owner and, where applicable, each provider or rights holder. It is not an authorization, legal conclusion, or record of communication.

## Decision to resolve

Phase 86 reviewed the existing source labels and current official terms and set the mixed-source cohort to **RESTRICTED** for target construction, model training, model testing/evaluation, feature ablation, and model selection. No targets or empirical results were produced. The broad owner attestation in `EDA_MISSION.md` remains distinct from source/provider permission.

TradingView-labeled data is restricted under the reviewed display-only/non-processing and ML terms unless the actual governing license or separate written permission establishes otherwise. FRED-derived target/model use is restricted pending applicable series-owner or institutional permission. Yahoo Finance acquisition and predictive-use rights are unverified. CFTC terms are generally favorable for public-domain information, but row-level provenance, applicable reuse notice, and attribution are not established. Derived warehouse relations also lack verified lineage and an independent model-use grant.

## Evidence requested

For **each source actually represented** (TradingView, Yahoo Finance/upstream exchange or vendor, FRED series CPIAUCSL/DFF/DFII10 and any third-party owners, and CFTC GOLD COT):

1. Identify the provider, exchange, series/data owner, exact dataset and covered rows/date range, acquisition method/date, account or subscription class, and governing terms/license version. Map each source to the warehouse relation and observations.
2. Provide the applicable license or written permission from the rights holder that explicitly covers internal academic transformation, forward-target construction, ML training, testing/evaluation and model selection/ablation, storage/retention, and any planned outputs. For TradingView/FRED, address the restrictions described above. For Yahoo, include prior express permission for automated collection where required and the upstream data license.
3. For FRED series, provide series-level copyright/owner notes and any third-party permission required. For CFTC, provide the official retrieval record, dataset-specific reuse notice, and required acknowledgement.
4. Identify an authorized reviewer who can reconcile this evidence into `research/features/data_use_authorization.json` with evidence paths, hashes, exact source scope, operations, and any restrictions. Keep each source separately scoped; do not infer permission for one source from another.

## Frozen work awaiting clearance

The protocol is preserved in `research/quant/phase86/experiment_specification.json` and references the unchanged Phase84 specification and model configuration by SHA-256. It uses XAUUSD forward log-return horizons 1/5/20, four expanding chronological evaluation folds, horizon-aware purge/embargo, train-only preprocessing, price MAE as the primary ranking metric, and the frozen model/feature-ablation configuration. Historical evaluation intervals are exposed, so any later authorized results would be exploratory; no untouched final holdout is claimed.

Even after rights evidence is supplied, the existing G4b/G5/G7 authorization and target/model gates, source-timing requirements, and evaluation-integrity checks must pass before any source supplier or target-construction step. This request itself changes no control.

## Records

- `research/quant/phase86/authorization_resolution.json` — bounded review, sources, operation statuses, and missing evidence.
- `research/quant/phase86/cohort_readiness.json` — existing cohort artifact/hash and readiness inspection.
- `research/quant/phase86/model_execution.json` — frozen runner/configuration readiness and stop decision.
- `research/quant/phase86/independent_audit.json` — independent artifact and claim-scope audit.
