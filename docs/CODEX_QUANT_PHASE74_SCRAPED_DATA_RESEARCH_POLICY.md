# Phase 74 — Scraped Data Research Policy

## Decision

**Engineering status:** implementation and regression verification passed (64 targeted Phase 72–74 tests); independent software and standards audits passed with limitations (hash integrity does not authenticate reviewer identity). **Empirical status:** descriptive work only. Repository evidence does not independently verify provider terms or predictive-use rights, historical source availability clocks, or an untouched historical holdout. No exploratory empirical model is eligible on the current evidence. The Phase 74 framework must preserve these distinctions and reject operations whose required evidence is absent.

## Evidence boundary

The Phase 73 eligibility records classify `public.market_prices`, `public.macro_indicators`, and `public.cot_positioning` as descriptive-only. The recorded internal authorization is owner-attested and covers feature engineering, descriptive statistics, and reproducibility analysis. It does not independently authenticate the underlying provider terms. The broader owner statement and the narrower authorization registry are not reconciled into predictive permission. Predictive target construction, training, evaluation, and publication/export therefore remain unverified.

Repository source labels identify TradingView/OANDA for XAUUSD and XAGUSD, yfinance for index series, FRED for macro series, and CFTC for COT. These are attribution observations from internal manifests and code, not independent confirmation of source terms. The raw-data profile states source usage terms are not stored. Phase 73 evidence finds observation dates and ingestion metadata, but no authenticated historical publication/first-availability and revision-vintage history. Unknown remains unknown; an observation date, bar label, or ingestion timestamp does not substitute for availability evidence.

The Phase 73 review also finds prior historical model and feature-selection exposure and no complete project-wide access log. No historical period is certified as an untouched holdout. The prospective protocol is not complete: no eligible future cohort with matured outcomes exists, and rights and captured availability evidence remain prerequisites.

## Research modes

The authoritative machine-readable contract is in `research/methodology/phase74/`.

- **DESCRIPTIVE:** permits only owner-attested descriptive operations and descriptive feature engineering on approved internal warehouse records. PIT may be unknown. Outputs cannot imply prediction-time availability or performance.
- **RETROSPECTIVE_EXPLORATORY:** supports historical exploratory questions only when the specific operation is authorized. ML is blocked unless evidence covers target construction, training, and evaluation. Results are never called unbiased historical backtests.
- **HISTORICAL_PIT_VALID:** requires verified source availability and revision history, operation-specific permissions, valid target timing, evaluation integrity, and non-exposed test intervals.
- **PROSPECTIVE_VALIDATION:** requires rights, captured availability evidence, preregistration, frozen features and protocol, a genuinely future sealed cohort, and an independent audit. Completion requires eligible future observations and matured outcomes.

The mode name does not grant permission. The requested operation and claim level are checked separately. A mathematically causal transform may still lack verified historical real-world availability.

## Scraped source evidence and classifications

See `research/governance/phase74/source_rights_matrix.json` and `provenance_evidence.json` for dataset-level evidence and source references, including the derived view. Classification is operation-specific. Internal descriptive authorization is recorded as owner-attested/partial, not as independently verified vendor rights. ML, training, evaluation, target construction, and export/publication remain unverified unless a source- and operation-scoped evidence record is supplied. Unknown source terms remain unknown.

For Phase 72 empirical model execution, each declared `AUTHORIZED` operation must bind to a JSON authorization manifest under `docs/source_use/` and a separate evidence file there. The manifest must identify the dataset, source, instrument, frozen protocol ID and SHA-256, permitted operation, authority and authority type, `status=AUTHORIZED`, `review_status=APPROVED`, evidence path/hash, `reviewed_evidence_sha256` matching the evidence hash, reviewer, and authorization owner. The runner matches the requested source and instrument to the saved dataset inventory, verifies the protocol file bytes and ID, and requires the reviewer to differ from the authorization owner. It checks the manifest and evidence bytes and matching reviewer record before suppliers run. Current repository evidence does not contain these predictive-use grants, so empirical ML remains blocked. A status supplied in a request cannot substitute for this record.

## Limits and permitted work

The current evidence supports read-only descriptive transformations of existing internal observations within the recorded owner-attested scope. It does not support claims about historical prediction-time availability. Retrospective model fitting, target construction, scoring, and empirical ML figures must remain blocked unless separately qualifying rights evidence is added and validated by the contract. No data were obtained from external sources for this phase; no warehouse records or ingestion processes were changed.

Protocol figures in `reports/figures/phase74/` explain the eligibility boundaries. They do not display model performance or claim empirical predictive validity. Their manifest records sources, hashes, configuration, interpretation, and limitations.

## Completion and audit

Software verification is recorded in `research/benchmarks/phase74/software_verification.json`; implementation provenance is in `implementation_manifest.json`. Independent audit status must distinguish software correctness from empirical authorization. A software pass cannot clear any dataset or operation for empirical ML by itself. Independent reviewers found no remaining concrete implementation blocker; their identity and source-authority attestations are integrity-checked but not cryptographically authenticated. The full prospective evidence bundle does not yet have an end-to-end positive fixture, and no eligible prospective cohort currently exists.
