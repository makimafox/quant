# Phase 37 — Data and Holdout Readiness Plan

**Purpose:** determine whether a genuinely new, untouched evaluation sample can support a future confirmatory study. This is a readiness and provenance phase, not a modeling phase.

**Starting decisions:** Phase 34 `NO_DISTINCT_MODEL_HYPOTHESIS_SUPPORTED`; Phase 36.1 `ML_RESEARCH_INTEGRATION_ACCEPTED_SYNTHETIC_ONLY` (`PASS_WITH_LIMITATIONS`). Phase 36.1 established a synthetic software workflow only.

**Initial flags:** `EMPIRICAL_EXECUTION_AUTHORIZED=false`; `PROSPECTIVE_READY=false`; `MODEL_SUPERIORITY_ESTABLISHED=false`.

## Objective

Produce an auditable decision on whether a new evaluation sample is available with sufficient source identity, point-in-time availability evidence, revision history, and holdout controls to justify writing a separate research protocol.

The phase succeeds if it either:

1. establishes a specific candidate source and untouched holdout as **ready for protocol design**, without accessing market observations or fitting models; or
2. records exact evidence gaps and concludes **not ready**, with a practical reopening condition.

Neither outcome authorizes empirical execution or changes Phase 34's model decision.

## Scope and constraints

- Begin with documentation, contracts, source metadata, access terms, and custody records. Do not inspect outcome values, labels, summary statistics, or model results when assessing holdout novelty.
- Do not connect to PostgreSQL, read market/macro/COT rows, retrieve provider data, access protected labels, or open/write Phase 21 or Phase 24 ledgers in this phase.
- Do not train, tune, score, construct targets, compare models, select features, or make predictive claims.
- Do not use existing Phases 9–35 evaluation data as a new holdout. Preserve all historical reports, protocols, manifests, ledgers, and quarantine decisions.
- Do not start prospective collection or commit forecasts. Any such work requires a separately scoped and authorized phase.
- Preserve the pre-existing dirty worktree. Do not reset, clean, commit, or rewrite unrelated files.
- Keep all three initial flags false. A `READY_FOR_PROTOCOL_DESIGN` finding means only that a future protocol can be drafted and reviewed.

## Readiness gates

### Gate A — Candidate source and rights

For each proposed source, document:

- provider/legal entity, product, instrument, symbol, venue, feed type, and licensing/source-use terms;
- acquisition method, responsible owner, credentials/custody boundary, and permitted retention;
- stable source identifiers and whether records can be independently retrieved or audited;
- known outages, corrections, backfills, and source/version changes.

**Pass condition:** source identity and permitted research use are evidenced by durable documentation. A configured symbol or a provider label alone is insufficient.

### Gate B — Event-time and point-in-time availability

Specify the meaning, timezone, precision, and provenance of:

- event/observation time;
- interval start/end and bar completion time, where applicable;
- first time the value was available to the intended user;
- ingestion/receipt time and any processing delay;
- publication/release time for macroeconomic or positioning data;
- revision/vintage time and the history of superseded values.

Describe how clock skew, late arrival, daylight-saving changes, session boundaries, and missing timestamps are handled. Distinguish source-authenticated clocks from application-generated timestamps.

**Pass condition:** the intended information cutoff can be reconstructed from source evidence, including late and revised records. Observation dates or local ingestion timestamps alone do not pass.

### Gate C — Untouched evaluation sample

Without inspecting values or outcomes, establish:

- exact sample boundaries and the rule that defines the holdout;
- custody and access history showing who could inspect it and when;
- whether any dates, labels, summaries, plots, or model results from it were previously exposed;
- a mechanism to keep it sealed until a protocol, code digest, metrics, and decision rules are frozen;
- an audit trail for authorized opening and a plan for preserving the original sample fingerprint.

**Pass condition:** independent review finds credible evidence the sample is genuinely new and sealed. If prior exposure cannot be ruled out, classify it as development data.

### Gate D — Evaluation contract feasibility

At a metadata/design level, propose a target definition, forecast origin, horizon, maturity rule, key schema, chronological split/purge rule, and fixed comparator. Check that each is compatible with the source clocks and sample length without calculating outcomes or power from holdout values. Identify a separate training/calibration region if required.

Document unresolved design choices and prevent them from being selected after outcome access. Do not advance a model family or tune a candidate in this phase.

**Pass condition:** a future protocol can specify an unambiguous information set and evaluation procedure before opening the holdout.

### Gate E — Independent review and decision

A reviewer who did not assemble the source/holdout evidence checks the artifacts and assigns a verdict per gate: `PASS`, `FAIL`, or `UNVERIFIED`. Local identity labels are attribution, not authenticated signatures.

The final phase decision must be one of:

- `DATA_HOLDOUT_READY_FOR_PROTOCOL_DESIGN` — all mandatory gates pass; this does not authorize data access or empirical execution.
- `DATA_HOLDOUT_NOT_READY` — a mandatory gate fails or remains unverified; state the exact blocker and reopening evidence.

No overall PASS is allowed if any mandatory gate is `FAIL` or `UNVERIFIED`.

## Work sequence

1. Record HEAD, `git status --short`, relevant source-document hashes, and the exact evidence inventory. Do not clean the worktree.
2. Identify candidate data sources using existing documentation, contracts, and rights/metadata records only. Do not retrieve observations.
3. Complete a source card for each candidate and a holdout exposure/custody ledger.
4. Map event, completion, availability, ingestion, publication, and revision clocks; label each field as source-authenticated, independently corroborated, application-generated, or unknown.
5. Reconcile proposed target/origin/horizon/split requirements against those clocks at the contract level only.
6. Freeze the gate matrix and evidence paths before independent review.
7. Have the independent reviewer challenge provenance, novelty, access history, and whether any outcome information was exposed.
8. Produce the final decision, unresolved blockers, preservation checks, and a bounded next-step recommendation.

If no candidate has adequate documentation, stop source assessment and issue `DATA_HOLDOUT_NOT_READY`. Do not compensate by querying the warehouse or downloading data.

## Required artifacts

Create a new timestamped folder under `reports/figures/YYYY-MM-DD_HH-mm-ss_phase37_data_holdout_readiness/` containing:

- `source_inventory.json` — documentation and metadata sources only;
- `source_cards/` — one card per candidate, including rights, identifiers, clocks, revisions, and evidence links;
- `holdout_custody.json` — boundary, access history, exposure review, sealing mechanism;
- `clock_contract.json` — event/availability/revision semantics and authentication class;
- `evaluation_contract_feasibility.json` — target/origin/horizon/split feasibility without outcome calculations;
- `acceptance_matrix.json` — gates, criteria frozen before review, evidence, verdicts;
- `independent_review.md` — reviewer findings and limitations;
- `source_and_scope.json` — HEAD, initial/final status snapshots, file hashes, tools/access performed, and explicit no-data-access attestations;
- `run_manifest.json` — SHA-256 and size for each deliverable, with manifest coverage rules documented.

Write the summary to `EDA/Final_Report/Phase37_Data_and_Holdout_Readiness.md`. Update `EDA_MISSION.md` only after the phase decision, keeping it as the shared checkpoint. Do not modify historical phase reports or evidence bundles.

## Acceptance checklist

- [ ] Source identity and research rights have durable evidence.
- [ ] Availability and revision clocks are sufficiently specified for the proposed information cutoff.
- [ ] Holdout boundaries and access history support a genuinely untouched classification.
- [ ] Sealing and audit controls are feasible before outcome access.
- [ ] Target, horizon, maturity, key, and split contracts are definable without looking at outcomes.
- [ ] Independent reviewer verifies each mandatory gate and the no-outcome-inspection boundary.
- [ ] Final decision is explicit; blockers and reopening conditions are concrete.
- [ ] No database rows, provider observations, protected labels, or forecast ledgers were accessed.
- [ ] No fit, target construction, scoring, forecast commitment, or model comparison occurred.
- [ ] Historical decisions and all three no-authorization flags remain unchanged.

## After Phase 37

If `DATA_HOLDOUT_READY_FOR_PROTOCOL_DESIGN`, the next step is a separate preregistration and protocol-review phase. Freeze the hypothesis, information set, data fingerprint procedure, folds, baselines, metrics, failure rules, and holdout-opening procedure before any holdout access. Obtain the required explicit authorization before empirical execution.

If `DATA_HOLDOUT_NOT_READY`, do not proceed to model research. Resolve only the named source, clock, rights, or custody gaps, then repeat the readiness review against new evidence. Keep empirical execution unauthorized until a later approved phase explicitly changes that status.
