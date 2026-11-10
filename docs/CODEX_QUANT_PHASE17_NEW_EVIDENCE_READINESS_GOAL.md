# Phase 17 Goal — New Evidence Readiness & Preregistered Study Design

**Status:** Approved for execution 2026-11-07  
**Starting point:** Phase 16 synthesis complete; Phase 15.3 decision remains `RESEARCH_NEGATIVE_RESULT`.  
**Classification:** `UNVERIFIED_EXPLORATORY_REAL` unless a source and observation clock are independently established.  
**Purpose:** Decide whether a future empirical study has a defensible, genuinely new evidence base and a specific research question before any new model or feature search begins.

## 1. Objective

Produce a decision-ready research-readiness audit and, only if justified, a preregistered protocol for one future study. The audit must determine whether any candidate data period or source is meaningfully new and untouched relative to Phases 1–16, whether its use is permitted for the proposed academic purpose, and whether it supports the proposed target and evaluation design.

This phase is **planning and evidence inventory only**. Do not run new empirical analyses, calculate features or targets, score or select features, fit models, query the PostgreSQL warehouse, fetch external data, or access any holdout. Do not treat date range alone as proof that evidence is untouched. Do not promote the status of existing results.

No feature search is authorized by this goal. A future feature/model study requires a distinct research question, a documented evidence source, a fixed protocol, and separate user authorization after this phase reports its recommendation.

## 2. Research guardrails

- Continue from Phase 16; preserve prior findings, negative results, and all existing artifacts.
- Keep the existing empirical status `UNVERIFIED_EXPLORATORY_REAL`; do not claim Verified PIT, independent validation, profitability, or trading value.
- The project's empirical X and Y must come from real observations. Features engineered from those observations are valid real-data-derived inputs. Synthetic data may be used only for software fixtures, never as empirical evidence.
- Do not block exploratory academic planning solely because historical PIT timestamps are missing. Record missing source/feed identity, bar clock, release timing, licensing, and availability metadata as explicit limitations and eligibility constraints for any stronger claim.
- Do not infer data licensing or source authorization from the academic classroom context. Identify applicable known restrictions and unresolved questions without making legal conclusions.
- Do not call a previously inspected date range “independent,” “holdout,” or “unseen” unless its access history and governance support that claim.
- If no suitable new evidence is available, recommend `NO_GO_NEW_EMPIRICAL_SEARCH` and stop. A no-go is a valid research result.

## 3. Read-only inventory scope

Inspect repository instructions, `EDA_MISSION.md`, the Phase 16 goal and outputs, `Forecasting_Handover.md`, prior phase goals, and saved manifests. Inventory local dataset and experiment metadata without loading rows for analysis. For each candidate evidence source or period, report only fields available from metadata or existing documentation:

- source label, file/table reference, hash or manifest identity, observation grain and declared date coverage;
- known access and analysis history from saved runs and the mission log;
- whether the observations or labels overlap any previously inspected sample;
- whether source/feed identity, bar completion/availability clock, revisions, and use restrictions are documented;
- whether there are enough future observations to form the proposed labels at the intended horizon, where this can be established from metadata alone;
- whether it is eligible for descriptive exploratory work, exploratory model development, or a stronger untouched evaluation claim.

Do not query databases, parse market-value rows to discover a better-performing period, or calculate new outcome statistics. If the repository lacks reliable evidence for an inventory field, mark it `UNKNOWN` rather than guessing.

## 4. Research-question selection

Assess possible directions using the existing Phase 16 synthesis and Phase 15.3 limitations. Prioritize a question that explains a documented uncertainty or limitation; do not default to “find a better feature.” Candidate directions may include whether EWMA's relative loss changes across a genuinely new period, how forecast errors behave under predeclared volatility states, or whether another real-data source adds information under a defensible common cutoff. These are candidates only; select at most one for a draft protocol.

The report must distinguish:

1. A useful classroom follow-up that remains descriptive/exploratory.
2. A new development study on data that may already have been inspected.
3. A genuinely untouched confirmatory/forward-evaluation design, if evidence governance supports it.

Do not call a study confirmatory merely because it uses a newer date range or a different model family.

## 5. Deliverables

1. `docs/CODEX_QUANT_PHASE17_NEW_EVIDENCE_READINESS_GOAL.md` — this approved execution goal.
2. `EDA/Final_Report/Phase17_New_Evidence_Readiness.md` — source inventory, overlap/access-history assessment, research-question assessment, blockers/limitations, and a clear decision: `GO_PROTOCOL_DRAFT`, `NEEDS_NEW_EVIDENCE`, or `NO_GO_NEW_EMPIRICAL_SEARCH`.
3. `reports/figures/<YYYY-MM-DD_HH-mm-ss>_phase17_evidence_readiness/` — machine-readable candidate-source inventory, references to source manifests, checksums for files actually inspected, and a run manifest. Do not copy raw market data into this directory.
4. If and only if decision is `GO_PROTOCOL_DRAFT`, add `EDA/Final_Report/Phase17_Proposed_Study_Protocol.md` with one bounded question, target and horizon, eligible information cutoff, comparison family, chronological evaluation design, purge/embargo rules, primary metric, uncertainty method, multiplicity plan, required source metadata, stopping rules, and analysis history disclosure. This is a proposal, not authorization to run it.
5. After deliverables are verified, add a concise Phase 17 decision checkpoint to `EDA_MISSION.md`. Only the chief agent edits the shared checkpoint.

## 6. Sequence and acceptance criteria

### A. Reconcile the current state

Read the Phase 16 completion entry, latest handover, repository instructions, and relevant prior evidence/goals. Confirm the completed phase and its status. **Pass:** no Phase 17 plan contradicts Phase 15.3 or Phase 16 decisions.

### B. Build the metadata-only evidence inventory

Map candidate sources and periods to existing runs and prior inspection history. Verify available manifests/checksums without loading values for analysis. **Pass:** every inventory claim has a local citation or is labeled `UNKNOWN`; overlapping or previously inspected evidence is explicitly identified.

### C. Decide whether new empirical work is justified

Assess whether a distinct research question and suitable evidence base exist. Make one explicit decision from the allowed decision set. **Pass:** rationale references saved project evidence; absence of data or governance is not papered over by new feature ideas.

### D. Draft one protocol only when warranted

If `GO_PROTOCOL_DRAFT`, specify one fixed, bounded study design and label it proposal-only. If not, omit the protocol or document why none is justified. **Pass:** the protocol does not authorize fitting, scoring, data acquisition, or feature search.

### E. Verify and stop

Check all local references, run manifest sizes/hashes, consistency with `EDA_MISSION.md`, and `git diff --check`. Do not run the repository test suite; this is a documentation and inventory task. **Pass:** inventory and deliverable manifests verify, and all empirical status labels remain unchanged.

## 7. Fail-fast and stopping rules

- Stop any branch that requires warehouse access, external data acquisition, row-level market analysis, new feature computation, model fitting, score calculation, or holdout access.
- If candidate data's previous access/analysis history cannot be established, label it `HISTORY_UNKNOWN`; do not call it untouched or independent.
- If source-use terms or key observation-clock metadata are missing, document those gaps. Do not imply that classroom use resolves them.
- If no suitable evidence/question pair remains after the inventory, decide `NO_GO_NEW_EMPIRICAL_SEARCH`; do not invent a synthetic empirical dataset or broaden the feature search.
- Stop after the readiness decision and (if warranted) the proposal-only protocol. A later empirical phase requires a separately reviewed goal and explicit user authorization.

## 8. Completion report

Report the decision, candidate evidence sources considered, why the selected study is or is not justified, artifact paths, verification performed, unresolved limitations, and the explicit next gate. State clearly that no empirical experiments were run and that this phase does not change existing validation or trading-status claims.
