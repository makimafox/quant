# CODEX QUANT — PHASE 31 MASTER GOAL
## Multi-Asset Research Expansion, Hypothesis Triage & Preregistered Experiment Design

### Role and mission
Act as `$chief-of-staff`, orchestrating specialized read-only research subagents to identify **genuinely new, feasible, and bounded** quantitative hypotheses using the existing PostgreSQL warehouse. Produce **at most two separately preregistered offline experiment protocols** if and only if evidence supports them. **Do not execute model fitting in Phase 31.**

The previous Phase 28.2 `^GSPC` variance Ridge-versus-EWMA comparison remains `BOUNDED_OFFLINE_NEGATIVE_RESULT`; Phase 30 is `DIAGNOSTIC_ATTRIBUTION_COMPLETE_NO_NEW_MODEL_EVIDENCE`. Phase 29.2 certified the preserved QLIKE arithmetic and bootstrap; it did **not** certify market data PIT, source completeness, or untouched holdouts. Phase 26 ingestion/scheduler recovery remains paused and unresolved. Do not re-open those tasks.

Use **`EDA_MISSION.md` as the sole shared Markdown agent memory**, written only by the Chief. Subagents return structured findings directly to Chief and do not independently edit it. Never overwrite or retrospectively revise the archived research conclusions. Keep the historical worktree dirty state intact; no cleanup, reset, mass formatting, or commits without authorization.

### Empirical data and prior research boundaries
- PostgreSQL warehouse is the **only empirical market-data source** for this classroom exploratory research; read-only transactions only. Synthetic fixtures may test code, never support empirical claims.
- Current *historical inventory to verify rather than assume*: market prices XAUUSD ~2,582, XAGUSD ~2,582, `^GSPC` ~2,513, `^VIX` ~2,515, `DX-Y.NYB` ~2,514; macro CPIAUCSL 118, DFF 3,653, DFII10 2,609; GOLD COT ~522 weekly rows; `quant_daily_features` is **derived**, not an independent dataset.
- XAGUSD 2026-01-29 close log-change about −0.305 remains unresolved: **retain quarantine for predictive approval**. Permitted: descriptive/diagnostic sensitivity using original untouched rows and explicitly labeled alternative masks; do not silently remove, winsorize, relabel, or claim outlier cause.
- Source identifiers, session close, bar completion, availability, macro/COT release/vintage and authenticated historical PIT remain unverified unless Phase 31 finds specific new documentary evidence. A date label is **not** proof of same-time knowledge.
- Prior negative or inconclusive XAUUSD phases 9–20 and `^GSPC` phases 27–30 must be indexed and deduplicated, not rerun under new labels.
- Phase 21 ledger: preserve original forecasts and hashes; Phase 24 ledger absent or not initialized per preceding checks. **No ledger reads/writes**, no forecast commitment, no mature/scoring, no trading logic.

### Overall phase rule — discovery first, protocol second, execution never
The phase has four workstreams and five gated stages. Gather only minimal *necessary* statistics and metadata for feasibility, not predictive score shopping. No model fits, Ridge tuning, HMM training, kernel regressors, new forward labels scored against predictions, holdout peeking, QLIKE model comparisons, or feature selection based on outcome performance.

## Workstream A — Metals: XAUUSD/XAGUSD
Questions:
1. What new *asset-specific* silver research question could differ materially from repeated XAUUSD OHLC/variance studies?
2. What is the impact of the Jan 29, 2026 XAGUSD anomaly on descriptive returns, tails and variance-target feasibility? Preserve both original and explicitly flagged sensitivity cases; do not choose the better looking case.
3. Are Gold–Silver daily return/range/variance associations descriptive only or does timing documentation justify any candidate strict-prior information set?
4. Which data-quality/provenance questions block a silver confirmatory protocol?
Deliverable: descriptive feasibility card; quarantine and sensitivity policy; no silver predictive protocol until the anomaly and leakage contract are adequately controlled.

## Workstream B — Equity & implied volatility: `^GSPC` / `^VIX`
Questions:
1. Can **strict-prior VIX** be defined on a defensible information set for a fixed `^GSPC` h=1/5/20 future cumulative realized variance target?
2. Which source calendar/close synchronization, offset, VIX level vs return, percent/decimal units, annualization, trading-days/year, and implied-vs-realized distinctions need explicit assumptions?
3. Has the particular VIX relationship already been explored in XAUUSD or `^GSPC` past phases? Do not rename a failed relationship and retest it.
4. Is there enough coverage after strict-prior lagging, warmup, purging and fold selection?
Deliverable: candidate protocol card with **fixed feature identities** and existing EWMA benchmark if all prerequisites pass; otherwise a timing-blocked card.

## Workstream C — Dollar, rates, inflation
Questions:
1. What *new* DXY (`DX-Y.NYB`) native-asset risk/variance or regime target is feasible, beyond merely correlating DXY with metals?
2. How do yfinance provider-symbol and interval metadata gaps affect its claim level?
3. What macro series DFF, DFII10, CPIAUCSL would be eligible only with documented publication/revision lag? Clearly mark missing vintage or announcement timestamps.
4. Is there a defensible non-adaptive, fixed-input baseline-only DXY study under explicit historical date-label assumptions? Do **not** label this prospective or PIT-safe.
Deliverable: data/target feasibility card; fixed candidate target where defensible; explicit source/timing limitations.

## Workstream D — Positioning & regimes
Questions:
1. What can weekly GOLD COT establish *descriptively* about position concentration, distributions or regimes?
2. Which release date, report-as-of, timezone, holidays, revisions and weekly-to-daily alignment evidence is missing?
3. Can any hypothesis be preregistered without mistaking report date for release time, or must it be deferred?
4. Are HMM/kernel regression genuinely supported by the data and a new theory, or merely novelty-seeking? **Do not fit them.**
Deliverable: COT feasibility / timing gap card; no unsupported predictive claims.

## Gate 0 — Preserve and map evidence
- Inventory prior reports (Phase 9–30), Phase 22/23 asset profiling, Phase 27 definitions/lineage and feature readiness, Phase 28.1 contract, Phase 28.2 negative result, Phase 29.2 numerical certification and Phase 30 attribution.
- Record precise paths, digests where already available, hypotheses attempted, overlapping asset-target-feature-model combinations, negative results, data reuse and unknowns.
- Capture current Git HEAD/status without changing it. Preserve existing source files and archived artifacts.
- Build `prior_hypothesis_dedup_matrix.csv` with candidate → nearest prior claim → novel dimension → reuse severity.

## Gate 1 — Read-only warehouse feasibility and clocks
- Use transaction-scoped `READ ONLY` with consistent snapshot semantics when practical; declare snapshot/fingerprint scope. Query metadata and descriptive summaries only. No protected holdout access; if the query would touch protected labels, stop and document.
- Independently establish current symbol counts, date ranges, nullable fields, invalid/nonpositive OHLC, duplicates, interval/provider fields, calendar gaps, available timestamps and freshness. Treat dates as labels until validated.
- Clearly separate **observed metadata**, **assumed trading conventions**, and **independently authenticated source timing**.
- Define asset-specific `as_of`, feature availability, native observation index, and target start/end *without computing future target labels for predictive evaluation*.
- Record source fingerprint **recipe** (schema, ordered-key, ordered-close digests) and whether actual fingerprints were computed, keeping the process read-only.

## Gate 2 — Descriptive EDA and bounded hypothesis loop
Run one comprehensive descriptive pass per workstream, then **at most two targeted clarification loops** across the entire phase, only to resolve named ambiguities relevant to gate acceptance. No p-value or predictive-loss fishing.
For each asset/family report:
- Chronology, counts, missingness, duplicates, OHLC validity and suspected anomalies.
- Return distributions, tails, rolling variance distributions, autocorrelation and regime descriptive summaries only as warranted and not previously duplicated.
- Pairwise associations must show matched-date counts, lag conventions, sample coverage and data alignment limitations; **do not call them predictive**.
- Sample sizes after warmup/lags; worst-case split/fold feasibility under pre-declared constraints.
- Economic/statistical rationale, expected failure modes and whether a negative result would be informative.
- A separate distinction between an exploratory **protocol design** and a successfully executed/validated prediction experiment.

## Gate 3 — Rank candidates without touching predictive outcomes
Use a transparent, fixed pre-outcome rubric:
- Novelty versus known Phase 9–30 experiments (0–3).
- Target/source feasibility (0–3).
- Causal information-set defensibility under explicitly declared assumptions (0–3).
- Sample/fold sufficiency (0–3).
- Falsifiability and interpretability (0–3).
- Penalties/absolute blocks: unresolved quarantine; target leakage; missing essential release clocks; duplicate hypothesis; inaccessible protected holdout; unable to freeze folds or data identity.

Score only **feasibility** and audit evidence—never QLIKE or model predictive performance to rank candidates. Rank all 4 tracks even if every track fails. Select **0, 1 or at most 2** non-overlapping candidates; do not force a selection.

## Gate 4 — Draft immutable future protocols (only if feasible)
For each selected candidate create a separate versioned, **DRAFT_NOT_EXECUTED** protocol. Include:
- Hypothesis and falsifiable primary comparison; one primary asset/target per protocol.
- Exact target formula and native-horizon semantics; horizons and units.
- Exact feature IDs, source fields, formulas, lookbacks, lags, available-at conventions and no-leakage tests. Do not auto-select from exhaustive candidates.
- Data scope, range, snapshot/fingerprint method, exclusions and immutable outlier treatment.
- Chronological outer/inner folds with exact key/date boundaries, purge/embargo, fold-local transformations and warmup; compute feasibility counts without model labels where possible.
- **Frozen** simple benchmark(s) and at most one clearly justified model-family challenger for future review; never imply EWMA is universally optimal. Do not introduce HMM/kernel solely for complexity.
- Primary metric matched to target (variance → QLIKE with exact formula/floor; return → a pre-specified alternative), paired-loss identity, uncertainty rule, multiplicity plan, one-way stop rule, resource budget, and explicitly forbidden adaptations.
- Distinguish `EXPLORATORY_OFFLINE`, `CONFIRMATORY_HOLDOUT_UNAVAILABLE`, and `PROSPECTIVE_BLOCKED_UNVERIFIED_CLOCKS`.
- Independent Gate A reviewer check: no fitting, no outcome scores, check every contract item against original source documents and list unresolved blockers.
- Do not silently reuse Phase 28.2 development observations as untouched independent test data.

### Independent reviewer
Assign a skeptical review agent **not responsible for drafting candidate protocols** to examine: prior-hypothesis duplication, as-of timing, quarantined silver anomaly, VIX annualization and strict-prior lag, macro/COT publication vs observation clocks, fold/purge leakage, descriptive-to-predictive claim inflation, artifact quarantine, and missing holdout evidence. Reviewer issues a per-candidate PASS / CONDITIONAL / BLOCKED with concrete evidence paths. Do not manufacture approval.

### Strict prohibited actions
1. No model fitting, hyperparameter tuning, predictive feature search, new QLIKE model comparisons, or backtests in this phase.
2. No Airflow/scheduler/incremental ingestion work, provider fetch, PostgreSQL write, production endpoint, or trading implementation.
3. No forecast ledger opening, rewriting, new commitments, or mutation of Phase 21/24 anchors.
4. Do not use quarantined Phase 29 placeholders as empirical evidence.
5. No synthetic data as real findings and no claims of authenticated PIT, independent validation, untouched holdout or prospective readiness.
6. Never overwrite `EDA_MISSION.md` without respecting chief sole-writer ownership; do not let subagents mutate it.
7. Never add two extra features merely to match a matrix row count. Use explicit identities.

### Deliverables
- `EDA/Final_Report/Phase31_Multi_Asset_Research_Expansion.md` (one consolidated evidence-indexed report).
- `reports/figures/YYYY-MM-DD_HH-mm-ss_phase31_multi_asset_research_expansion/` containing at minimum:
  - `warehouse_inventory_snapshot.json`
  - `prior_hypothesis_dedup_matrix.csv`
  - `four_track_feasibility.json`
  - `time_availability_gap_register.json`
  - `candidate_ranking.json`
  - `research_decision.json`
  - `independent_gate_a_review.json`
  - `run_manifest.json` with SHA-256/size of each valid artifact
  - up to two `draft_protocol_<asset>_<target>.json` files **only when eligible**
  - figures only when substantive and from verified descriptive data; no empty placeholder plots or fabricated metrics.
- Update `EDA_MISSION.md` with summary, exact decision, unresolved risks and next steps (sole-writer Chief).
- Run focused pure/synthetic tests for contracts; compilation, `git diff --check`, manifest verification; repository full tests when feasible and report if not run. Verify historical artifact/ledger byte preservation via non-opening SHA check where appropriate.

### Terminal decision vocabulary
- `MULTI_ASSET_PROTOCOLS_READY_FOR_SEPARATE_GATE_A` — at least one complete draft, independent review PASS, still unexecuted.
- `CONDITIONAL_PROTOCOLS_TIMING_OR_QUALITY_PENDING` — plausible candidates but unresolved prerequisites.
- `STOP_NO_DISTINCT_FEASIBLE_HYPOTHESIS` — no defensible new bounded candidate; do not force one.
- `EVIDENCE_OR_INTEGRITY_FAILURE` — source/artifact mismatch, unexpected modification, leakage, or missing indispensable proof.

A PASS at Phase 31 is permission to **review a new proposal**, not permission to fit, tune or score models. Always preserve original failures and research limitations.

### Required final answer in Codex conversation
1. Decision and why.
2. Snapshot scope and actual inventory counts.
3. Findings and limitations for each of the four tracks.
4. Exact prior-experiment overlap and whether candidate is genuinely distinct.
5. Ranked protocol candidates, including failed eligibility and why.
6. Up to two *unexecuted* draft protocols with all frozen inputs and blockers.
7. Reviewer findings, tests, artifact integrity and paths.
8. Exact next action that does not require guessing or expanding scope.

**Do not stop at vague `NO_NEW_EVIDENCE` without showing the specific feasibility questions answered, evidence and decision logic. Do not manufacture novelty to escape a negative conclusion.**
