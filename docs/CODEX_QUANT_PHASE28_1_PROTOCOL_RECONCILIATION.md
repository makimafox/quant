# CODEX GOAL — Phase 28.1: ^GSPC Variance Protocol Reconciliation & Independent Gate A

## Role and execution mode

Act as `$chief-of-staff` coordinating narrowly scoped subagents for the `quant` repository. Work to a verifiable decision in this session; do not stop at a plan. Read `EDA_MISSION.md` and the actual Phase 27 and Phase 28 artifacts before acting. `EDA_MISSION.md` is the **only shared Markdown agent memory** and **only the chief-of-staff may write it**. Subagents return concise evidence and artifact paths to the chief, not edits to shared memory. Avoid unrelated worktree cleanup: the repository is broadly dirty. Never overwrite, reset, reformat, or stage pre-existing unrelated changes. No commits unless explicitly requested.

## Starting evidence — do not confuse these counts

- Phase 27 decision: `FEATURE_PROTOCOL_READY_FOR_BOUNDED_OFFLINE_STUDY`, meaning *a bounded exploratory offline protocol is feasible*, **not** predictive validation or production readiness.
- Phase 27 generated 60 feature definitions, 94 historical mappings, 106 nodes and 194 edges in lineage, and 595 readiness rows.
- Exactly **six experiment-ready matrix rows** refer to **two feature families × three horizons (1, 5, 20)**. Six rows do **not** establish six unique feature IDs.
- The Phase 27 Phase-28 draft defines **four features** (names/identities must be established by reading the draft; do not assume or invent them).
- Phase 28 ended at preregistration Gate A: `BLOCKED_PROTOCOL_INCOMPLETE`. **No Phase 28 PostgreSQL query, label construction, fitting, fold scoring, or QLIKE** occurred. The independent review confirmed the four-versus-six inconsistency, and exact fold dates/counts and source fingerprint remain unfrozen.
- Phase 21 SQLite ledger has three pending forecasts; preserve its file SHA and hash-chain anchor. Phase 24 ledger does not exist. All asset session/provider availability/bar completion clocks remain unverified; prospective logging is blocked. XAGUSD remains quarantined.
- PostgreSQL is the sole source of empirical market observations; owner authorization exists for academic exploratory use, but historical PIT and independent holdout status remain unverified.

## Mission and boundaries

**Goal:** repair/clarify the preregistered Phase 28 exploratory `^GSPC` cumulative realized variance study protocol (h=1,5,20), freeze exact feature/panel identities, frozen data-source selection and snapshot fingerprint, cutoff semantics, folds/counts and statistical test rules, and obtain a **fresh independent Gate A review**. Deliver a complete unambiguous execution contract so a subsequent explicitly authorized Phase 28 execution can be run unchanged.

**Out of scope / prohibited:**

1. NO model fitting, tuning, selection, refitting, trial scoring, QLIKE, hidden evaluation, empirical label/target construction, or peeking at forward target observations during this phase.
2. NO additional feature search, feature invention to reach a guessed count, or reopening earlier rejected XAUUSD feature families.
3. NO triggering Airflow, data ingestion, network provider fetch, PostgreSQL writes, forecast commitments, target maturity, ledger modifications, trading/backtesting strategies, or production deployment.
4. NO claiming historical PIT, completed bars, genuinely untouched holdout, source identity, or independent validation where evidence is absent.
5. Do not silently redefine the Phase 27 or failed Phase 28 historical reports; issue a **new versioned amendment** and crosswalk, retaining original materials and negative findings.

## Agent assignment — chief coordinates, independently checks conflicts

- **Protocol archaeologist:** read `EDA/Final_Report/Phase27_Feature_Readiness.md`, `EDA/Final_Report/Phase28_GSPC_Variance_Offline_Study.md`, their frozen manifests, feature registry, draft protocol, matrix, lineage, and prior related Phase 15–23 definitions. Report exact file paths, keys, hashes, feature IDs, and contradictory text with line references.
- **Feature contract auditor:** independently reconstruct the distinction among *feature definitions*, *feature families*, *readiness rows*, and *model input columns* for `^GSPC` h=1/5/20; inspect code formulas and lags without reading target values. Confirm VIX strict-prior treatment, causal availability assumptions, NaN/constant handling and preprocessing.
- **Dataset/fold contract auditor:** using only permitted source metadata, schema, dates and row-identity information (not outcome/target values), establish deterministic snapshot selection, row keys/counts, chronological fold boundaries, purge/embargo rules, horizon maturity indexing, and information-cutoff contract. Highlight anything that cannot be frozen without targets; never access protected labels.
- **Independent Gate A reviewer:** separate reviewer works from the final proposed protocol and source artifacts, not the author’s conclusions; attempts to invalidate it and returns `PASS`/`FAIL` with exact discrepancies. Reviewer must not run models or access outcomes.
- **Verifier/integrator:** tests, diffs, artifact hashes, immutable ledger read-only checks, repo worktree scope, CLI help/compile checks.

Chief should resolve conflicts with direct source inspection and keep an evidence ledger; a reviewer cannot merely rubber-stamp author output. Use up to **two targeted repair/re-review rounds**; if unresolved, stop with an honest blocker rather than diluting requirements.

## Gate A0 — Baseline and immutable-state preflight

1. Capture `git status --short`, existing modifications, baseline report/manifest hashes, and current test/environment status. Do not treat a dirty worktree as an invitation to reset it.
2. Locate and read the exact Phase 27 draft protocol and six ready matrix rows. Identify the four draft features by exact machine-readable IDs, not generic families. Record which two feature families generated the six readiness rows, with their horizons and readiness statuses.
3. Hash Phase 21 ledger **without mutating it** and compare to the saved anchor; record the chain-head anchor only if available through safe read-only verified metadata. Confirm Phase 24 ledger absence without creating it.
4. Write an `issue_register.json` with each conflict, severity, evidence pointer, owner, mitigation and resolution status.

## Gate A1 — Four-versus-six reconciliation (highest priority)

Create an explicit crosswalk table/artifact with:

- `draft_feature_id`, formula, dtype, dependent source symbols, lookback, information lag, availability status, feature family, lineage/reference, readiness row IDs at h=1/5/20 (if any), and whether it is a **model input** or non-input metadata;
- separate unique counts for `N_feature_definitions`, `N_distinct_model_input_columns`, `N_feature_families`, `N_horizon_rows`;
- explicit reconciliation of `4 draft features` versus `2 families × 3 horizons = 6 readiness rows`;
- rationale for **retain**, **exclude**, or **block** each original feature, based on the frozen protocol and implementability, **not** predictive performance.

**Default conservative resolution:** use the actual four-feature draft as the candidate panel *only if* all four are legitimate, causally implementable model-input definitions under that draft. Do not automatically assume four are eligible: if only a subset is supported, freeze that subset only where existing protocol semantics permit, otherwise block pending a clearly documented prospective amendment. A six-feature requirement is a mistaken row-count interpretation unless primary evidence specifically demonstrates six unique input IDs. Never add two features just to satisfy six. Every change from original draft must have an explicit versioned amendment and independent approval.

Fix misleading prose/validators/tests that equate `ready rows` with `unique features`; prefer clear `feature_ids` and `feature_horizon_rows` variables and assertions. Repair only closely scoped protocol/validation issues; do not expand feature engineering research.

## Gate A2 — Freeze target and causal input semantics (definition only)

- Symbol: `^GSPC`; provider identity/interval status as actually recorded, acknowledging unverified fields. Study is **offline exploratory** only.
- Targets: cumulative forward realized variance for h∈{1,5,20} using a single, explicit mathematical definition based on close-to-close log returns; do not confuse variance with its square-root volatility. Make origin and target index endpoints unambiguous, including whether h denotes next **native observations**, not calendar days.
- Freeze input information set as of each origin; define strict-prior rule for VIX and any cross-asset terms, observational date-label assumptions, non-overlap constraints, and required causal shifts. Keep a hard distinction between an *assumed* time alignment and a **verified** publish-time/market-close alignment.
- Define missingness, constant input, finite-value checks, training-only scaling/imputation and strict positive variance-forecast clipping/floor using preset numerical values justified from existing code/protocol (no look at outcomes to choose these values).
- Do not construct targets or load target values in this phase; written definition and static code inspection only.

## Gate A3 — Freeze source snapshot and exact fold contract without peeking

Determine from the existing PostgreSQL read-only snapshot and source metadata **if possible without reading protected targets**:

- table/view names, symbol/provider filters, date-boundary semantics, column schema, row identity/order, provider labels, total eligible candidate rows, maximum visible origin label, null/missing metadata, and hash strategy;
- deterministic **source fingerprint** from source contract + allowed source metadata/row identifiers, with input-column/value hashing only if those columns are demonstrably available without forward target leakage; store which data were hashed. If a value-level full-snapshot fingerprint would require reading prohibited data, record that as a gate dependency and define the execution-time verification method instead. **Never call metadata fingerprint full-content verification**;
- exact chronological fold start/end **date labels** for train/validation/test, with fold row counts, origin counts and horizon-dependent eligible rows **only if derivable without target values**. Where labels are unknown or a database query is needed, run strictly read-only metadata/date-identity queries only and log query text, execution time and output digest. No outcome columns or realized-return fields. If unable to freeze exact counts without violating target restrictions, mark gate blocked rather than fabricate;
- purge/embargo to eliminate overlapping target windows, recomputation/feature availability constraints, expanding/rolling folds, training-only transforms, and blocked contamination between h horizons;
- baseline/candidate algorithms **only those in actual draft**, fixed hyperparameters or predeclared fold-local grid and budget; baseline origin alignment; deterministic seeds; QLIKE orientation (lower better), per-horizon comparisons, paired uncertainty, multiple comparison policy, and treatment of nonfinite forecasts. No empirical measurement here.

Prepare a machine-readable `phase28_protocol_v2.json` (or existing preferred protocol format), canonical hash, and human-readable amendment; all configuration choices MUST be explainable from existing draft or documented non-outcome engineering principles. Do not invent fold sizes just to obtain a `PASS`.

## Gate A4 — Adversarial preregistration tests

Add focused unit/contract tests using **synthetic fixtures only**:

1. `N_features != N_feature_horizon_rows` test prevents six-ready-row misinterpretation.
2. Schema and hash validation, deterministic feature order and duplicate-ID rejection.
3. Strict-prior VIX and cross-market input time constraints; reject contemporaneous joins without verified availability.
4. Horizon target indexing and squared-return versus square-root distinction, tested against hand-computed synthetic examples.
5. Exact fold boundary/cutoff and purge/embargo non-overlap checks; reject overlapping target intervals, duplicate origins, and empty folds.
6. No fitting/evaluation/QLIKE in Gate A workflow; test read-only database adapter and fail-closed behavior on unverified times.
7. Protocol source-digest mismatch invalidates execution; ledger anchors unchanged.

Run focused tests, and full suite if feasible; report exact counts, failures/skips and commands. Run compile, relevant CLI help, `git diff --check`; no implicit modifications to other phases.

## Gate A5 — Fresh independent review and decision

Independent reviewer receives protocol amendment, exact panel ID list, fold/source contract, query/read log, test evidence and unresolved issue register. Require written review covering:

- Is the four-versus-six ambiguity corrected everywhere material?
- Is the **actual** fixed input panel unambiguous and auditable?
- Are source identity, snapshot and exact chronological folds frozen, or truthfully blocked?
- Are all feature/target temporal operations causal *under explicitly stated assumptions*?
- Is the training/evaluation plan bounded without post-hoc selection?
- Has any protected label or empirical target been read? Has any model fit, forecast commitment or ledger mutation occurred?

**Decision vocabulary:**

- `PHASE28_PROTOCOL_READY_FOR_BOUNDED_OFFLINE_EXECUTION` — only when panel, source fingerprint strategy/verified identity, exact folds, time assumptions, test budget and reviewer sign-off are fully frozen and independently pass. This does **not** imply empirical superiority, PIT verification, prospective readiness or permission to fit in Phase 28.1.
- `BLOCKED_PROTOCOL_INCOMPLETE` — ambiguity, missing fold dates/counts, unavailable fingerprint, unverified implementation assumption relevant to deterministic execution, or failed independent review remains.
- `PROTOCOL_INTEGRITY_FAILURE` — unintended target peek, unauthorized write, ledger mutation or protocol drift. Stop immediately, preserve evidence, do not rewrite history.

No automatic handoff to model execution in the same run. The next separately authorized step, if READY, is **Phase 28 execution unchanged under the approved frozen contract**.

## Deliverables

Place run-scoped artifacts under `reports/figures/YYYY-MM-DD_HH-mm-ss_phase28_1_protocol_reconciliation/`:

- `baseline_state.json`, `issue_register.json`, `feature_panel_crosswalk.csv` / `.json`, `feature_count_reconciliation.json`;
- `phase28_protocol_v2.json` (or fail-closed draft if blocked), `protocol_amendment.md`, `source_fingerprint_contract.json`, `fold_contract.json`, `temporal_information_set.md`;
- `independent_gate_a_review.md`, `test_results.json`, `db_query_access_audit.json`, `ledger_integrity.json`, `manifest.json` with SHA-256 and byte sizes for every deliverable;
- main report `EDA/Final_Report/Phase28_1_Protocol_Reconciliation.md` with original-to-amended diffs, counts, exact features, freeze status, reviewer disposition, and decision;
- update **only** the chief-authored shared checkpoint `EDA_MISSION.md` with evidence and next decision.

Report clear zeroes for PostgreSQL *target* reads, labels constructed, fits, QLIKE computations, and forecast commitments, if actually zero. Distinguish metadata-only queries from no database queries. Include `git status --short` and note worktree not committed.

## Final response format

Return: decision; unique input-feature IDs and count versus six horizon rows; exact target/horizon definitions; source fingerprint readiness; fold boundary/count readiness; independent reviewer verdict; tests; ledger anchors; paths to report and artifact directory; next authorized action. **Do not call this Phase 28 modeling complete.**

Proceed now. Keep scope controlled and fail closed on missing evidence.
