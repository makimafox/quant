# Phase 16 Goal — Research Synthesis & Explainable Quant Analysis

**Status:** Approved for execution 2026-11-07  
**Purpose:** Synthesize saved EDA and model-evaluation evidence into accurate classroom materials.  
**Classification:** `UNVERIFIED_EXPLORATORY_REAL`  
**Shared coordination memory:** `EDA_MISSION.md` only; this goal and the report are deliverables, not agent message buses.

## 1. Objective and boundaries

Prepare a classroom synthesis of the project's Phases 9–15.3 using existing repository artifacts and local reference documents. Explain how the research evolved, what evidence supports, and where comparisons or interpretations stop. Preserve every negative result.

This is a synthesis-only phase. Do not query the warehouse, fetch data, access or unseal a holdout, construct new features, score candidates, refit models, or calculate new empirical metrics. Reading existing saved metrics, manifests, reports, figures and protocols is in scope. Do not present the user's academic-use position as independently established source authorization.

Retain these labels throughout: `UNVERIFIED_EXPLORATORY_REAL`, `NOT INDEPENDENTLY VALIDATED`, and `NOT FOR TRADING`. Do not claim Verified PIT, model confirmation, profitability, or production readiness.

## 2. Source inventory

Before drafting, read the current `EDA_MISSION.md`, this goal, and `EDA/Final_Report/Forecasting_Handover.md`. Inspect repository-level instructions and the supported presentation runtime. Then inventory the saved Phase 9–15.3 outputs and local references, including where available:

- `output/pdf/Complete_EDA_Compendium.pdf` and `docs/01_EDA_AND_STATISTICS.md`, `docs/02_MODELS_AND_TRADING.md`;
- phase-specific goals, handover/report documents, feature catalogs, frozen protocols, metrics, audit summaries, figures and manifests;
- canonical Phase 15.3 run `reports/figures/2026-11-07_10-26-13_xauusd_phase15_3_fair_cutoff/` and its `_repro/` counterpart;
- current `output/pdf/XAUUSD_Volatility_Baselines_Classroom_Handout.pdf`.

Verify source artifact manifests before relying on their outputs. Record exact relative paths, sizes and SHA-256 hashes in a new timestamped inventory directory. Keep source market rows and credentials out of the presentation and inventory.

When an artifact is missing, corrupted, or conflicts with `EDA_MISSION.md`, preserve the evidence, document the discrepancy, and qualify or omit the claim. Never fill gaps from memory.

## 3. Synthesis content

Build a phase map covering the research from Phases 9–15.3. For each phase, record its question, data/sample, features or model family, target, metric, validation approach, finding, and limitation only where saved artifacts support those fields.

Explain explicitly:

- why returns, forward realized volatility (square root of cumulative squared log returns), cumulative realized variance, and other phase-specific targets represent different outcomes;
- why RMSE, QLIKE and other scores cannot be compared across different target definitions, scales, horizons, or evaluation rows;
- volatility clustering and heavy tails using local reference material and saved descriptive evidence, separating conceptual explanation from empirical forecast evidence;
- what persistence, rolling variance, EWMA, GARCH, fixed-panel Ridge and daily HAR-style Ridge encode;
- the Phase 15.2 Ridge/EWMA information-cutoff mismatch and why Phase 15.3 is the fair-cutoff comparison for the tested configurations;
- QLIKE direction and normalization, paired candidate-minus-EWMA deltas (positive favors EWMA), dependence-aware familywise intervals, crossed-zero cases, and shock sensitivity;
- limits from adaptive development history, unauthenticated source/feed and historical bar clock, overlapping targets, lack of independent validation, and absence of trading-cost or live evidence.

Phase 15.3 facts to verify against canonical saved outputs before use: 2,076 warehouse observations from 2016-11-06 through 2024-11-19, exclusive cutoff 2024-11-20; 5,322 common forecast rows across h=1/5/20; seven models; EWMA(0.94) lowest pooled QLIKE at each horizon. The daily HAR-style model uses daily proxies and is not intraday HAR-RV. Cite horizon, period, model and metric wherever a number appears. Do not rank unlike phases in a single league table.

## 4. Deliverables

1. `EDA/Final_Report/Phase16_Research_Synthesis.md` — readable narrative with a phase evidence matrix, target/metric comparison table, findings, limits, local citations and discussion questions.
2. `output/presentations/Phase16_Quant_Research_Synthesis.pptx` — editable classroom deck, approximately 12–15 slides, with source notes for claims and supporting details.
3. `output/pdf/Phase16_Quant_Research_Synthesis.pdf` — rendered presentation for review and classroom use.
4. `reports/figures/<YYYY-MM-DD_HH-mm-ss>_phase16_research_synthesis/` — source inventory, verified source hashes, manifest, output hashes, and concise build metadata. The timestamp must use the project convention or record an explicit timezone. Never overwrite a prior run.
5. Update `EDA/Final_Report/Forecasting_Handover.md` to reconcile stale Phase 15.3 next-step language while preserving it as historical context.
6. After all outputs pass verification, add one concise completion checkpoint to `EDA_MISSION.md`. Only the chief agent edits that shared memory file.

If the supported presentation runtime is unavailable, complete deliverables 1, 4, 5 and 6; record the exact runtime/tool blocker and do not substitute an unvalidated deck generator.

## 5. Execution sequence and completion criteria

### A. Inventory and evidence freeze

Read repo instructions, current checkpoint and handover. List intended inputs before drafting. Verify every cited experiment manifest and record its hash. **Complete when** all cited evidence has a verified path/hash or an explicit omission note.

### B. Synthesis outline and claim ledger

Map phase targets, metrics, samples, validation designs and findings; identify incompatible comparisons and stale statements. Link each material claim to its artifact and local page/section where practical. **Complete when** each planned report/slide claim has a citation, or is clearly labeled as an explanation/interpretation rather than a measured result.

### C. Report, slides and PDF

Write the report first, then build an editable 16:9 slide deck with readable native evidence tables/charts. Prefer existing figures when they remain legible and accurately labeled. Include citations in slide notes and visible source labels on result slides. Export the PDF from the deck. **Complete when** slide count is 12–15, all required topics appear, the deck imports, and the PDF renders.

### D. Handover reconciliation

Update stale next-step statements to point to the completed Phase 15.3 result and the Phase 16 synthesis. Mark older proposals as historical while preserving their evidence and decisions. Do not erase Phase 9–15.3 history. **Complete when** no current handover section describes Phase 15.3 as unexecuted or asks to present Phase 15.2 as the latest result.

### E. Visual, factual and reproducibility review

Render every slide and inspect each at presentation size; inspect the PDF pages. Correct clipping, overlap, unreadable charts, unsupported claims and citation gaps. Recheck all numeric values against saved artifacts; verify the timestamped inventory manifest and hashes of source and deliverable files. Run `git diff --check`. **Complete when** all slides and pages have been inspected and all manifest entries match size and SHA-256.

### F. Shared checkpoint and stop

Only after A–E pass, record status, output paths, input manifest fingerprints, visual review, commands and limitations in `EDA_MISSION.md`. Stop at presentation synthesis. A negative or inconclusive result does not trigger further feature research.

## 6. Fail-fast and stopping rules

- A failed source manifest blocks use of that artifact's factual claims until resolved from a preserved, valid copy.
- A mismatch in target, metric, unit, horizon or evaluation rows blocks direct numerical comparison; explain the distinction instead.
- Missing phase evidence remains unknown. Do not create estimates, synthetic examples presented as market evidence, or reconstructed scores.
- Any requested or accidental need for new empirical scoring, warehouse access or holdout access is outside this goal; stop that branch and retain the synthesis-only scope.
- Any slide implying validated forecasting or trading merit fails review and must be revised.
- If artifact-tool export or rendering cannot be performed, finish other deliverables and report the exact limitation.

## 7. Known handover discrepancy

The handover's opening Phase 15.3 section records the completed fair-cutoff comparison. Lower sections still contain an older “next step” to present Phase 15.2 and a historical Phase 15.3 proposal with a modeling gate. Preserve these as history, but make the current handover clear that Phase 15.3 is complete and Phase 16 is synthesis-only. The prior Phase 15.3 goal describes an eight-page handout; the current handout has nine pages. Use the current handout and canonical Phase 15.3 artifacts for current claims.
