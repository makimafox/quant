# Research workspace

Use this file to navigate `research/` and preserve the context behind its evidence. Keep research records in their current domains and phase folders; update this index when adding or renaming a top-level area.

## Index

### Shared registries and research state

- [`data/`](data/) — dataset inventory, snapshots, source queries, and data opportunities.
- [`features/`](features/) — feature registry, definitions, implementations, ledgers, quality checks, and data-use authorization.
- [`hypotheses/`](hypotheses/) — cross-phase hypothesis registry.
- [`experiments/`](experiments/) — experiment registry and identity records.
- [`memory/`](memory/) — current research state, blockers, dependencies, and working hypotheses.
- [`prospective/`](prospective/) — versioned prospective protocols.

### Governance and evaluation

- [`governance/`](governance/) — source rights and provenance evidence, including Phase 74.
- [`methodology/`](methodology/) — research modes, limitations, and operating eligibility.
- [`eligibility/`](eligibility/) — dataset and evaluation eligibility decisions, including Phase 73.
- [`evaluations/`](evaluations/) — cross-phase model results and evaluation summaries.
- [`audits/`](audits/) — independent reviews and gate assessments.

### Phase work and reporting

- [`quant/`](quant/) — detailed quant research bundles, currently Phase 75 onward, plus the frozen [`benchmarks/`](quant/benchmarks/) contracts and input audit. Each `phaseNN/` directory holds that phase’s protocols, analysis, results, audits, and reproducibility records.
- [`benchmarks/`](benchmarks/) — benchmark definitions and execution evidence, including Phases 71, 72, and 74.
- [`reports/`](reports/) — final research summaries and cross-phase reproducibility manifests.

## Working with research records

- Start with the relevant registry or protocol, then inspect only the phase evidence needed for the task. Treat shared registries as the canonical cross-phase record; link to phase evidence instead of copying it.
- Keep proposals, executed results, and independent audits distinct. Label conclusions with their actual evidence state, including provenance, rights, point-in-time availability, and evaluation eligibility where relevant.
- Preserve reproducibility context with results: input snapshots or hashes, protocol and code versions, execution details, outputs, and audit findings. Update manifests when their covered files change.
- Treat completed phase bundles as historical evidence. Add a new revision or phase record when conclusions or inputs change so earlier decisions remain traceable.
- Keep source data and generated run artifacts in their established locations. Keep interpreter caches such as `__pycache__/` out of research deliverables.
- When adding or renaming a top-level research area, update the matching index entry above and any affected links. Preserve stable file paths where possible because phase notes may refer to them.
