# Repository guide

Use this file to orient repository work and reach the right project context. Read only the references needed for the task.

## Project index

- [`README.md`](README.md) — project setup and pipeline overview.
- [`docs/DOCUMENTATION_INDEX.md`](docs/DOCUMENTATION_INDEX.md) — code, research, reports, and phase-document map.
- [`docs/MARKDOWN_INDEX.md`](docs/MARKDOWN_INDEX.md) — complete link index for every repository Markdown file, grouped by folder.
- [`docs/README.md`](docs/README.md) — quantitative-finance learning material.
- [`docs/eda/README.md`](docs/eda/README.md) — EDA reports, audits, data-quality materials, and associated output files.
- [`src/quant/data/docs/database_schema.md`](src/quant/data/docs/database_schema.md) — live PostgreSQL warehouse columns, keys, indexes, and category samples.
- [`research/AGENTS.md`](research/AGENTS.md) — research workspace index and evidence-handling context.
- [`EDA_MISSION.md`](EDA_MISSION.md) — project mission and accumulated research decisions.

## Code and evidence locations

- `src/quant/` contains the Python package and domain code.
- `dags/` and `plugins/` contain Airflow pipeline components.
- `tests/` contains automated checks organized around the source package and pipeline.
- `research/` contains hypotheses, protocols, eligibility decisions, audits, and phase research bundles.
- `reports/figures/` contains timestamped run artifacts and their manifests.
- `docs/` contains human-facing documentation and curated EDA deliverables.

## Context rules

- Before changing a module, inspect its existing contracts, callers, and nearby tests. Keep changes at the narrowest responsible layer.
- Treat source code and configuration as authoritative for runtime behavior. Use documentation for intent, rationale, and workflow context.
- Tie research claims to saved evidence. Keep exploratory findings, executed results, provenance and rights status, and independent audits distinguishable.
- Preserve reproducibility context when changing research artifacts: inputs or hashes, protocol, code version, execution details, outputs, and audit state.
- Keep generated run outputs in their established locations. Do not copy large evidence bundles into docs; link to their source records.
- Update the relevant index when adding or renaming a top-level area, and preserve stable paths where existing notes or scripts depend on them.
