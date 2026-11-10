#!/usr/bin/env python3
"""Read-only static Gate A check for the Phase 28 protocol draft."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
DRAFT = ROOT / "reports/figures/2026-11-09_01-12-39_phase27_feature_readiness/phase28_preregistration_candidate.md"
MATRIX = ROOT / "reports/figures/2026-11-09_01-12-39_phase27_feature_readiness/feature_readiness_matrix.csv"
OBJECTIVE = ROOT / "docs/CODEX_QUANT_PHASE28_GSPC_VARIANCE_MODEL_STUDY.md"


def main() -> None:
    draft = DRAFT.read_text()
    objective = OBJECTIVE.read_text()
    section = draft.split("## Fixed panel and baseline", 1)[1].split("## Evaluation and decision gates", 1)[0]
    panel = re.findall(r"^\d+\. `([^`]+)`:", section, flags=re.MULTILINE)
    with MATRIX.open(newline="") as handle:
        matrix = list(csv.DictReader(handle))
    ready = [row for row in matrix if row["experiment_ready"] == "True"]
    families = sorted({row["feature_family"] for row in ready})
    horizons = sorted({row["horizon_native_observations"] for row in ready})
    expected_six = "six-row frozen feature panel" in objective
    complete = expected_six and len(panel) == 6 and len(set(panel)) == 6
    result = {
        "audit": "static_protocol_gate_A",
        "objective_requires_six_row_panel": expected_six,
        "draft_panel_feature_ids": panel,
        "draft_panel_feature_count": len(panel),
        "draft_panel_feature_ids_unique": len(panel) == len(set(panel)),
        "phase27_matrix_experiment_ready_row_count": len(ready),
        "phase27_matrix_unique_feature_family_count": len(families),
        "phase27_matrix_feature_families": families,
        "phase27_matrix_horizons": horizons,
        "matrix_rows_are_feature_ids": False,
        "gate_a_pass": complete,
        "decision": "PROTOCOL_COMPLETE" if complete else "BLOCKED_PROTOCOL_INCOMPLETE",
        "no_database_or_target_access": True,
        "no_model_fit": True,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
