"""Phase 82 model-run entry point; current blocked path reads no observations."""
from __future__ import annotations

import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO / "research/quant/phase82"))
from check_execution_eligibility import check  # noqa: E402


def main() -> int:
    gate = check()
    if gate["status"] != "ELIGIBLE":
        print(json.dumps({
            "phase": 82,
            "status": "NOT_EXECUTED_BLOCKED_BY_ELIGIBILITY",
            "eligibility": gate,
            "observations_loaded": False,
            "target_constructed": False,
            "model_fit": False,
            "scoring_performed": False,
            "model_configuration": "research/quant/phase82/agents/models/model_configuration.json",
        }, indent=2))
        return 2
    raise RuntimeError(
        "Eligibility passed, but Phase 82 price-task adapters and an eligible, "
        "snapshot-bound feature supplier must be reviewed and wired before fitting."
    )


if __name__ == "__main__":
    raise SystemExit(main())
