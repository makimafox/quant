"""Evaluate Phase 82 empirical execution gate without loading observations."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from quant.eda.features.benchmark.eligibility import EligibilityEvidence, evaluate_eligibility

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE_PATHS = [
    "research/quant/phase78/dataset_eligibility.json",
    "research/quant/phase79/execution_results.json",
    "research/methodology/phase74/operation_eligibility.json",
    "research/features/data_use_authorization.json",
]


def check() -> dict:
    refs = {p: str((ROOT / p).relative_to(ROOT)) for p in EVIDENCE_PATHS}
    hashes = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in EVIDENCE_PATHS}
    evidence = EligibilityEvidence(
        dataset_id="public.market_prices",
        feature_engineering_verified=True,
        source_lineage_verified=True,
        historical_pit_verified=None,
        dataset_authorized=True,
        authorization_by_operation={"model_execution": None},
        target_construction_eligible=None,
        evaluation_interval_integrity_verified=False,
        evaluation_interval_previously_exposed=True,
        model_execution_eligible=None,
        evidence_refs={key: refs[key] for key in refs},
        evidence_hashes=hashes,
    )
    result = evaluate_eligibility(evidence, operation="model_execution")
    result.update({
        "phase": 82,
        "observations_loaded": False,
        "target_constructed": False,
        "model_fit": False,
        "evidence_note": "Feature/lineage gates follow existing verified Phase 72/78 records; unknown operation authorization, PIT, target rights and model execution remain fail-closed; prior evaluation exposure is a hard failure.",
    })
    return result


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
