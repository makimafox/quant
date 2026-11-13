"""Check Phase84's gate through the existing runner without loading data or building targets."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from quant.eda.features.benchmark.eligibility import EligibilityEvidence
from quant.eda.features.benchmark.runner import run_experiment

ROOT = Path(__file__).resolve().parents[5]
PHASE = ROOT / "research/quant/phase84"
GATE = json.loads((ROOT / "research/quant/phase82/eligibility_result.json").read_text())
CONFIG_PATH = PHASE / "agents/models/model_tournament_configuration.json"
CONFIG = json.loads(CONFIG_PATH.read_text())
source_hashes = GATE["evidence_hashes"]
gates = GATE["gates"]


def gate_value(name: str):
    status = gates[name]["status"]
    return True if status == "PASS" else False if status == "FAIL" else None


evidence = EligibilityEvidence(
    dataset_id="public.market_prices",
    feature_engineering_verified=gate_value("G1_feature_engineering_verified"),
    source_lineage_verified=gate_value("G2_source_lineage_verified"),
    historical_pit_verified=gate_value("G3_historical_pit_verified"),
    dataset_authorized=gate_value("G4a_dataset_authorized"),
    authorization_by_operation={"model_execution": gate_value("G4b_operation_authorized")},
    target_construction_eligible=gate_value("G5_target_construction_eligible"),
    evaluation_interval_integrity_verified=gate_value("G6_evaluation_interval_integrity_verified"),
    evaluation_interval_previously_exposed=True,
    model_execution_eligible=gate_value("G7_model_execution_eligible"),
    evidence_refs={path: path for path in source_hashes},
    evidence_hashes=source_hashes,
)

protocol = {
    "protocol_id": "xauusd_phase84_price_forecast_v1",
    "protocol_path": str(CONFIG_PATH.relative_to(ROOT)),
    "protocol_sha256": hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest(),
}
results = []
for horizon in CONFIG["target"]["horizons"]:
    spec = {
        "schema_version": 1,
        "experiment_id": f"xauusd_phase84_forward_log_return_h{horizon}",
        "dataset_id": "public.market_prices",
        "source_id": "public.market_prices",
        "instrument_id": "XAUUSD",
        "source_snapshot_id": "787:787:",
        "source_snapshot_dir": "research/quant/phase84",
        "source_classification": "AUTHORIZED_INTERNAL_WAREHOUSE",
        "feature_ids": ["xau_close_only_baseline"],
        "target": {
            "target_type": "continuous",
            "horizon_rows": horizon,
            **protocol,
            "target_column": "forward_log_return",
            "metrics": ["mae", "rmse"],
        },
        "temporal_columns": {
            "observation_time": "trade_date",
            "feature_available_at": "assumed_bar_close_time_unverified",
            "prediction_cutoff": "assumed_after_completed_bar_unverified",
            "target_interval_start": "trade_date",
            "target_realization": "trade_date_plus_horizon",
            "label_available_at": "trade_date_plus_horizon",
        },
        "split": {
            "n_splits": CONFIG["evaluation"]["folds"],
            "min_train_size": CONFIG["evaluation"]["min_train_rows"],
            "test_size": CONFIG["evaluation"]["test_rows_per_fold"],
            "embargo_observations": horizon,
            "test_exposure_status": "EXPOSED",
        },
        "model": {"adapter_id": "last_close_zero_return", "config": {}},
        "preprocessing": {"scale": False, "impute_strategy": "median"},
        "metrics": ["mae", "rmse"],
        "execution_default": "dry_run",
        "research_mode": {
            "mode": "RETROSPECTIVE_EXPLORATORY",
            "intended_operation": "model_execution",
            "authorization_evidence": {
                "feature_engineering": "AUTHORIZED",
                "descriptive_statistics": "AUTHORIZED",
                "target_generation": "UNVERIFIED",
                "model_training": "UNVERIFIED",
                "model_evaluation": "UNVERIFIED",
                "model_execution": "UNVERIFIED",
            },
            "pit_evidence": "UNKNOWN",
            "evaluation_protocol": protocol,
            "output_claim_level": "EXPLORATORY_MODEL_RESULT",
        },
    }
    results.append(run_experiment(spec, evidence, mode="dry_run"))

output = {
    "phase": 84,
    "status": "DRY_RUN_BLOCKED_NO_EMPIRICAL_EXECUTION",
    "runner": "quant.eda.features.benchmark.runner.run_experiment",
    "snapshot_id": "787:787:",
    "results": results,
    "invariants": {
        "all_blocked": all(result["status"] == "EMPIRICAL_EXECUTION_BLOCKED" for result in results),
        "no_data_supplier_invoked": all(not result["data_supplier_invoked"] for result in results),
        "no_target_construction": all(not result["target_construction_performed"] for result in results),
        "no_model_fit": all(not result["model_fit_performed"] for result in results),
        "no_predictions": True,
    },
    "interpretation": "Existing gate dry-run only; it is not a synthetic tournament or empirical experiment.",
}
if not all(output["invariants"].values()):
    raise SystemExit("Phase84 dry-run invariant failed")

output_path = PHASE / "agents/models/dry_run_results.json"
output_path.write_text(json.dumps(output, indent=2) + "\n")
print(json.dumps({"status": output["status"], "horizons": len(results), "invariants": output["invariants"]}, indent=2))
