"""Machine-readable candidate benchmark protocols; these do not create labels."""

from __future__ import annotations

from copy import deepcopy
from typing import Any


def benchmark_specification() -> dict[str, Any]:
    """Return a fresh, JSON-serializable Phase 71 protocol proposal.

    Horizons are native observation rows within one source and instrument. They
    are not calendar durations and must be resolved against verified source
    semantics before target generation. Each target is a definition only.
    """
    return {
        "schema_version": 1,
        "research_phase": "phase71",
        "status": "BENCHMARK_SPECIFIED",
        "engineering_status": "BENCHMARK_ENGINEERING_VERIFIED",
        "predictive_evaluation_status": "PREDICTIVE_EVALUATION_NOT_ELIGIBLE",
        "evaluation_statuses": {
            "BENCHMARK_SPECIFIED": True,
            "BENCHMARK_ENGINEERING_VERIFIED": True,
            "PREDICTIVE_EVALUATION_ELIGIBLE": False,
            "PREDICTIVE_EVALUATION_COMPLETED": False,
        },
        "evaluation_completed": False,
        "scope": {
            "join_policy": "WITHIN_SOURCE_AND_INSTRUMENT_ONLY",
            "target_generation": "NOT_PERFORMED",
            "model_fitting": "NOT_PERFORMED",
            "historical_feature_status": "HISTORICAL_DESCRIPTIVE_ONLY",
        },
        "candidate_protocols": [
            {
                "protocol_id": "market_forward_log_return",
                "family": "RETURN_FORECASTING",
                "dataset_id": "public.market_prices",
                "target_definition": "log(close[t+h] / close[t]) using observed positive closes within the same instrument",
                "horizons_native_rows": [1, 5, 20],
                "target_kind": "CONTINUOUS",
                "candidate_metrics": ["mae", "rmse", "mae_vs_zero_return_baseline"],
                "naive_baseline": "zero_return",
                "statistical_baseline": "expanding_mean_of_training_targets",
                "eligibility_note": "Requires verified bar decision-time availability, positive-close semantics, and target-generation authorization.",
            },
            {
                "protocol_id": "market_forward_realized_volatility",
                "family": "VOLATILITY_FORECASTING",
                "dataset_id": "public.market_prices",
                "target_definition": "sqrt(sum of squared one-row close log returns over the next h native observations within the same instrument)",
                "horizons_native_rows": [5, 20],
                "target_kind": "CONTINUOUS_NONNEGATIVE",
                "candidate_metrics": ["mae", "rmse", "qlike"],
                "naive_baseline": "last_training_window_realized_volatility",
                "statistical_baseline": "expanding_mean_of_training_targets",
                "eligibility_note": "Candidate target only; no volatility labels are computed by this package.",
            },
            {
                "protocol_id": "market_forward_direction",
                "family": "DIRECTIONAL_CLASSIFICATION",
                "dataset_id": "public.market_prices",
                "target_definition": "sign(log(close[t+h] / close[t])); zero-return label handling must be preregistered",
                "horizons_native_rows": [1, 5, 20],
                "target_kind": "CLASSIFICATION_WITH_UNRESOLVED_ZERO_POLICY",
                "candidate_metrics": ["balanced_accuracy", "log_loss", "brier_score"],
                "naive_baseline": "training_majority_class",
                "statistical_baseline": "training_class_frequency_probabilities",
                "eligibility_note": "Do not construct until zero-label policy and authorization are verified.",
            },
            {
                "protocol_id": "market_volatility_regime_description",
                "family": "REGIME_RELATED",
                "dataset_id": "public.market_prices",
                "target_definition": "Future rolling volatility quantile regime; quantile thresholds fit on training data only",
                "horizons_native_rows": [20],
                "target_kind": "CLASSIFICATION",
                "candidate_metrics": ["balanced_accuracy", "log_loss"],
                "naive_baseline": "training_majority_class",
                "statistical_baseline": "training_class_frequency_probabilities",
                "eligibility_note": "Proposed derived target; thresholds and labels must never use validation or test observations.",
            },
        ],
        "evaluation_design": {
            "split_policy": "EXPANDING_CHRONOLOGICAL_TRAIN_VALIDATION_TEST",
            "split_fractions": {"train": 0.60, "validation": 0.20, "test": 0.20},
            "grouping": "Split independently within each instrument; never shuffle observations.",
            "purge_rows": "At least target horizon rows before each later interval, to remove overlapping forward targets.",
            "embargo_rows": "Total boundary exclusion is max(target_horizon, embargo); purge horizon rows before the boundary and place only any embargo excess after it.",
            "test_integrity": "Test interval must have documented exposure history and must not be described as sealed if previously exposed.",
            "preprocessing": "Fit imputation, scaling, feature selection, and learned transforms on training rows only; apply frozen transforms to validation/test.",
            "feature_cutoff": "Every feature value must be available by its decision-time cutoff; observation date alone is insufficient.",
        },
        "leakage_checks": [
            "single dataset and instrument per matrix",
            "feature availability no later than decision time",
            "target interval strictly after feature decision time",
            "purge overlapping target intervals at split boundaries",
            "fit all learned preprocessing on training rows only",
            "no target-derived columns in feature inputs",
            "record prior exposure of validation/test intervals",
        ],
        "reproducibility": {
            "record_source_snapshot_and_hashes": True,
            "record_feature_registry_and_selection_hashes": True,
            "record_protocol_and_code_revision": True,
            "record_split_boundaries_and_purge_embargo": True,
            "record_random_seed_and_library_versions": True,
            "record_all_preprocessing_fit_scope": True,
            "record_target_spec_without_claiming_target_execution": True,
        },
        "limitations": [
            "Protocol definitions are proposals, not predictive findings or execution authorization.",
            "Current Phase 70 matrices do not have verified historical source availability clocks.",
            "The bundled owner attestation does not independently establish vendor terms or predictive-use rights.",
            "Previously exposed intervals cannot be represented as unexposed holdouts.",
        ],
    }


def protocol_by_id(protocol_id: str) -> dict[str, Any]:
    """Return one candidate protocol without sharing mutable global state."""
    for protocol in benchmark_specification()["candidate_protocols"]:
        if protocol["protocol_id"] == protocol_id:
            return deepcopy(protocol)
    raise KeyError(f"unknown candidate protocol: {protocol_id}")
