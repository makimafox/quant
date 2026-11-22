"""Governance-gated feature-to-model experiment orchestration.

The default path is a pure eligibility dry run. It never invokes feature,
target, model, or preprocessing suppliers. Empirical execution is opt-in and
requires independently referenced evidence for G1–G7 before any callback.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any

import numpy as np
import pandas as pd

from quant.eda.features.benchmark.eligibility import (
    EligibilityEvidence,
    evaluate_eligibility,
)
from quant.eda.features.benchmark.research_modes import (
    ResearchMode,
    evaluate_research_mode,
)
from quant.eda.features.benchmark.evaluation import (
    compute_baseline_relative_improvement,
    compute_metrics,
    compute_price_metrics,
    compute_return_diagnostics,
    reconstruct_price_levels,
    validate_metrics,
)
from quant.eda.features.benchmark.splits import (
    TemporalColumns,
    assert_no_train_evaluation_label_overlap,
    validate_feature_timing,
    validate_snapshot_scope,
    validate_target_timing,
    train_validation_test_splits,
)
from quant.eda.features.quality.diagnostics import verify_matrix_bundle

FeatureLoader = Callable[[Mapping[str, Any]], pd.DataFrame]
TargetBuilder = Callable[[pd.DataFrame, Mapping[str, Any]], pd.DataFrame]


def _synthetic_software_test_inputs(
    specification: Mapping[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build deterministic in-memory inputs; software_test never accepts suppliers."""
    split = specification["split"]
    horizon = int(specification["target"]["horizon_rows"])
    n = (
        int(split["min_train_size"])
        + int(split["n_splits"]) * int(split["test_size"])
        + (int(split.get("embargo_observations", 0)) * (int(split["n_splits"]) + 1))
        + horizon
        + 4
    )
    times = pd.date_range("2020-01-01", periods=n, freq="D", tz="UTC")
    cutoff = times + pd.Timedelta(minutes=1)
    index = np.arange(n, dtype=float)
    features = pd.DataFrame(
        {
            "dataset_id": specification["dataset_id"],
            "instrument_id": specification["instrument_id"],
            "source_snapshot_id": specification["source_snapshot_id"],
            specification["temporal_columns"]["observation_time"]: times,
            specification["temporal_columns"]["feature_available_at"]: cutoff,
            specification["temporal_columns"]["prediction_cutoff"]: cutoff,
        }
    )
    for position, feature_id in enumerate(specification["feature_ids"], start=1):
        values = np.sin(index / (position + 2)) + np.cos(index / (position + 3))
        if specification["target"].get("target_type") == "continuous_nonnegative":
            values = np.abs(values) + 0.1
        features[feature_id] = values
    features.attrs.update(
        {
            "source_classification": "SOFTWARE_TEST_ONLY",
            "database_snapshot_id": specification["source_snapshot_id"],
            "fixture_generator": "benchmark.runner._synthetic_software_test_inputs",
        }
    )

    close_index = np.arange(n + horizon, dtype=float)
    close = 100.0 * np.exp(
        np.cumsum(
            0.001 * np.sin(close_index / 5.0) + 0.0002 * np.cos(close_index / 7.0)
        )
    )
    target_column = str(specification["target"].get("target_column", "target"))
    target_series = np.log(close[horizon : horizon + n] / close[:n])
    if specification["target"].get("target_type") == "continuous_nonnegative":
        target_series = np.abs(target_series)
    target_values: dict[str, Any] = {
        specification["temporal_columns"]["prediction_cutoff"]: cutoff,
        specification["temporal_columns"]["target_interval_start"]: cutoff
        + pd.Timedelta(days=1),
        specification["temporal_columns"]["target_realization"]: cutoff
        + pd.Timedelta(days=horizon),
        specification["temporal_columns"]["label_available_at"]: cutoff
        + pd.Timedelta(days=horizon, minutes=1),
        target_column: target_series,
    }
    origin_column = specification["target"].get("origin_close_column")
    if origin_column:
        target_values[str(origin_column)] = close[:n]
    targets = pd.DataFrame(target_values, index=features.index)
    targets.attrs["source_classification"] = "SOFTWARE_TEST_ONLY"
    return features, targets


def _required(spec: Mapping[str, Any], key: str) -> Any:
    value = spec.get(key)
    if value is None or value == "":
        raise ValueError(f"experiment specification requires {key}")
    return value


def validate_runner_specification(spec: Mapping[str, Any]) -> None:
    """Validate a Phase 72 execution request without accessing its data."""
    if spec.get("schema_version") != 1:
        raise ValueError("unsupported runner specification schema_version")
    for key in (
        "experiment_id",
        "dataset_id",
        "instrument_id",
        "source_snapshot_id",
        "source_snapshot_dir",
        "feature_ids",
        "target",
        "temporal_columns",
        "split",
        "model",
    ):
        _required(spec, key)
    if not isinstance(spec["feature_ids"], list) or not spec["feature_ids"]:
        raise ValueError("feature_ids must be a nonempty list")
    if len(spec["feature_ids"]) != len(set(spec["feature_ids"])):
        raise ValueError("feature_ids must be unique")
    target = spec["target"]
    if not isinstance(target, Mapping):
        raise ValueError("target must be an object")
    if target.get("target_type") not in {
        "continuous",
        "continuous_nonnegative",
        "classification",
    }:
        raise ValueError("target.target_type is unsupported")
    if type(target.get("horizon_rows")) is not int or target["horizon_rows"] < 1:
        raise ValueError("target.horizon_rows must be a positive integer")
    price_metrics = target.get("price_metrics", [])
    if not isinstance(price_metrics, list) or set(price_metrics) - {
        "price_mae",
        "price_rmse",
    }:
        raise ValueError(
            "target.price_metrics must contain only price_mae and price_rmse"
        )
    origin_close_column = target.get("origin_close_column")
    if origin_close_column is not None and (
        not isinstance(origin_close_column, str) or not origin_close_column
    ):
        raise ValueError(
            "target.origin_close_column must be a nonempty string when specified"
        )
    if price_metrics:
        if target.get("target_type") != "continuous":
            raise ValueError(
                "quoted-price metrics require a continuous log-return target"
            )
        if target.get("price_reconstruction") != "origin_close_times_exp_target":
            raise ValueError(
                "quoted-price metrics require price_reconstruction=origin_close_times_exp_target"
            )
        if origin_close_column is None:
            raise ValueError("quoted-price metrics require target.origin_close_column")
    elif target.get("price_reconstruction") not in (
        None,
        "origin_close_times_exp_target",
    ):
        raise ValueError("target.price_reconstruction is unsupported")
    split = spec["split"]
    if not isinstance(split, Mapping):
        raise ValueError("split must be an object")
    for key in ("n_splits", "min_train_size"):
        if type(split.get(key)) is not int or split[key] < 1:
            raise ValueError(f"split.{key} must be a positive integer")
    embargo = split.get("embargo_observations", 0)
    if type(embargo) is not int or embargo < 0:
        raise ValueError("split.embargo_observations must be a nonnegative integer")
    if type(split.get("test_size")) is not int or split["test_size"] < 1:
        raise ValueError("split.test_size must be a positive integer")
    if split.get("test_exposure_status") not in {
        "VERIFIED_UNEXPOSED",
        "EXPOSED",
        "UNKNOWN",
        "SOFTWARE_TEST_ONLY",
    }:
        raise ValueError("split.test_exposure_status must be explicit")
    model = spec["model"]
    if not isinstance(model, Mapping) or not isinstance(model.get("adapter_id"), str):
        raise ValueError("model.adapter_id is required")
    columns = spec["temporal_columns"]
    if not isinstance(columns, Mapping):
        raise ValueError("temporal_columns must be an object")
    required_temporal = {
        "observation_time",
        "feature_available_at",
        "prediction_cutoff",
        "target_interval_start",
        "target_realization",
        "label_available_at",
    }
    if required_temporal - set(columns):
        raise ValueError(
            f"temporal_columns missing {sorted(required_temporal - set(columns))}"
        )
    if spec.get("execution_default", "dry_run") != "dry_run":
        raise ValueError("execution_default must be dry_run")
    research_mode = spec.get("research_mode")
    if not isinstance(research_mode, Mapping):
        raise ValueError("research_mode contract is required")
    if research_mode.get("mode") == "SOFTWARE_TEST_ONLY":
        if spec.get("source_classification") != "SOFTWARE_TEST_ONLY":
            raise ValueError(
                "SOFTWARE_TEST_ONLY research mode requires isolated synthetic source classification"
            )
    else:
        required_mode_fields = {
            "mode",
            "intended_operation",
            "authorization_evidence",
            "pit_evidence",
            "evaluation_protocol",
            "output_claim_level",
        }
        if required_mode_fields - set(research_mode):
            raise ValueError(
                f"research_mode missing {sorted(required_mode_fields - set(research_mode))}"
            )
        if not isinstance(research_mode.get("authorization_evidence"), Mapping):
            raise ValueError("research_mode.authorization_evidence must be a mapping")
        if not isinstance(research_mode.get("evaluation_protocol"), Mapping):
            raise ValueError("research_mode.evaluation_protocol must be a mapping")
        source_id = spec.get("source_id")
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError(
                "source_id is required for empirical research-mode requests"
            )
        if (
            not isinstance(target.get("protocol_id"), str)
            or not target["protocol_id"].strip()
        ):
            raise ValueError(
                "target.protocol_id is required for empirical research-mode requests"
            )
        if (
            not isinstance(target.get("protocol_path"), str)
            or not target["protocol_path"].strip()
        ):
            raise ValueError(
                "target.protocol_path is required for empirical research-mode requests"
            )
        if not isinstance(target.get("protocol_sha256"), str) or not re.fullmatch(
            r"[0-9a-f]{64}", target["protocol_sha256"]
        ):
            raise ValueError(
                "target.protocol_sha256 must be a lowercase SHA-256 digest"
            )


def _evaluation_design_sha256(specification: Mapping[str, Any]) -> str:
    evaluation_design = {
        "split": specification.get("split"),
        "target": specification.get("target"),
        "temporal_columns": specification.get("temporal_columns"),
        "model": specification.get("model"),
        "preprocessing": specification.get("preprocessing"),
        "metrics": specification.get(
            "metrics", specification.get("model", {}).get("metrics")
        ),
    }
    return hashlib.sha256(
        json.dumps(
            evaluation_design, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _evaluate_spec_research_mode(specification: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate the explicit mode/claim contract attached to a runner request."""
    contract = specification["research_mode"]
    if contract.get("mode") == "SOFTWARE_TEST_ONLY":
        return {
            "status": "NOT_EMPIRICAL",
            "eligible": True,
            "mode": "SOFTWARE_TEST_ONLY",
            "dataset_id": specification["dataset_id"],
            "output_claim_level": "SOFTWARE_TEST_ONLY",
            "limitations": [
                "Synthetic software fixtures are not empirical evidence or research results."
            ],
        }
    evaluation_protocol = dict(contract["evaluation_protocol"])
    feature_ids = sorted(str(value) for value in specification.get("feature_ids", []))
    feature_fingerprint = hashlib.sha256(
        json.dumps(
            feature_ids, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()
    evaluation_fingerprint = _evaluation_design_sha256(specification)
    evaluation_protocol["request_scope"] = {
        "source_id": specification.get("source_id"),
        "instrument_id": specification.get("instrument_id"),
        "source_snapshot_id": specification.get("source_snapshot_id"),
        "feature_ids": feature_ids,
        "feature_set_sha256": feature_fingerprint,
        "evaluation_design_sha256": evaluation_fingerprint,
    }
    return evaluate_research_mode(
        ResearchMode(
            mode=contract["mode"],
            dataset_id=str(specification["dataset_id"]),
            intended_operation=contract["intended_operation"],
            authorization_evidence=contract["authorization_evidence"],
            pit_evidence=contract["pit_evidence"],
            evaluation_protocol=evaluation_protocol,
            output_claim_level=contract["output_claim_level"],
        )
    )


def _gate_report(evidence: EligibilityEvidence) -> dict[str, Any]:
    return evaluate_eligibility(evidence, operation="model_execution")


def _missing_gate_refs(
    eligibility: Mapping[str, Any], evidence: EligibilityEvidence
) -> list[str]:
    refs = evidence.evidence_refs
    required = eligibility["required_gates"]
    aliases = {
        "G1_feature_engineering_verified": ("G1_feature_engineering_verified", "G1"),
        "G2_source_lineage_verified": ("G2_source_lineage_verified", "G2"),
        "G3_historical_pit_verified": ("G3_historical_pit_verified", "G3"),
        "G4_dataset_and_operation_authorized": (),
        "G5_target_construction_eligible": ("G5_target_construction_eligible", "G5"),
        "G6_evaluation_interval_integrity_verified": (
            "G6_evaluation_interval_integrity_verified",
            "G6",
        ),
        "G7_model_execution_eligible": ("G7_model_execution_eligible", "G7"),
    }
    required_groups = [
        aliases.get(name, (name,))
        for name in required
        if name != "G4_dataset_and_operation_authorized"
    ]
    # Dataset and operation rights are separate evidence scopes, never a
    # single combined G4 assertion.
    required_groups.extend((("G4a_dataset_authorized",), ("G4b_operation_authorized",)))
    missing = []
    hashes = evidence.evidence_hashes
    repo_root = Path(__file__).resolve().parents[5]
    for alternatives in required_groups:
        verified = False
        for key in alternatives:
            ref, expected = refs.get(key), hashes.get(key)
            if (
                not isinstance(ref, str)
                or not ref.strip()
                or not isinstance(expected, str)
            ):
                continue
            path = Path(ref)
            path = path if path.is_absolute() else repo_root / path
            try:
                resolved = path.resolve(strict=True)
                if not resolved.is_relative_to(repo_root) or not resolved.is_file():
                    continue
                actual = hashlib.sha256(resolved.read_bytes()).hexdigest()
            except OSError:
                continue
            if actual == expected:
                verified = True
                break
        if not verified:
            missing.append("|".join(alternatives))
    return missing


def _missing_gate_records(
    specification: Mapping[str, Any],
    evidence: EligibilityEvidence,
    *,
    exploratory: bool = False,
) -> list[str]:
    """Validate independently reviewed, gate-scoped evidence records.

    A matching file hash alone proves only that a file exists. Each execution
    gate therefore needs a record that identifies the gate, dataset, reviewer,
    verification time, and exact source artifact/hash.
    """
    records = evidence.evidence_records
    repo_root = Path(__file__).resolve().parents[5]
    gate_specs = {
        "G1": ("G1_feature_engineering_verified", "G1", None),
        "G2": ("G2_source_lineage_verified", "G2", None),
        "G3": ("G3_historical_pit_verified", "G3", None),
        "G4a": (
            "G4a_dataset_authorized",
            None,
            "INDEPENDENT_DATASET_RIGHTS_VERIFICATION",
        ),
        "G4b": (
            "G4b_operation_authorized",
            None,
            "INDEPENDENT_OPERATION_AUTHORIZATION",
        ),
        "G5": ("G5_target_construction_eligible", "G5", None),
        "G6": ("G6_evaluation_interval_integrity_verified", "G6", None),
        "G7": ("G7_model_execution_eligible", "G7", None),
    }
    missing: list[str] = []
    for gate_id, (canonical_ref, short_ref, required_basis) in gate_specs.items():
        if exploratory and gate_id in {"G3", "G6"}:
            continue
        record = records.get(gate_id)
        if not isinstance(record, Mapping):
            missing.append(gate_id)
            continue
        if (
            record.get("gate_id") != gate_id
            or record.get("dataset_id") != specification["dataset_id"]
            or record.get("status") != "VERIFIED"
            or not isinstance(record.get("reviewer"), str)
            or not record["reviewer"].strip()
            or not isinstance(record.get("verified_at_utc"), str)
        ):
            missing.append(gate_id)
            continue
        try:
            verified_at = datetime.fromisoformat(
                record["verified_at_utc"].replace("Z", "+00:00")
            )
        except ValueError:
            missing.append(gate_id)
            continue
        if verified_at.tzinfo is None or verified_at.utcoffset() is None:
            missing.append(gate_id)
            continue
        if gate_id == "G4a" and record.get("authorization_basis") != required_basis:
            missing.append(gate_id)
            continue
        if gate_id == "G4b" and (
            record.get("authorization_basis") != required_basis
            or record.get("operation") != "model_execution"
        ):
            missing.append(gate_id)
            continue
        if gate_id == "G6":
            interval = record.get("evaluation_interval")
            static_scope = {
                "dataset_id": specification["dataset_id"],
                "instrument_id": specification["instrument_id"],
                "source_snapshot_id": specification["source_snapshot_id"],
                "protocol_id": specification["target"].get("protocol_id"),
                "protocol_sha256": specification["target"].get("protocol_sha256"),
                "test_size": specification["split"]["test_size"],
            }
            if (
                record.get("test_exposure_status") != "VERIFIED_UNEXPOSED"
                or not isinstance(record.get("evaluation_interval_id"), str)
                or not isinstance(interval, Mapping)
                or any(
                    interval.get(key) != value for key, value in static_scope.items()
                )
                or not isinstance(interval.get("prediction_cutoff_start"), str)
                or not isinstance(interval.get("prediction_cutoff_end"), str)
                or interval.get("fingerprint_sha256")
                != _evaluation_interval_fingerprint(
                    {
                        key: value
                        for key, value in interval.items()
                        if key != "fingerprint_sha256"
                    }
                )
                or record.get("evaluation_interval_id")
                != interval.get("fingerprint_sha256")
            ):
                missing.append(gate_id)
                continue
        artifact = record.get("source_artifact")
        digest = record.get("source_sha256")
        if (
            not isinstance(artifact, str)
            or not isinstance(digest, str)
            or len(digest) != 64
        ):
            missing.append(gate_id)
            continue
        ref_keys = (canonical_ref, short_ref) if short_ref else (canonical_ref,)
        ref_matches = any(
            evidence.evidence_refs.get(key) == artifact
            and evidence.evidence_hashes.get(key) == digest
            for key in ref_keys
        )
        path = Path(artifact)
        path = path if path.is_absolute() else repo_root / path
        try:
            resolved = path.resolve(strict=True)
            actual = hashlib.sha256(resolved.read_bytes()).hexdigest()
        except OSError:
            missing.append(gate_id)
            continue
        if (
            not resolved.is_relative_to(repo_root)
            or not resolved.is_file()
            or actual != digest
            or not ref_matches
        ):
            missing.append(gate_id)
    return missing


def _exploratory_gate_report(evidence: EligibilityEvidence) -> dict[str, Any]:
    """Keep PIT and exposure visible while excluding them from exploratory gates."""
    report = _gate_report(evidence)
    report["required_gates"] = [
        name
        for name in report["required_gates"]
        if name
        not in {
            "G3_historical_pit_verified",
            "G6_evaluation_interval_integrity_verified",
        }
    ]
    report["status"] = (
        "ELIGIBLE"
        if all(
            report["gates"][name]["status"] == "PASS"
            for name in report["required_gates"]
        )
        else "INELIGIBLE"
    )
    report["eligibility_state"] = (
        "RETROSPECTIVE_EXPLORATORY_ELIGIBLE"
        if report["status"] == "ELIGIBLE"
        else "RETROSPECTIVE_EXPLORATORY_NOT_ELIGIBLE"
    )
    report["interpretation"] = (
        "G3 PIT and G6 exposure remain visible but do not establish historical validity in retrospective exploratory mode."
    )
    return report


def _evaluation_interval_fingerprint(interval: Mapping[str, Any]) -> str:
    payload = json.dumps(
        interval, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def _expected_test_interval(
    specification: Mapping[str, Any], features: pd.DataFrame
) -> dict[str, Any]:
    test_size = specification["split"]["test_size"]
    cutoff_column = specification["temporal_columns"]["prediction_cutoff"]
    if cutoff_column not in features or len(features) <= test_size:
        raise ValueError(
            "cannot derive final test interval from the supplied feature matrix"
        )
    cutoffs = pd.to_datetime(features[cutoff_column], utc=True, errors="raise")
    start = cutoffs.iloc[-test_size]
    end = cutoffs.iloc[-1]
    return {
        "dataset_id": specification["dataset_id"],
        "instrument_id": specification["instrument_id"],
        "source_snapshot_id": specification["source_snapshot_id"],
        "protocol_id": specification["target"].get("protocol_id"),
        "protocol_sha256": specification["target"].get("protocol_sha256"),
        "test_size": test_size,
        "prediction_cutoff_start": start.isoformat().replace("+00:00", "Z"),
        "prediction_cutoff_end": end.isoformat().replace("+00:00", "Z"),
    }


def _verify_actual_test_interval(
    specification: Mapping[str, Any],
    evidence: EligibilityEvidence,
    features: pd.DataFrame,
) -> bool:
    record = evidence.evidence_records.get("G6")
    if (
        not isinstance(record, Mapping)
        or record.get("test_exposure_status") != "VERIFIED_UNEXPOSED"
    ):
        return False
    interval = record.get("evaluation_interval")
    if not isinstance(interval, Mapping):
        return False
    try:
        expected = _expected_test_interval(specification, features)
    except (KeyError, TypeError, ValueError):
        return False
    return (
        {key: value for key, value in interval.items() if key != "fingerprint_sha256"}
        == expected
        and interval.get("fingerprint_sha256")
        == _evaluation_interval_fingerprint(expected)
        and record.get("evaluation_interval_id") == interval.get("fingerprint_sha256")
    )


def _missing_research_authorization_records(
    specification: Mapping[str, Any],
    evidence: EligibilityEvidence,
    decision: Mapping[str, Any],
) -> list[str]:
    """Bind each declared operation permission to a reviewer-checked artifact hash.

    Records use ``G4_operation_<name>`` keys in evidence_records and matching
    evidence_refs/evidence_hashes keys. This prevents a caller-supplied
    AUTHORIZED label or generic model-execution gate from standing in for
    target, training, and evaluation permissions.
    """
    if decision.get("mode") == "SOFTWARE_TEST_ONLY":
        return []
    mode_contract = specification["research_mode"]
    auth = mode_contract["authorization_evidence"]
    required = decision.get("required_authorizations", [])
    records = evidence.evidence_records
    repo_root = Path(__file__).resolve().parents[5]
    missing: list[str] = []
    accepted_use_aliases = {
        "target_generation": {"target_generation", "predictive_target_construction"},
        "model_training": {"model_training", "machine_learning_training"},
        "model_evaluation": {"model_evaluation", "machine_learning_testing"},
        "model_execution": {"model_execution"},
        "historical_backtest": {"historical_backtest"},
        "prospective_validation": {"prospective_validation"},
    }
    for operation in required:
        if auth.get(operation) != "AUTHORIZED":
            continue
        key = f"G4_operation_{operation}"
        record = records.get(key)
        if not isinstance(record, Mapping):
            missing.append(key)
            continue
        artifact, digest = record.get("source_artifact"), record.get("source_sha256")
        try:
            path = Path(str(artifact))
            path = path if path.is_absolute() else repo_root / path
            resolved = path.resolve(strict=True)
            if not resolved.is_relative_to((repo_root / "docs/source_use").resolve()):
                missing.append(key)
                continue
            actual = hashlib.sha256(resolved.read_bytes()).hexdigest()
            manifest = json.loads(resolved.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            missing.append(key)
            continue
        if not isinstance(manifest, Mapping):
            missing.append(key)
            continue
        evidence_path = manifest.get("evidence_path")
        evidence_digest = manifest.get("evidence_sha256")
        evidence_resolved = None
        evidence_actual = None
        try:
            evidence_path_obj = Path(str(evidence_path))
            evidence_path_obj = (
                evidence_path_obj
                if evidence_path_obj.is_absolute()
                else repo_root / evidence_path_obj
            )
            evidence_resolved = evidence_path_obj.resolve(strict=True)
            if evidence_resolved.is_relative_to(
                (repo_root / "docs/source_use").resolve()
            ):
                evidence_actual = hashlib.sha256(
                    evidence_resolved.read_bytes()
                ).hexdigest()
        except (OSError, ValueError):
            pass
        permitted = manifest.get(
            "permitted_operations", manifest.get("permitted_uses", [])
        )
        if not isinstance(permitted, list):
            permitted = []
        permitted_uses = {value for value in permitted if isinstance(value, str)}
        reviewed_at = manifest.get("reviewed_at", manifest.get("reviewed_at_utc"))
        authorization_owner = manifest.get("authorization_owner")
        reviewed_by = manifest.get("reviewed_by")
        instruments = manifest.get("instruments", [])
        if not isinstance(instruments, list):
            instruments = []
        if isinstance(manifest.get("instrument"), str):
            instruments = [*instruments, manifest["instrument"]]
        protocol_id = specification["target"].get("protocol_id")
        if (
            record.get("gate_id") != key
            or record.get("dataset_id") != specification["dataset_id"]
            or record.get("operation") != operation
            or record.get("status") != "VERIFIED"
            or not isinstance(reviewed_by, str)
            or not reviewed_by.strip()
            or record.get("reviewer") != reviewed_by
            or not isinstance(authorization_owner, str)
            or not authorization_owner.strip()
            or record.get("authorization_owner") != authorization_owner
            or reviewed_by == authorization_owner
            or manifest.get("status") != "AUTHORIZED"
            or manifest.get("review_status") != "APPROVED"
            or manifest.get("dataset_id") != specification["dataset_id"]
            or not isinstance(manifest.get("authority"), str)
            or not manifest["authority"].strip()
            or manifest.get("authority_type")
            not in {"SOURCE_RIGHTS_HOLDER", "AUTHORIZED_LICENSEE"}
            or manifest.get("source") != specification.get("source_id")
            or not _source_matches_dataset_inventory(
                str(specification["dataset_id"]),
                str(specification["instrument_id"]),
                str(specification.get("source_id", "")),
                repo_root=repo_root,
            )
            or str(specification["instrument_id"]) not in instruments
            or not (permitted_uses & accepted_use_aliases.get(operation, {operation}))
            or manifest.get("protocol_id") != protocol_id
            or manifest.get("protocol_sha256")
            != specification["target"].get("protocol_sha256")
            or not isinstance(reviewed_at, str)
            or record.get("verified_at_utc") != reviewed_at
            or not isinstance(digest, str)
            or actual != digest
            or not resolved.is_relative_to(repo_root)
            or not resolved.is_relative_to((repo_root / "docs/source_use").resolve())
            or evidence.evidence_refs.get(key) != artifact
            or evidence.evidence_hashes.get(key) != digest
            or not isinstance(evidence_digest, str)
            or manifest.get("reviewed_evidence_sha256") != evidence_digest
            or evidence_resolved is None
            or not evidence_resolved.is_relative_to(
                (repo_root / "docs/source_use").resolve()
            )
            or evidence_actual != evidence_digest
        ):
            missing.append(key)
            continue
        try:
            verified_at = datetime.fromisoformat(reviewed_at.replace("Z", "+00:00"))
        except ValueError:
            missing.append(key)
            continue
        if verified_at.tzinfo is None or verified_at.utcoffset() is None:
            missing.append(key)
    return missing


def _source_matches_dataset_inventory(
    dataset_id: str,
    instrument_id: str,
    source_id: str,
    *,
    repo_root: Path | None = None,
) -> bool:
    """Check requested source/instrument against the saved internal inventory."""
    root = repo_root or Path(__file__).resolve().parents[5]
    path = root / "research/features/dataset_inventory.json"
    try:
        inventory = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    dataset = next(
        (
            item
            for item in inventory.get("datasets", [])
            if item.get("dataset_id") == dataset_id
        ),
        None,
    )
    if not isinstance(dataset, Mapping):
        return False
    group = next(
        (
            item
            for item in dataset.get("groups", [])
            if str(item.get("identifier")) == instrument_id
        ),
        None,
    )
    if not isinstance(group, Mapping):
        return False
    recorded_source = group.get("source_metadata_and_quality", {}).get("source")
    summary = dataset.get("integrity_summary", {})
    for section in ("by_series", "by_commodity", "by_symbol"):
        item = summary.get(section, {}).get(instrument_id)
        if not recorded_source and isinstance(item, Mapping):
            recorded_source = item.get("source")
    return (
        isinstance(recorded_source, str)
        and isinstance(source_id, str)
        and recorded_source.casefold() == source_id.casefold()
    )


def _protocol_evidence_errors(specification: Mapping[str, Any]) -> list[str]:
    """Verify exact frozen target-protocol bytes before any empirical suppliers."""
    target = specification["target"]
    root = Path(__file__).resolve().parents[5]
    path = Path(target["protocol_path"])
    path = path if path.is_absolute() else root / path
    try:
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(root):
            return ["target.protocol_path"]
        protocol_bytes = resolved.read_bytes()
        actual = hashlib.sha256(protocol_bytes).hexdigest()
        protocol = json.loads(protocol_bytes)
    except OSError:
        return ["target.protocol_path"]
    except (UnicodeDecodeError, json.JSONDecodeError):
        return ["target.protocol_content"]
    if (
        not resolved.is_relative_to(root)
        or not resolved.is_file()
        or actual != target["protocol_sha256"]
    ):
        return ["target.protocol_sha256"]
    if (
        not isinstance(protocol, Mapping)
        or not isinstance(protocol.get("target"), Mapping)
        or protocol["target"].get("protocol_id") != target["protocol_id"]
    ):
        return ["target.protocol_id"]
    return []


def _verify_empirical_source_bundle(
    specification: Mapping[str, Any], evidence: EligibilityEvidence
) -> dict[str, Any]:
    """Verify the on-disk source bundle and tie G2 evidence to its manifest."""
    repo_root = Path(__file__).resolve().parents[5]
    snapshot_dir = Path(str(specification["source_snapshot_dir"]))
    snapshot_dir = (
        snapshot_dir if snapshot_dir.is_absolute() else repo_root / snapshot_dir
    )
    snapshot_dir = snapshot_dir.resolve(strict=True)
    if not snapshot_dir.is_relative_to(repo_root):
        raise ValueError("source_snapshot_dir must remain inside the repository")
    verification = verify_matrix_bundle(snapshot_dir)
    if verification.get("database_snapshot_id") != specification["source_snapshot_id"]:
        raise ValueError("verified source bundle snapshot does not match request")
    refs = evidence.evidence_refs
    hashes = evidence.evidence_hashes
    g2_keys = ("G2_source_lineage_verified", "G2")
    matching = False
    expected_manifest = (snapshot_dir / "manifest.json").resolve()
    for key in g2_keys:
        reference = refs.get(key)
        if not isinstance(reference, str):
            continue
        ref_path = Path(reference)
        ref_path = ref_path if ref_path.is_absolute() else repo_root / ref_path
        try:
            ref_path = ref_path.resolve(strict=True)
        except OSError:
            continue
        if ref_path == expected_manifest and hashes.get(key) == verification.get(
            "manifest_sha256"
        ):
            matching = True
            break
    if not matching:
        raise ValueError(
            "G2 evidence reference/hash must identify the verified source snapshot manifest"
        )
    return verification


def validate_empirical_matrix_verification(
    features: pd.DataFrame,
    specification: Mapping[str, Any],
    bundle_verification: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """Require frame metadata to match the independently verified bundle."""
    verification = features.attrs.get("verification")
    if not isinstance(verification, Mapping):
        raise ValueError(
            "empirical execution requires verified feature matrix bundle metadata"
        )
    expected = bundle_verification
    if expected is None:
        repo_root = Path(__file__).resolve().parents[5]
        source_dir = Path(str(specification["source_snapshot_dir"]))
        source_dir = source_dir if source_dir.is_absolute() else repo_root / source_dir
        expected = verify_matrix_bundle(source_dir)
    if verification.get("database_snapshot_id") != specification["source_snapshot_id"]:
        raise ValueError("feature verification snapshot does not match request")
    if verification.get("manifest_sha256") != expected.get("manifest_sha256"):
        raise ValueError(
            "feature verification manifest hash does not match on-disk bundle"
        )
    dataset_key = str(specification["dataset_id"]).rsplit(".", 1)[-1]
    matrix_hash = verification.get("matrix_sha256", {}).get(dataset_key)
    expected_matrix_hash = expected.get("matrix_sha256", {}).get(dataset_key)
    if not isinstance(matrix_hash, str) or matrix_hash != expected_matrix_hash:
        raise ValueError(
            "feature matrix hash does not match verified on-disk source bundle"
        )
    if (
        features.attrs.get("database_snapshot_id")
        != specification["source_snapshot_id"]
    ):
        raise ValueError("feature matrix metadata snapshot does not match request")
    return {
        "manifest_sha256": str(expected["manifest_sha256"]),
        "matrix_sha256": str(expected_matrix_hash),
    }


def validate_empirical_matrix_content(
    features: pd.DataFrame,
    specification: Mapping[str, Any],
) -> None:
    """Bind callback rows to the independently loaded, verified source matrix.

    DataFrame attrs are caller-controlled metadata. Empirical execution therefore
    compares every source identity and configured feature value with a fresh
    curated read of the verified snapshot before target construction.
    """
    from quant.eda.features.benchmark.matrix import build_research_matrix

    repo_root = Path(__file__).resolve().parents[5]
    snapshot_dir = Path(str(specification["source_snapshot_dir"]))
    snapshot_dir = (
        snapshot_dir if snapshot_dir.is_absolute() else repo_root / snapshot_dir
    )
    expected = build_research_matrix(
        dataset=str(specification["dataset_id"]),
        snapshot_dir=snapshot_dir,
        instruments=str(specification["instrument_id"]),
        features=list(specification["feature_ids"]),
        verify=True,
    )
    assert_empirical_rows_match_source(features, expected, specification)


def assert_empirical_rows_match_source(
    features: pd.DataFrame,
    expected: pd.DataFrame,
    specification: Mapping[str, Any],
) -> None:
    """Compare loader output with source rows; split out for synthetic tests."""
    identity_columns = [
        "dataset_id",
        "instrument_id",
        "observation_timestamp",
        "availability_status",
        "available_at",
        "source_snapshot_id",
    ]
    if set(identity_columns) - set(features.columns):
        raise ValueError("empirical feature rows are missing source identity columns")
    if len(features) != len(expected):
        raise ValueError(
            "loaded empirical feature row count does not match verified source matrix"
        )
    keys = ["dataset_id", "instrument_id", "observation_timestamp"]
    if features.duplicated(keys).any() or expected.duplicated(keys).any():
        raise ValueError(
            "empirical feature rows contain duplicate source identity keys"
        )
    source_columns: dict[str, str] = {}
    for feature_id in specification["feature_ids"]:
        matches = [
            column
            for column in expected.columns
            if column == feature_id or column.startswith(f"{feature_id}@")
        ]
        if len(matches) != 1:
            raise ValueError(
                f"verified source matrix does not resolve feature {feature_id!r} uniquely"
            )
        loaded_matches = [
            column
            for column in features.columns
            if column == feature_id or column.startswith(f"{feature_id}@")
        ]
        if len(loaded_matches) != 1:
            raise ValueError(
                f"loaded empirical matrix does not resolve feature {feature_id!r} uniquely"
            )
        source_columns[matches[0]] = loaded_matches[0]

    left = expected[[*identity_columns, *source_columns]].copy()
    right = features[[*identity_columns, *source_columns.values()]].copy()
    right.columns = [*identity_columns, *source_columns]
    left = left.sort_values(keys, kind="stable").reset_index(drop=True)
    right = right.sort_values(keys, kind="stable").reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(left, right, check_dtype=False, check_exact=True)
    except AssertionError as exc:
        raise ValueError(
            "loaded empirical feature rows do not match verified source matrix content"
        ) from exc


def _target_array(targets: pd.DataFrame, column: str, expected: int) -> np.ndarray:
    if column not in targets:
        raise ValueError(f"target builder must return target column {column!r}")
    values = targets[column].to_numpy()
    if len(values) != expected:
        raise ValueError("target row count does not match feature matrix")
    if pd.isna(values).any():
        raise ValueError("target values must not contain missing labels")
    return values


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_experiment_artifacts(
    artifact_dir: str | Path,
    *,
    specification: Mapping[str, Any],
    features: pd.DataFrame,
    target_column: str,
    targets: pd.DataFrame,
    prediction_rows: list[dict[str, Any]],
    fold_results: list[dict[str, Any]],
    mode: str,
    evidence: EligibilityEvidence,
    research_decision: Mapping[str, Any],
) -> dict[str, Any]:
    """Write a complete artifact bundle only after a full gated run succeeds."""
    destination = Path(artifact_dir).expanduser().resolve()
    if destination.exists():
        raise FileExistsError(
            f"refusing to overwrite experiment artifacts: {destination}"
        )
    parent = destination.parent
    parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=f".{destination.name}.", dir=parent))
    try:
        prediction_path = temp / "predictions.csv"
        pd.DataFrame(prediction_rows).to_csv(prediction_path, index=False)
        timing_columns = [
            specification["temporal_columns"][name]
            for name in (
                "prediction_cutoff",
                "target_interval_start",
                "target_realization",
                "label_available_at",
            )
        ]
        target_path = temp / "targets.csv"
        export_columns = [*timing_columns, target_column]
        origin_close_column = specification["target"].get("origin_close_column")
        if origin_close_column and origin_close_column in targets.columns:
            export_columns.append(origin_close_column)
        target_export = targets[export_columns].copy()
        target_export.insert(
            0, "row_position", np.arange(len(target_export), dtype=np.int64)
        )
        target_export.to_csv(target_path, index=False)
        source_artifacts: dict[str, str] = {}
        verification = features.attrs.get("verification")
        if mode == "empirical":
            if not isinstance(verification, Mapping):
                raise ValueError(
                    "empirical feature matrix must provide verified source manifest evidence"
                )
            source_artifacts["manifest_sha256"] = str(verification["manifest_sha256"])
            source_key = str(specification["dataset_id"]).rsplit(".", 1)[-1]
            source_artifacts["matrix_sha256"] = str(
                verification["matrix_sha256"][source_key]
            )
        code_paths = [
            Path(__file__),
            Path(__file__).with_name("splits.py"),
            Path(__file__).with_name("models.py"),
            Path(__file__).with_name("preprocessing.py"),
            Path(__file__).with_name("eligibility.py"),
            Path(__file__).with_name("evaluation.py"),
            Path(__file__).with_name("research_modes.py"),
            Path(__file__).with_name("matrix.py"),
            Path(__file__).with_name("specification.py"),
            Path(__file__).with_name("validation.py"),
            Path(__file__).resolve().parents[1] / "matrix_builder.py",
        ]
        code_hashes = {
            str(path.relative_to(Path(__file__).resolve().parents[5])): _sha256(path)
            for path in code_paths
        }
        try:
            revision = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=Path(__file__).resolve().parents[5],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            revision = None
        prediction_sha = _sha256(prediction_path)
        manifest = {
            "schema_version": 1,
            "experiment_id": specification["experiment_id"],
            "status": (
                "SOFTWARE_TEST_ONLY"
                if mode == "software_test"
                else "RETROSPECTIVE_EXPLORATORY_EXECUTION_COMPLETED"
                if specification["research_mode"].get("mode")
                == "RETROSPECTIVE_EXPLORATORY"
                else "EMPIRICAL_EVALUATION_COMPLETED"
            ),
            "research_audit_status": "PENDING_INDEPENDENT_AUDIT"
            if mode == "empirical"
            else "NOT_APPLICABLE",
            "model_validated": False,
            "generated_at_utc": datetime.now(timezone.utc)
            .isoformat(timespec="seconds")
            .replace("+00:00", "Z"),
            "mode": mode,
            "research_mode": specification["research_mode"].get("mode"),
            "research_mode_decision": dict(research_decision),
            "output_claim_level": specification["research_mode"].get(
                "output_claim_level"
            ),
            "source_classification": "SOFTWARE_TEST_ONLY"
            if mode == "software_test"
            else "AUTHORIZED_INTERNAL_WAREHOUSE",
            "dataset_id": specification["dataset_id"],
            "instrument_id": specification["instrument_id"],
            "source_snapshot_id": specification["source_snapshot_id"],
            "source_artifact_hashes": source_artifacts,
            "gate_evidence_refs": dict(evidence.evidence_refs),
            "gate_evidence_sha256": dict(evidence.evidence_hashes),
            "gate_evidence_records": {
                key: dict(value) for key, value in evidence.evidence_records.items()
            },
            "config_fingerprint_sha256": hashlib.sha256(
                json.dumps(
                    specification,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                ).encode()
            ).hexdigest(),
            "evaluation_design_sha256": _evaluation_design_sha256(specification),
            "specification": dict(specification),
            "target_protocol_id": specification["target"].get("protocol_id"),
            "target_column": target_column,
            "origin_close_column": specification["target"].get("origin_close_column"),
            "price_metrics": specification["target"].get("price_metrics", []),
            "target_row_count": len(targets),
            "target_timing_columns": timing_columns,
            "target_artifact": {
                "path": "targets.csv",
                "sha256": _sha256(target_path),
                "rows": len(targets),
                "classification": "SOFTWARE_TEST_ONLY"
                if mode == "software_test"
                else "AUTHORIZED_INTERNAL_WAREHOUSE",
            },
            "test_exposure_status": specification["split"]["test_exposure_status"],
            "folds": fold_results,
            "code_revision": revision,
            "code_sha256": code_hashes,
            "library_versions": {
                "python": __import__("platform").python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
            },
            "outputs": {
                "predictions.csv": {
                    "sha256": prediction_sha,
                    "rows": len(prediction_rows),
                },
                "targets.csv": {"sha256": _sha256(target_path), "rows": len(targets)},
            },
            "limitations": [
                "A completed software pipeline run is not predictive validation.",
                "Independent research audit is pending; this artifact does not establish MODEL_VALIDATED.",
                *research_decision.get("limitations", []),
            ],
        }
        manifest_path = temp / "experiment_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        # A same-filesystem rename publishes only the complete bundle.
        temp.rename(destination)
    except Exception:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    final_manifest = destination / "experiment_manifest.json"
    return {
        "artifact_dir": str(destination),
        "manifest_path": str(final_manifest),
        "manifest_sha256": _sha256(final_manifest),
        "predictions_path": str(destination / "predictions.csv"),
        "predictions_sha256": _sha256(destination / "predictions.csv"),
    }


def run_experiment(
    specification: Mapping[str, Any],
    evidence: EligibilityEvidence,
    *,
    mode: str = "dry_run",
    artifact_dir: str | Path | None = None,
    load_features: FeatureLoader | None = None,
    build_targets: TargetBuilder | None = None,
    model_adapter: Any | None = None,
    preprocessor: Any | None = None,
) -> dict[str, Any]:
    """Inspect eligibility by default; execute only gated empirical requests.

    ``software_test`` is isolated fixture execution and every result carries
    ``SOFTWARE_TEST_ONLY``. It cannot be labeled empirical. Empirical suppliers
    are invoked only after all G1–G7 gates pass and each gate has an evidence
    reference.
    """
    validate_runner_specification(specification)
    if evidence.dataset_id != specification["dataset_id"]:
        raise ValueError("eligibility evidence dataset_id does not match request")
    if mode not in {"dry_run", "empirical", "software_test"}:
        raise ValueError("mode must be dry_run, empirical, or software_test")
    if (
        mode == "software_test"
        and specification["research_mode"].get("mode") != "SOFTWARE_TEST_ONLY"
    ):
        raise ValueError("software_test mode requires research_mode=SOFTWARE_TEST_ONLY")
    research_decision = _evaluate_spec_research_mode(specification)
    if mode != "software_test":
        contract = specification["research_mode"]
        allowed_operations = {
            "model_execution",
            "exploratory_ml",
            "model_training",
            "model_evaluation",
            "historical_backtest",
            "prospective_validation",
        }
        allowed_claims = {
            "EXPLORATORY_MODEL_RESULT",
            "HISTORICAL_PIT_VALID_RESULT",
            "PROSPECTIVE_VALIDATED_RESULT",
        }
        if (
            contract.get("intended_operation") not in allowed_operations
            or contract.get("output_claim_level") not in allowed_claims
        ):
            research_decision = {
                "status": "RESEARCH_MODE_MISMATCH",
                "eligible": False,
                "mode": contract.get("mode"),
                "dataset_id": specification["dataset_id"],
                "reasons": [
                    "The Phase 72 model runner requires a model operation and an exploratory-model or stronger claim."
                ],
            }
    if mode == "dry_run":
        exploratory = (
            specification["research_mode"].get("mode") == "RETROSPECTIVE_EXPLORATORY"
        )
        eligibility = (
            _exploratory_gate_report(evidence)
            if exploratory
            else _gate_report(evidence)
        )
        # A dry-run is a readiness report, so caller-supplied eligibility labels
        # are insufficient. Check the same reviewer-bound records, hashes, and
        # frozen target protocol required by empirical execution, while keeping
        # all data and target suppliers untouched.
        missing_refs = _missing_gate_refs(eligibility, evidence)
        missing_records = _missing_gate_records(
            specification, evidence, exploratory=exploratory
        )
        missing_records.extend(
            _missing_research_authorization_records(
                specification, evidence, research_decision
            )
        )
        missing_refs.extend(f"record:{gate}" for gate in missing_records)
        missing_refs.extend(_protocol_evidence_errors(specification))
        if not research_decision.get("eligible"):
            missing_refs.extend(
                f"research_mode:{reason}"
                for reason in research_decision.get("reasons", [])
            )
        declared_exposure = specification["split"]["test_exposure_status"]
        protocol_exposure = (
            specification["research_mode"]
            .get("evaluation_protocol", {})
            .get("evaluation_interval_integrity")
        )
        if exploratory and protocol_exposure != declared_exposure:
            missing_refs.append(
                "research_mode:evaluation_exposure_does_not_match_split"
            )
        if not exploratory and declared_exposure != "VERIFIED_UNEXPOSED":
            missing_refs.append("test_exposure_status:VERIFIED_UNEXPOSED")
        readiness_ok = (
            eligibility["status"] == "ELIGIBLE"
            and research_decision.get("eligible") is True
            and not missing_refs
        )
        return {
            "status": "EMPIRICAL_EXECUTION_ELIGIBLE"
            if readiness_ok
            else "EMPIRICAL_EXECUTION_BLOCKED",
            "pipeline_status": "PIPELINE_IMPLEMENTED",
            "mode": "dry_run",
            "experiment_id": specification["experiment_id"],
            "eligibility": eligibility,
            "research_mode": specification["research_mode"].get("mode"),
            "research_mode_decision": research_decision,
            "missing_evidence_refs": sorted(set(missing_refs)),
            "output_claim_level": specification["research_mode"].get(
                "output_claim_level"
            ),
            "target_construction_performed": False,
            "model_fit_performed": False,
            "data_supplier_invoked": False,
            "research_audit_status": "NOT_APPLICABLE",
        }
    if (
        mode == "software_test"
        and specification.get("source_classification") != "SOFTWARE_TEST_ONLY"
    ):
        raise ValueError(
            "software_test mode requires source_classification=SOFTWARE_TEST_ONLY"
        )
    if mode == "software_test" and not (
        str(specification["dataset_id"]).startswith("software_test.")
        and str(specification["instrument_id"]).startswith("SYNTHETIC_")
        and str(specification["source_id"]).startswith("synthetic-")
        and str(specification["source_snapshot_id"]).startswith("synthetic-")
    ):
        raise ValueError(
            "software_test requires a reserved synthetic dataset, instrument, source, and snapshot identity"
        )
    bundle_verification = None
    if mode == "empirical":
        exploratory = (
            specification["research_mode"].get("mode") == "RETROSPECTIVE_EXPLORATORY"
        )
        eligibility = (
            _exploratory_gate_report(evidence)
            if exploratory
            else _gate_report(evidence)
        )
        missing_refs = _missing_gate_refs(eligibility, evidence)
        missing_records = _missing_gate_records(
            specification, evidence, exploratory=exploratory
        )
        missing_records.extend(
            _missing_research_authorization_records(
                specification, evidence, research_decision
            )
        )
        missing_refs.extend(f"record:{gate}" for gate in missing_records)
        missing_refs.extend(_protocol_evidence_errors(specification))
        if not research_decision.get("eligible"):
            missing_refs.extend(
                f"research_mode:{reason}"
                for reason in research_decision.get("reasons", [])
            )
        declared_exposure = specification["split"]["test_exposure_status"]
        protocol_exposure = (
            specification["research_mode"]
            .get("evaluation_protocol", {})
            .get("evaluation_interval_integrity")
        )
        exposure_mismatch = exploratory and protocol_exposure != declared_exposure
        if (
            not research_decision.get("eligible")
            or eligibility["status"] != "ELIGIBLE"
            or missing_refs
            or (not exploratory and declared_exposure != "VERIFIED_UNEXPOSED")
            or exposure_mismatch
        ):
            if not exploratory and declared_exposure != "VERIFIED_UNEXPOSED":
                missing_refs.append("test_exposure_status:VERIFIED_UNEXPOSED")
            if exposure_mismatch:
                missing_refs.append(
                    "research_mode:evaluation_exposure_does_not_match_split"
                )
            return {
                "status": "EMPIRICAL_EXECUTION_BLOCKED",
                "pipeline_status": "PIPELINE_IMPLEMENTED",
                "mode": "empirical",
                "experiment_id": specification["experiment_id"],
                "eligibility": eligibility,
                "research_mode_decision": research_decision,
                "missing_evidence_refs": missing_refs,
                "target_construction_performed": False,
                "model_fit_performed": False,
                "data_supplier_invoked": False,
                "research_audit_status": "NOT_APPLICABLE",
            }
        if artifact_dir is None:
            raise ValueError(
                "empirical execution requires an artifact_dir for reproducible evidence"
            )
        if Path(artifact_dir).expanduser().exists():
            raise FileExistsError(
                f"refusing to overwrite experiment artifacts: {artifact_dir}"
            )
        # Source manifest and matrix hashes are independently checked before
        # loading rows or allowing a target-builder callback.
        bundle_verification = _verify_empirical_source_bundle(specification, evidence)
    elif (
        mode == "software_test"
        and artifact_dir is not None
        and Path(artifact_dir).expanduser().exists()
    ):
        raise FileExistsError(
            f"refusing to overwrite experiment artifacts: {artifact_dir}"
        )
    if mode == "software_test":
        if load_features is not None or build_targets is not None:
            raise ValueError(
                "software_test does not accept caller-provided data suppliers; inputs are generated internally"
            )
        fixture_features, fixture_targets = _synthetic_software_test_inputs(
            specification
        )

        def load_features(_spec: Any) -> pd.DataFrame:
            return fixture_features.copy()

        def build_targets(_features: pd.DataFrame, _spec: Any) -> pd.DataFrame:
            return fixture_targets.copy()
    elif load_features is None or build_targets is None:
        raise ValueError(
            "execution requires explicit lazy feature and target suppliers"
        )

    # Nothing above this point reads a matrix or constructs target labels.
    features = load_features(specification)
    if not isinstance(features, pd.DataFrame) or features.empty:
        raise ValueError("feature supplier must return a nonempty DataFrame")
    if (
        mode == "software_test"
        and features.attrs.get("source_classification") != "SOFTWARE_TEST_ONLY"
    ):
        raise ValueError(
            "software_test features must carry SOFTWARE_TEST_ONLY source classification"
        )
    validate_snapshot_scope(
        features,
        dataset_id=str(specification["dataset_id"]),
        instrument_id=str(specification["instrument_id"]),
        snapshot_id=str(specification["source_snapshot_id"]),
    )
    if features.attrs.get("database_snapshot_id") not in {
        None,
        specification["source_snapshot_id"],
    }:
        raise ValueError("feature matrix attrs identify an unexpected source snapshot")
    if mode == "empirical":
        validate_empirical_matrix_verification(
            features, specification, bundle_verification
        )
        validate_empirical_matrix_content(features, specification)
        for feature_id in specification["feature_ids"]:
            if feature_id not in features.columns:
                versioned = [
                    column
                    for column in features.columns
                    if column.startswith(f"{feature_id}@")
                ]
                if len(versioned) == 1:
                    features = features.rename(columns={versioned[0]: feature_id})
    columns = TemporalColumns(**specification["temporal_columns"])
    features = validate_feature_timing(features, columns)
    # Require source chronology and sort before any target/split operation.
    features = features.sort_values(
        [columns.prediction_cutoff], kind="stable"
    ).reset_index(drop=True)
    if features[columns.prediction_cutoff].duplicated().any():
        raise ValueError("prediction cutoff timestamps must be unique")
    feature_ids = list(specification["feature_ids"])
    absent = set(feature_ids) - set(features.columns)
    if absent:
        raise ValueError(
            f"feature matrix is missing configured features: {sorted(absent)}"
        )
    if (
        mode == "empirical"
        and specification["research_mode"].get("mode") != "RETROSPECTIVE_EXPLORATORY"
        and not _verify_actual_test_interval(specification, evidence, features)
    ):
        return {
            "status": "EMPIRICAL_EXECUTION_BLOCKED",
            "pipeline_status": "PIPELINE_IMPLEMENTED",
            "mode": "empirical",
            "experiment_id": specification["experiment_id"],
            "eligibility": _gate_report(evidence),
            "research_mode_decision": research_decision,
            "missing_evidence_refs": ["G6_actual_final_test_interval_attestation"],
            "target_construction_performed": False,
            "model_fit_performed": False,
            "data_supplier_invoked": True,
            "research_audit_status": "NOT_APPLICABLE",
        }

    # Validate model and metric capability before the target callback can
    # construct labels. Construction is allowed only after this contract check.
    target_type = str(specification["target"]["target_type"])
    if model_adapter is None:
        from quant.eda.features.benchmark.models import build_model_adapter

        model_adapter = build_model_adapter(
            specification["model"]["adapter_id"],
            **dict(specification["model"].get("config", {})),
        )
    if preprocessor is None:
        from quant.eda.features.benchmark.preprocessing import TrainOnlyPreprocessor

        preprocessor = TrainOnlyPreprocessor(
            **dict(specification.get("preprocessing", {}))
        )
    adapter_id = str(specification["model"]["adapter_id"])
    requested_metrics = specification["target"].get(
        "metrics",
        ["mae", "rmse"]
        if target_type != "classification"
        else ["accuracy", "balanced_accuracy"],
    )
    if not isinstance(getattr(model_adapter, "target_types", None), (set, frozenset)):
        raise ValueError("model adapter must declare compatible target_types")
    if target_type not in model_adapter.target_types:
        raise ValueError(
            f"model adapter {adapter_id} is incompatible with {target_type}"
        )
    validate_metrics(
        target_type,
        requested_metrics,
        supports_probabilities=callable(getattr(model_adapter, "predict_proba", None)),
    )

    targets = build_targets(features.copy(), specification)
    if not isinstance(targets, pd.DataFrame) or len(targets) != len(features):
        raise ValueError("target supplier must return a row-aligned DataFrame")
    if not targets.index.equals(features.index):
        raise ValueError("target rows must preserve feature-matrix index alignment")
    cutoff_column = columns.prediction_cutoff
    if cutoff_column not in targets:
        raise ValueError(
            "target supplier must return explicit prediction cutoff timestamps"
        )
    target_cutoffs = pd.to_datetime(targets[cutoff_column], utc=True, errors="raise")
    feature_cutoffs = pd.to_datetime(features[cutoff_column], utc=True, errors="raise")
    if not pd.DatetimeIndex(target_cutoffs).equals(pd.DatetimeIndex(feature_cutoffs)):
        raise ValueError(
            "target supplier prediction cutoffs do not align with feature rows"
        )
    targets = validate_target_timing(targets, columns)
    if (
        mode == "software_test"
        and targets.attrs.get("source_classification") != "SOFTWARE_TEST_ONLY"
    ):
        raise ValueError(
            "software_test targets must carry SOFTWARE_TEST_ONLY source classification"
        )
    target_column = str(specification["target"].get("target_column", "target"))
    y = _target_array(targets, target_column, len(features))
    origin_close_column = specification["target"].get("origin_close_column")
    origin_closes = None
    if origin_close_column is not None:
        if origin_close_column not in targets:
            raise ValueError(
                f"target supplier must return origin close column {origin_close_column!r}"
            )
        try:
            origin_closes = pd.to_numeric(
                targets[origin_close_column], errors="raise"
            ).to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("origin closes must be numeric") from exc
        if (not np.isfinite(origin_closes).all()) or (origin_closes <= 0).any():
            raise ValueError("origin closes must be finite and strictly positive")
    requested_price_metrics = list(specification["target"].get("price_metrics", []))
    # Target timing stays explicit. No observation timestamp is substituted.
    split_config = specification["split"]
    split_design = train_validation_test_splits(
        features[columns.prediction_cutoff],
        targets[columns.label_available_at],
        n_validation_splits=split_config["n_splits"],
        min_train_size=split_config["min_train_size"],
        test_size=split_config["test_size"],
        embargo_observations=split_config.get("embargo_observations", 0),
        test_exposure_status=split_config["test_exposure_status"],
    )
    results = []

    prediction_rows: list[dict[str, Any]] = []
    all_folds = [("VALIDATION", fold) for fold in split_design.validation_folds]
    all_folds.append(("FINAL_TEST", split_design.final_test_fold))
    for partition, fold in all_folds:
        train_ids = list(fold.train_indices)
        eval_ids = list(fold.validation_indices)
        assert_no_train_evaluation_label_overlap(
            train_ids,
            eval_ids,
            targets[columns.target_interval_start],
            targets[columns.target_realization],
        )
        x_train = features.iloc[train_ids][feature_ids]
        x_eval = features.iloc[eval_ids][feature_ids]
        y_train, y_eval = y[train_ids], y[eval_ids]
        # Every fold gets fresh state. Persistence consumes its raw lagged
        # target feature so scaling cannot change the baseline's semantics.
        adapter = deepcopy(model_adapter)
        fold_preprocessor = deepcopy(preprocessor)
        if adapter_id == "persistence":
            transformed_train, transformed_eval = x_train, x_eval
            preprocessor_config = {
                "imputation": "none",
                "scaling": "none",
                "fit_scope": "not_required_for_passthrough_baseline",
            }
        else:
            transformed_train = fold_preprocessor.fit_transform(x_train)
            transformed_eval = fold_preprocessor.transform(x_eval)
            preprocessor_config = fold_preprocessor.get_config()
        adapter.fit(transformed_train, y_train, target_type=target_type)
        predictions = np.asarray(adapter.predict(transformed_eval))
        probabilities = None
        classes = None
        if target_type == "classification" and hasattr(adapter, "predict_proba"):
            probabilities = np.asarray(adapter.predict_proba(transformed_eval))
            getter = getattr(adapter, "get_classes", None)
            classes = np.asarray(
                getter() if callable(getter) else getattr(adapter, "classes_", [])
            )
        metrics = compute_metrics(
            y_eval,
            predictions,
            target_type,
            probabilities=probabilities,
            classes=classes,
            requested=requested_metrics,
        )
        if target_type == "continuous":
            metrics.update(compute_return_diagnostics(y_eval, predictions))
            return_mae = float(np.mean(np.abs(predictions - y_eval)))
            return_rmse = float(np.sqrt(np.mean((predictions - y_eval) ** 2)))
            baseline_return_mae = float(np.mean(np.abs(y_eval)))
            metrics["return_mae"] = return_mae
            metrics["return_rmse"] = return_rmse
            metrics["zero_return_baseline_mae"] = baseline_return_mae
            metrics["return_mae_relative_improvement_vs_zero_return"] = (
                compute_baseline_relative_improvement(baseline_return_mae, return_mae)
                if baseline_return_mae > 0
                else None
            )
        origin_close_eval = None
        actual_prices = predicted_prices = None
        if origin_closes is not None:
            origin_close_eval = origin_closes[eval_ids]
            actual_prices = reconstruct_price_levels(origin_close_eval, y_eval)
            predicted_prices = reconstruct_price_levels(origin_close_eval, predictions)
            if requested_price_metrics:
                metrics.update(
                    compute_price_metrics(
                        origin_close_eval,
                        y_eval,
                        predictions,
                        requested=requested_price_metrics,
                    )
                )
                if target_type == "continuous":
                    baseline_price_mae = float(
                        np.mean(np.abs(origin_close_eval - actual_prices))
                    )
                    metrics["zero_return_baseline_price_mae"] = baseline_price_mae
                    metrics["price_mae_relative_improvement_vs_zero_return"] = (
                        compute_baseline_relative_improvement(
                            baseline_price_mae, float(metrics["price_mae"])
                        )
                        if baseline_price_mae > 0
                        else None
                    )
        fold_result = {
            "fold": fold.fold,
            "partition": partition,
            "train_rows": len(train_ids),
            "evaluation_rows": len(eval_ids),
            "train_decision_start": features.iloc[train_ids[0]][
                columns.prediction_cutoff
            ].isoformat(),
            "train_decision_end": features.iloc[train_ids[-1]][
                columns.prediction_cutoff
            ].isoformat(),
            "evaluation_decision_start": features.iloc[eval_ids[0]][
                columns.prediction_cutoff
            ].isoformat(),
            "evaluation_decision_end": features.iloc[eval_ids[-1]][
                columns.prediction_cutoff
            ].isoformat(),
            "purged_rows": list(fold.purged_indices),
            "embargoed_rows": list(fold.embargoed_indices),
            "metrics": metrics,
            "model_config": adapter.get_config(),
            "preprocessing_config": preprocessor_config,
            "evaluation_status": (
                "SOFTWARE_TEST_ONLY"
                if mode == "software_test"
                else "RETROSPECTIVE_EXPLORATORY"
                if specification["research_mode"].get("mode")
                == "RETROSPECTIVE_EXPLORATORY"
                else "EMPIRICAL_EVALUATION_COMPLETED"
            ),
        }
        results.append(fold_result)
        for local_position, row_index in enumerate(eval_ids):
            prediction_row = {
                "partition": partition,
                "fold": fold.fold,
                "row_position": row_index,
                "prediction_cutoff": features.iloc[row_index][
                    columns.prediction_cutoff
                ].isoformat(),
                "target_interval_start": targets.iloc[row_index][
                    columns.target_interval_start
                ].isoformat(),
                "target_realization_time": targets.iloc[row_index][
                    columns.target_realization
                ].isoformat(),
                "label_available_at": targets.iloc[row_index][
                    columns.label_available_at
                ].isoformat(),
                "y_true": y_eval[local_position].item()
                if hasattr(y_eval[local_position], "item")
                else y_eval[local_position],
                "y_pred": predictions[local_position].item()
                if hasattr(predictions[local_position], "item")
                else predictions[local_position],
                "y_pred_proba": (
                    json.dumps(probabilities[local_position].tolist())
                    if probabilities is not None
                    else None
                ),
            }
            if origin_close_eval is not None:
                prediction_row["origin_close"] = float(
                    origin_close_eval[local_position]
                )
                prediction_row["price_actual"] = float(actual_prices[local_position])
                prediction_row["price_predicted"] = float(
                    predicted_prices[local_position]
                )
            prediction_rows.append(prediction_row)
    result = {
        "status": (
            "SOFTWARE_TEST_ONLY"
            if mode == "software_test"
            else "RETROSPECTIVE_EXPLORATORY_EXECUTION_COMPLETED"
            if specification["research_mode"].get("mode") == "RETROSPECTIVE_EXPLORATORY"
            else "EMPIRICAL_EVALUATION_COMPLETED"
        ),
        "pipeline_status": "PIPELINE_IMPLEMENTED",
        "mode": mode,
        "experiment_id": specification["experiment_id"],
        "dataset_id": specification["dataset_id"],
        "instrument_id": specification["instrument_id"],
        "source_snapshot_id": specification["source_snapshot_id"],
        "feature_ids": list(feature_ids),
        "evaluation_design_sha256": _evaluation_design_sha256(specification),
        "target_protocol_id": specification["target"].get("protocol_id"),
        "research_mode": specification["research_mode"].get("mode"),
        "research_mode_decision": research_decision,
        "output_claim_level": specification["research_mode"].get("output_claim_level"),
        "target_horizon_rows": specification["target"]["horizon_rows"],
        "target_construction_performed": True,
        "model_fit_performed": True,
        "research_audit_status": "PENDING_INDEPENDENT_AUDIT"
        if mode == "empirical"
        else "NOT_APPLICABLE",
        "test_exposure_status": split_design.test_exposure_status,
        "final_test_fold": split_design.final_test_fold.fold,
        "validation_fold_count": len(split_design.validation_folds),
        "model_validated": False,
        "folds": results,
        "fold_stability": {
            metric: {
                "validation_mean": float(np.mean(values)),
                "validation_std": float(np.std(values, ddof=0)),
                "validation_fold_count": len(values),
                "selection_scope": "VALIDATION_ONLY",
            }
            for metric in ("price_mae", "price_rmse", "return_mae", "return_rmse")
            if (
                values := [
                    fold["metrics"][metric]
                    for fold in results
                    if fold["partition"] == "VALIDATION" and metric in fold["metrics"]
                ]
            )
        },
    }
    if artifact_dir is not None:
        result["artifacts"] = _write_experiment_artifacts(
            artifact_dir,
            specification=specification,
            features=features,
            target_column=target_column,
            targets=targets,
            prediction_rows=prediction_rows,
            fold_results=results,
            mode=mode,
            evidence=evidence,
            research_decision=research_decision,
        )
    return result
