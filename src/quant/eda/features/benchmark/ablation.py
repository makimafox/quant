"""Governed feature-family ablations using the benchmark runner.

Development selection is deliberately isolated from outer and final-test
results. Software fixture runs are useful for exercising orchestration only.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quant.eda.features.benchmark.eligibility import EligibilityEvidence
from quant.eda.features.benchmark.runner import (
    _evaluation_design_sha256,
    _missing_gate_records,
    _missing_research_authorization_records,
    _protocol_evidence_errors,
    run_experiment,
)

FAMILIES = ("market", "macro", "cot", "crossasset")
MAX_NEW_CANDIDATES_PER_ITERATION = 3
MAX_ITERATIONS = 3


def build_ablation_plan(
    family_features: Mapping[str, Sequence[str]],
    *,
    iteration: int = 1,
    new_candidates: Sequence[str] = (),
    development_selection: Mapping[str, Any] | None = None,
) -> dict[str, list[str]]:
    """Return fixed family and combination arms, enforcing bounded exploration."""
    if type(iteration) is not int or not 1 <= iteration <= MAX_ITERATIONS:
        raise ValueError("iteration must be between 1 and 3")
    if len(new_candidates) > MAX_NEW_CANDIDATES_PER_ITERATION:
        raise ValueError(
            "at most 3 new feature candidates may be considered per iteration"
        )
    if len(set(new_candidates)) != len(new_candidates):
        raise ValueError("new_candidates must be unique")
    if set(family_features) - set(FAMILIES):
        raise ValueError("unknown feature family")
    groups: dict[str, list[str]] = {}
    for family in FAMILIES:
        items = list(family_features.get(family, ()))
        if len(items) != len(set(items)):
            raise ValueError(f"{family} feature ids must be unique")
        groups[f"{family}_only"] = items
    groups["market_macro"] = groups["market_only"] + groups["macro_only"]
    groups["market_cot"] = groups["market_only"] + groups["cot_only"]
    groups["market_crossasset"] = groups["market_only"] + groups["crossasset_only"]
    groups["full_library"] = [
        item for family in FAMILIES for item in groups[f"{family}_only"]
    ]
    if len(groups["full_library"]) != len(set(groups["full_library"])):
        raise ValueError("feature ids must not occur in multiple families")
    candidates = set(groups["full_library"])
    if set(new_candidates) - candidates:
        raise ValueError("new_candidates must belong to the declared feature families")
    selected: Sequence[str] = ()
    if development_selection is not None:
        if not isinstance(development_selection, Mapping):
            raise ValueError(
                "development_selected must come from a validation-only empirical selection record"
            )
        if (
            development_selection.get("status") != "EMPIRICAL_DEVELOPMENT_SELECTION"
            or development_selection.get("selection_scope") != "VALIDATION_ONLY"
        ):
            raise ValueError(
                "development_selected must come from a validation-only empirical selection record"
            )
        verified_selection = _verify_development_selection_record(development_selection)
        selected = verified_selection["selected_feature_ids"]
    if set(selected) - candidates:
        raise ValueError(
            "development_selected must belong to the declared feature families"
        )
    if len(selected) > 3:
        raise ValueError("development_selected is limited to 3 candidates")
    groups["development_selected"] = list(selected)
    return groups


def select_development_features(
    single_feature_runs: Mapping[str, Mapping[str, Any]],
    *,
    max_features: int = 3,
    metric: str = "price_mae",
) -> dict[str, Any]:
    """Select features from hash-verified runner artifacts' VALIDATION folds.

    The feature IDs map to one-feature runner results. Scores and partition
    labels are loaded from the runner's verified manifest bytes; FINAL_TEST
    metrics are never read by this selector.
    """
    if type(max_features) is not int or not 1 <= max_features <= 3:
        raise ValueError("max_features must be between 1 and 3")
    if not isinstance(metric, str) or not metric:
        raise ValueError("selection metric must be a nonempty string")
    if not single_feature_runs:
        raise ValueError("at least one single-feature runner result is required")
    scores: dict[str, float] = {}
    source_manifests: dict[str, str] = {}
    source_directories: dict[str, str] = {}
    expected_design: str | None = None
    expected_target: str | None = None
    expected_origins: dict[str, Any] | None = None
    for arm_name, result in single_feature_runs.items():
        if not isinstance(arm_name, str) or not arm_name:
            raise ValueError("ablation arm names must be nonempty strings")
        if (
            not isinstance(result, Mapping)
            or not isinstance(result.get("feature_ids"), list)
            or len(result["feature_ids"]) != 1
        ):
            raise ValueError(
                "each selection result must come from a single-feature runner arm"
            )
        feature_id = result["feature_ids"][0]
        if not isinstance(feature_id, str) or not feature_id or feature_id in scores:
            raise ValueError(
                "single-feature runner arms must identify distinct feature IDs"
            )
        if result.get("mode") != "empirical":
            raise ValueError(
                "development feature selection requires empirical runner results; software fixtures are not selectable evidence"
            )
        manifest, signature, predictions = _verified_arm_artifacts(result)
        artifacts = result["artifacts"]
        spec = manifest.get("specification")
        if not isinstance(spec, Mapping) or spec.get("feature_ids") != [feature_id]:
            raise ValueError("runner manifest does not bind the selected feature ID")
        design = manifest.get("evaluation_design_sha256")
        target_hash = signature["target_sha256"]
        if not isinstance(design, str) or len(design) != 64:
            raise ValueError(
                "runner manifest is missing its evaluation design fingerprint"
            )
        if expected_design is not None and design != expected_design:
            raise ValueError(
                "single-feature runs do not share the same evaluation design"
            )
        if expected_target is not None and target_hash != expected_target:
            raise ValueError(
                "single-feature runs do not share identical target artifacts"
            )
        if expected_origins is not None and signature != expected_origins:
            raise ValueError(
                "single-feature runs do not share identical evaluation origins"
            )
        expected_design, expected_target, expected_origins = (
            design,
            target_hash,
            signature,
        )
        folds = manifest.get("folds")
        if not isinstance(folds, list):
            raise ValueError("runner manifest has no fold metrics")
        validation_scores: list[float] = []
        validation_folds = [
            fold
            for fold in folds
            if isinstance(fold, Mapping) and fold.get("partition") == "VALIDATION"
        ]
        if not validation_folds:
            raise ValueError(
                "feature selection requires at least one runner VALIDATION fold"
            )
        if not set(predictions["partition"].astype(str)) <= {
            "VALIDATION",
            "FINAL_TEST",
        }:
            raise ValueError(
                "prediction artifact contains an unknown evaluation partition"
            )
        for fold in folds:
            if not isinstance(fold, Mapping) or fold.get("partition") not in {
                "VALIDATION",
                "FINAL_TEST",
            }:
                raise ValueError("runner manifest has an unknown evaluation partition")
            if fold["partition"] != "VALIDATION":
                continue
            fold_id = int(fold["fold"])
            fold_rows = predictions[
                (predictions["partition"].astype(str) == "VALIDATION")
                & (pd.to_numeric(predictions["fold"], errors="raise") == fold_id)
            ]
            if fold_rows.empty:
                raise ValueError(
                    "validation fold has no corresponding saved predictions"
                )
            score = _prediction_metric(fold_rows, metric)
            recorded_metrics = fold.get("metrics")
            recorded = (
                recorded_metrics.get(metric)
                if isinstance(recorded_metrics, Mapping)
                else None
            )
            if (
                not isinstance(recorded, (int, float))
                or isinstance(recorded, bool)
                or not math.isfinite(float(recorded))
                or not math.isclose(score, float(recorded), rel_tol=1e-9, abs_tol=1e-12)
            ):
                raise ValueError(
                    "validation metric does not match the saved prediction artifact"
                )
            validation_scores.append(score)
        scores[feature_id] = sum(validation_scores) / len(validation_scores)
        source_manifests[feature_id] = str(artifacts["manifest_sha256"])
        source_directories[feature_id] = str(artifacts["artifact_dir"])
    selected = sorted(scores, key=lambda key: (scores[key], key))[:max_features]
    return {
        "status": "EMPIRICAL_DEVELOPMENT_SELECTION",
        "claim_level": "EXPLORATORY_MODEL_SELECTION",
        "selection_scope": "VALIDATION_ONLY",
        "selection_metric": metric,
        "max_features": max_features,
        "selected_feature_ids": selected,
        "mean_validation_score_by_feature": scores,
        "source_manifest_sha256_by_feature": source_manifests,
        "source_artifact_dir_by_feature": source_directories,
    }


def _verify_development_selection_record(
    selection: Mapping[str, Any],
) -> dict[str, Any]:
    """Re-run selection from referenced empirical artifacts before plan use."""
    feature_ids = selection.get("mean_validation_score_by_feature")
    manifest_hashes = selection.get("source_manifest_sha256_by_feature")
    artifact_dirs = selection.get("source_artifact_dir_by_feature")
    if not all(
        isinstance(item, Mapping)
        for item in (feature_ids, manifest_hashes, artifact_dirs)
    ):
        raise ValueError("development selection is missing source-manifest references")
    if (
        not feature_ids
        or set(feature_ids) != set(manifest_hashes)
        or set(feature_ids) != set(artifact_dirs)
    ):
        raise ValueError(
            "development selection source manifests do not cover the scored features"
        )
    runs: dict[str, dict[str, Any]] = {}
    for feature_id, artifact_dir_value in artifact_dirs.items():
        if not isinstance(feature_id, str) or not isinstance(artifact_dir_value, str):
            raise ValueError(
                "development selection source paths and feature IDs must be strings"
            )
        artifact_dir = Path(artifact_dir_value).expanduser().resolve(strict=True)
        manifest_path = artifact_dir / "experiment_manifest.json"
        predictions_path = artifact_dir / "predictions.csv"
        manifest_bytes = manifest_path.read_bytes()
        manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
        if manifest_hash != manifest_hashes[feature_id]:
            raise ValueError("development selection source manifest hash changed")
        manifest = json.loads(manifest_bytes)
        runs[feature_id] = {
            "status": manifest.get("status"),
            "mode": manifest.get("mode"),
            "feature_ids": [feature_id],
            "artifacts": {
                "artifact_dir": str(artifact_dir),
                "manifest_path": str(manifest_path),
                "manifest_sha256": manifest_hash,
                "predictions_path": str(predictions_path),
            },
        }
    verified = select_development_features(
        runs,
        max_features=selection.get("max_features"),
        metric=selection.get("selection_metric"),
    )
    if (
        selection.get("selected_feature_ids") != verified["selected_feature_ids"]
        or selection.get("mean_validation_score_by_feature")
        != verified["mean_validation_score_by_feature"]
        or selection.get("source_manifest_sha256_by_feature")
        != verified["source_manifest_sha256_by_feature"]
    ):
        raise ValueError(
            "development selection record does not match its source artifacts"
        )
    return verified


def run_ablation(
    specification: Mapping[str, Any],
    evidence: EligibilityEvidence,
    *,
    groups: Mapping[str, Sequence[str]],
    mode: str = "dry_run",
    artifact_dir: str | Path | None = None,
    load_features: Callable[[Mapping[str, Any]], pd.DataFrame] | None = None,
    build_targets: Callable[[pd.DataFrame, Mapping[str, Any]], pd.DataFrame]
    | None = None,
    model_adapter: Any | None = None,
) -> dict[str, Any]:
    """Execute each arm with a shared specification and runner chronology."""
    if mode not in {"dry_run", "software_test", "empirical"}:
        raise ValueError("unsupported execution mode")
    if mode == "empirical" and artifact_dir is None:
        raise ValueError(
            "empirical ablation requires an artifact_dir for each matched arm"
        )
    artifact_root = (
        Path(artifact_dir).expanduser().resolve() if artifact_dir is not None else None
    )
    if artifact_root is not None and artifact_root.exists():
        raise FileExistsError(
            f"refusing to overwrite ablation artifacts: {artifact_root}"
        )
    results: dict[str, Any] = {}
    for name, feature_ids in groups.items():
        if len(set(feature_ids)) != len(feature_ids):
            raise ValueError(f"ablation arm {name} requires unique feature ids")
        if not feature_ids:
            results[name] = {
                "status": "UNAVAILABLE_NOT_MEANINGFUL",
                "reason": "No features are registered for this family or combination.",
                "feature_ids": [],
            }
            continue
        spec = deepcopy(dict(specification))
        spec["feature_ids"] = list(feature_ids)
        spec["experiment_id"] = f"{spec['experiment_id']}--{name}"
        results[name] = run_experiment(
            spec,
            evidence,
            mode=mode,
            artifact_dir=(artifact_root / name if artifact_root is not None else None),
            load_features=load_features,
            build_targets=build_targets,
            model_adapter=model_adapter,
        )
    comparison = {"status": "NOT_RUN", "matched_evaluation_origins_verified": False}
    executed = [
        (name, result)
        for name, result in results.items()
        if result.get("status") not in {"UNAVAILABLE_NOT_MEANINGFUL"}
    ]
    if (
        artifact_root is not None
        and len(executed) >= 2
        and all(isinstance(result.get("artifacts"), Mapping) for _, result in executed)
    ):
        try:
            signatures = {
                name: _arm_origin_signature(result) for name, result in executed
            }
            first = next(iter(signatures.values()))
            matched = all(signature == first for signature in signatures.values())
            comparison = {
                "status": "MATCHED" if matched else "MISMATCHED",
                "matched_evaluation_origins_verified": matched,
                "arms": signatures,
            }
        except (OSError, ValueError) as exc:
            matched = False
            comparison = {
                "status": "INVALID_ARTIFACTS",
                "matched_evaluation_origins_verified": False,
                "reason": str(exc),
            }
        if not matched and mode == "empirical":
            for result in results.values():
                if result.get("status") != "UNAVAILABLE_NOT_MEANINGFUL":
                    result["ablation_comparison_status"] = (
                        "BLOCKED_MISMATCHED_ORIGINS_OR_TARGETS"
                    )
    if mode == "empirical":
        status = (
            "EMPIRICAL_ABLATION_COMPLETED"
            if executed
            and all(
                result.get("status") == "RETROSPECTIVE_EXPLORATORY_EXECUTION_COMPLETED"
                for _, result in executed
            )
            and comparison["matched_evaluation_origins_verified"]
            else "EMPIRICAL_ABLATION_BLOCKED"
        )
        claim_level = (
            str(
                specification.get("research_mode", {}).get(
                    "output_claim_level", "EXPLORATORY_MODEL_RESULT"
                )
            )
            if status == "EMPIRICAL_ABLATION_COMPLETED"
            else "NONE"
        )
    elif mode == "software_test":
        status = claim_level = "SOFTWARE_TEST_ONLY"
    else:
        status, claim_level = "PLANNED", "NONE"
    return {
        "status": status,
        "claim_level": claim_level,
        "comparison": comparison,
        "matched_design": {
            key: deepcopy(specification.get(key))
            for key in (
                "dataset_id",
                "instrument_id",
                "source_snapshot_id",
                "target",
                "temporal_columns",
                "split",
                "model",
                "preprocessing",
            )
        },
        "arms": results,
    }


def _arm_origin_signature(result: Mapping[str, Any]) -> dict[str, Any]:
    """Verify saved arm bytes and hash only row/target identity, not predictions."""
    _, signature, _ = _verified_arm_artifacts(result)
    return signature


def _verified_arm_artifacts(
    result: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame]:
    artifacts = result.get("artifacts")
    if not isinstance(artifacts, Mapping):
        raise ValueError("ablation arm is missing reproducible artifacts")
    manifest_path = Path(str(artifacts.get("manifest_path", "")))
    predictions_path = Path(str(artifacts.get("predictions_path", "")))
    try:
        manifest_bytes = manifest_path.read_bytes()
        predictions = pd.read_csv(predictions_path)
        manifest = json.loads(manifest_bytes)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("ablation arm artifacts are missing or invalid") from exc
    if hashlib.sha256(manifest_bytes).hexdigest() != artifacts.get("manifest_sha256"):
        raise ValueError("ablation arm manifest hash mismatch")
    artifact_root = Path(str(artifacts.get("artifact_dir", ""))).resolve(strict=True)
    resolved_manifest = manifest_path.resolve(strict=True)
    resolved_predictions = predictions_path.resolve(strict=True)
    if (
        resolved_manifest != artifact_root / "experiment_manifest.json"
        or resolved_predictions != artifact_root / "predictions.csv"
    ):
        raise ValueError(
            "ablation artifacts must be the runner's canonical files inside the arm directory"
        )
    if result.get("status") != manifest.get("status"):
        raise ValueError("ablation arm status does not match its saved manifest")
    mode = manifest.get("mode")
    run_status = manifest.get("status")
    research_mode = manifest.get("research_mode")
    if mode not in {"empirical", "software_test"}:
        raise ValueError(
            "ablation manifest was not produced by an executable runner mode"
        )
    if mode == "empirical" and (
        run_status
        not in {
            "RETROSPECTIVE_EXPLORATORY_EXECUTION_COMPLETED",
            "EMPIRICAL_EVALUATION_COMPLETED",
        }
        or research_mode not in {"RETROSPECTIVE_EXPLORATORY", "HISTORICAL_PIT_VALID"}
        or manifest.get("source_classification") != "AUTHORIZED_INTERNAL_WAREHOUSE"
    ):
        raise ValueError(
            "empirical ablation arm lacks a completed authorized runner status"
        )
    if mode == "software_test" and run_status != "SOFTWARE_TEST_ONLY":
        raise ValueError("software test arm has an invalid runner status")
    manifest_spec = manifest.get("specification")
    if not isinstance(manifest_spec, Mapping) or manifest.get(
        "evaluation_design_sha256"
    ) != _evaluation_design_sha256(manifest_spec):
        raise ValueError(
            "ablation manifest evaluation design fingerprint does not match its specification"
        )
    if mode == "empirical":
        decision = manifest.get("research_mode_decision")
        records = manifest.get("gate_evidence_records")
        refs = manifest.get("gate_evidence_refs")
        hashes = manifest.get("gate_evidence_sha256")
        contract = (
            manifest_spec.get("research_mode")
            if isinstance(manifest_spec, Mapping)
            else None
        )
        authorization_evidence = (
            contract.get("authorization_evidence")
            if isinstance(contract, Mapping)
            else None
        )
        required_operations = (
            "target_generation",
            "model_training",
            "model_evaluation",
        )
        if (
            not isinstance(decision, Mapping)
            or decision.get("eligible") is not True
            or not isinstance(records, Mapping)
            or not isinstance(refs, Mapping)
            or not isinstance(hashes, Mapping)
            or any(
                not isinstance(records.get(f"G4_operation_{operation}"), Mapping)
                for operation in required_operations
            )
            or not isinstance(authorization_evidence, Mapping)
            or any(
                authorization_evidence.get(operation) != "AUTHORIZED"
                for operation in required_operations
            )
        ):
            raise ValueError(
                "empirical ablation arm manifest is missing required operation authorization evidence"
            )
        evidence = EligibilityEvidence(
            dataset_id=str(manifest.get("dataset_id")),
            evidence_refs=refs,
            evidence_hashes=hashes,
            evidence_records=records,
        )
        exploratory = research_mode == "RETROSPECTIVE_EXPLORATORY"
        missing_records = _missing_gate_records(
            manifest_spec, evidence, exploratory=exploratory
        )
        missing_records.extend(
            _missing_research_authorization_records(manifest_spec, evidence, decision)
        )
        missing_records.extend(_protocol_evidence_errors(manifest_spec))
        if missing_records:
            raise ValueError(
                "empirical ablation manifest evidence no longer verifies: "
                + ", ".join(sorted(set(missing_records)))
            )
    code_hashes = manifest.get("code_sha256")
    runner_path = Path(__file__).with_name("runner.py")
    if (
        not isinstance(code_hashes, Mapping)
        or code_hashes.get(
            str(runner_path.resolve().relative_to(Path(__file__).resolve().parents[5]))
        )
        != hashlib.sha256(runner_path.read_bytes()).hexdigest()
    ):
        raise ValueError(
            "ablation manifest does not bind to the current benchmark runner code"
        )
    output_manifest = manifest.get("outputs")
    prediction_output = (
        output_manifest.get("predictions.csv")
        if isinstance(output_manifest, Mapping)
        else None
    )
    if not isinstance(prediction_output, Mapping) or hashlib.sha256(
        predictions_path.read_bytes()
    ).hexdigest() != prediction_output.get("sha256"):
        raise ValueError("ablation prediction artifact hash mismatch")
    required = [
        "partition",
        "fold",
        "row_position",
        "prediction_cutoff",
        "target_interval_start",
        "target_realization_time",
        "label_available_at",
        "y_true",
    ]
    if set(required) - set(predictions.columns):
        raise ValueError(
            "ablation prediction artifact is missing origin identity columns"
        )
    identity = (
        predictions[required]
        .sort_values(["partition", "fold", "row_position"], kind="stable")
        .to_dict(orient="records")
    )
    target = manifest.get("target_artifact")
    target_hash = target.get("sha256") if isinstance(target, Mapping) else None
    if not isinstance(target_hash, str) or len(target_hash) != 64:
        raise ValueError("ablation manifest is missing a target artifact hash")
    target_path = (artifact_root / str(target.get("path", ""))).resolve()
    if not target_path.is_relative_to(artifact_root):
        raise ValueError(
            "ablation target artifact must remain inside its arm directory"
        )
    try:
        actual_target_hash = hashlib.sha256(target_path.read_bytes()).hexdigest()
    except OSError as exc:
        raise ValueError("ablation target artifact is missing") from exc
    if actual_target_hash != target_hash:
        raise ValueError("ablation target artifact hash mismatch")
    identity_bytes = json.dumps(
        identity, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    scope = {
        key: manifest.get(key)
        for key in ("dataset_id", "instrument_id", "source_snapshot_id")
    }
    if any(not isinstance(value, str) or not value for value in scope.values()):
        raise ValueError(
            "ablation manifest is missing dataset, instrument, or snapshot identity"
        )
    return (
        manifest,
        {
            **scope,
            "target_sha256": target_hash,
            "prediction_origin_sha256": hashlib.sha256(identity_bytes).hexdigest(),
            "origin_count": len(identity),
        },
        predictions,
    )


def _prediction_metric(predictions: pd.DataFrame, metric: str) -> float:
    """Recompute a supported score from prediction rows in one validation fold."""
    if metric in {"price_mae", "price_rmse"}:
        actual_column, predicted_column = "price_actual", "price_predicted"
    elif metric in {
        "mae",
        "rmse",
        "return_mae",
        "return_rmse",
        "directional_accuracy",
        "forecast_bias",
    }:
        actual_column, predicted_column = "y_true", "y_pred"
    else:
        raise ValueError(f"unsupported development selection metric: {metric}")
    if {actual_column, predicted_column} - set(predictions.columns):
        raise ValueError(
            f"prediction artifact is missing columns for metric {metric!r}"
        )
    actual = pd.to_numeric(predictions[actual_column], errors="raise").to_numpy(
        dtype=float
    )
    predicted = pd.to_numeric(predictions[predicted_column], errors="raise").to_numpy(
        dtype=float
    )
    if (
        not len(actual)
        or not np.isfinite(actual).all()
        or not np.isfinite(predicted).all()
    ):
        raise ValueError("development prediction rows must be nonempty and finite")
    errors = predicted - actual
    if metric in {"mae", "return_mae", "price_mae"}:
        return float(np.mean(np.abs(errors)))
    if metric in {"rmse", "return_rmse", "price_rmse"}:
        return float(np.sqrt(np.mean(errors**2)))
    if metric == "directional_accuracy":
        return float(np.mean(np.sign(predicted) == np.sign(actual)))
    return float(np.mean(errors))
