"""Independent audit helpers for Phase 79 software-only experiment artifacts.

The auditor consumes serialized artifacts and recomputes critical properties
with small, explicit oracle calculations. It does not load observations from
the warehouse or make eligibility decisions itself.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np


REQUIRED_MODELS = {"training_mean", "persistence", "ewma_volatility", "ridge"}
REQUIRED_HORIZONS = {1, 5, 20}


def _finite_list(values: Any, label: str) -> np.ndarray:
    result = np.asarray(values, dtype=float)
    if result.ndim != 1 or not len(result) or not np.isfinite(result).all():
        raise ValueError(f"{label} must be a nonempty finite vector")
    return result


def _check(checks: dict[str, dict[str, Any]], name: str, passed: bool, detail: str) -> None:
    checks[name] = {"status": "PASS" if passed else "FAIL", "detail": detail}


def audit_phase79(repo_root: str | Path, artifacts: Mapping[str, Any]) -> dict[str, Any]:
    """Audit Phase79 artifacts; input keys are named after deliverable stems.

    Expected optional keys are ``experiment_specification``,
    ``execution_results``, ``model_comparison``, ``feature_ablation``,
    ``software_verification``, and ``reproducibility_manifest``. Evidence not
    present is reported as a defect rather than inferred from intent.
    """
    root = Path(repo_root).resolve()
    checks: dict[str, dict[str, Any]] = {}
    defects: list[str] = []
    spec = artifacts.get("experiment_specification", {})
    execution = artifacts.get("execution_results", {})
    comparison = artifacts.get("model_comparison", {})
    ablation = artifacts.get("feature_ablation", {})
    verification = artifacts.get("software_verification", {})
    manifest = artifacts.get("reproducibility_manifest", {})

    classification = execution.get("dataset_classification") or execution.get("classification")
    synthetic = classification in {"SYNTHETIC", "SYNTHETIC_SOFTWARE_TEST", "SOFTWARE_TEST_ONLY"}
    empirical = execution.get("empirical_execution") in {True, "COMPLETED"} or execution.get("empirical_results") is True
    _check(checks, "synthetic_empirical_separation", synthetic and not empirical,
           f"classification={classification!r}; empirical_execution={execution.get('empirical_execution')!r}")

    horizons = {int(h) for h in spec.get("horizons", []) if str(h).lstrip("-").isdigit()}
    _check(checks, "required_horizons", REQUIRED_HORIZONS <= horizons,
           f"configured horizons={sorted(horizons)}")
    models = set(spec.get("models", []))
    _check(checks, "required_model_contract", REQUIRED_MODELS <= models,
           f"configured models={sorted(models)}")

    target_contract = spec.get("target", {})
    protocol_path = target_contract.get("protocol_path")
    expected_protocol_hash = target_contract.get("protocol_sha256")
    protocol_ok = False
    if isinstance(protocol_path, str) and isinstance(expected_protocol_hash, str):
        protocol_file = (root / protocol_path).resolve()
        try:
            protocol = json.loads(protocol_file.read_text())
            protocol_ok = (
                protocol_file.is_relative_to(root)
                and hashlib.sha256(protocol_file.read_bytes()).hexdigest() == expected_protocol_hash
                and protocol.get("protocol_id") == target_contract.get("protocol_id")
                and protocol.get("horizons_native_observations") == sorted(REQUIRED_HORIZONS)
            )
        except (OSError, ValueError):
            protocol_ok = False
    _check(checks, "frozen_target_protocol", protocol_ok,
           f"protocol={target_contract.get('protocol_id')!r}; declared SHA-256 checked against file")

    # Independent formula for forward realized volatility from a synthetic
    # positive close vector. y[i] covers returns i+1..i+h.
    oracle = execution.get("target_oracle")
    if isinstance(oracle, Mapping):
        closes = _finite_list(oracle.get("synthetic_closes"), "synthetic closes")
        rows = oracle.get("targets", [])
        oracle_ok = True
        for row in rows:
            h, i = int(row["horizon"]), int(row["origin_index"])
            if h < 1 or i < 0 or i + h >= len(closes):
                oracle_ok = False
                continue
            expected = math.sqrt(sum(math.log(closes[j] / closes[j - 1]) ** 2
                                     for j in range(i + 1, i + h + 1)))
            actual = float(row["target"])
            oracle_ok &= math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-14)
        _check(checks, "target_alignment_oracle", bool(rows) and oracle_ok,
               f"independently checked {len(rows)} target rows against forward log-return RV")
    else:
        _check(checks, "target_alignment_oracle", False, "missing target_oracle synthetic closes and target rows")

    timing = execution.get("temporal_rows", [])
    if timing:
        temporal_ok = all(
            str(r.get("feature_available_at", "")) <= str(r.get("prediction_cutoff", ""))
            and str(r.get("prediction_cutoff", "")) < str(r.get("target_interval_start", ""))
            and str(r.get("target_interval_start", "")) <= str(r.get("target_realization", ""))
            and str(r.get("target_realization", "")) <= str(r.get("label_available_at", ""))
            for r in timing
        )
    else:
        temporal_ok = False
    _check(checks, "temporal_cutoffs", temporal_ok,
           f"checked {len(timing)} explicit synthetic feature/target clock rows")

    folds = execution.get("folds", [])
    fold_ok = bool(folds)
    for fold in folds:
        train, evaluate = list(fold.get("train_indices", [])), list(fold.get("evaluation_indices", []))
        fold_ok &= bool(train and evaluate) and max(train) < min(evaluate)
        fold_ok &= len(train) == len(set(train)) and len(evaluate) == len(set(evaluate))
        fold_ok &= not (set(train) & set(evaluate))
        gap = int(fold.get("purge_embargo_rows", 0))
        if gap:
            fold_ok &= min(evaluate) - max(train) - 1 >= gap
    _check(checks, "chronological_purge_embargo", bool(fold_ok),
           f"checked chronological, disjoint fold indices and declared row gap for {len(folds)} folds")

    horizons_results = comparison.get("horizons", {})
    observed_horizons = {int(h) for h in horizons_results if str(h).isdigit()}
    completeness = REQUIRED_HORIZONS <= observed_horizons
    for h, result in horizons_results.items():
        h_models = set(result.get("models", {}).keys())
        completeness &= REQUIRED_MODELS <= h_models
        # Recompute metrics from emitted predictions where available.
        for model, scored in result.get("models", {}).items():
            if "y_true" not in scored or "y_pred" not in scored:
                completeness = False
                continue
            y, p = _finite_list(scored["y_true"], "y_true"), _finite_list(scored["y_pred"], "y_pred")
            if len(y) != len(p) or (p <= 0).any() or (y < 0).any():
                completeness = False
                continue
            qlike = float(np.mean(np.log(p * p) + (y * y) / (p * p)))
            mae = float(np.mean(np.abs(p - y)))
            rmse = float(np.sqrt(np.mean((p - y) ** 2)))
            reported = scored.get("metrics", {})
            completeness &= all(k in reported and math.isclose(float(reported[k]), v, rel_tol=1e-10, abs_tol=1e-12)
                                for k, v in (("qlike", qlike), ("mae", mae), ("rmse", rmse)))
    _check(checks, "models_and_metric_oracle", bool(completeness),
           f"horizons={sorted(observed_horizons)}; metrics independently recomputed where predictions were emitted")

    ablation_runs = ablation.get("comparisons", [])
    families = set(ablation.get("feature_families", []))
    ablation_ok = bool(ablation_runs) and bool(families)
    origins_by_horizon: dict[Any, list[tuple[Any, ...]]] = {}
    for run in ablation_runs:
        removed = run.get("removed_family")
        if removed is not None:
            ablation_ok &= removed in families
        horizon = run.get("horizon", "unspecified")
        origins_by_horizon.setdefault(horizon, []).append(tuple(run.get("origin_ids", [])))
    ablation_ok &= bool(origins_by_horizon) and all(
        runs and all(origins == runs[0] for origins in runs)
        for runs in origins_by_horizon.values()
    )
    _check(checks, "feature_ablation_consistency", bool(ablation_ok),
           f"{len(ablation_runs)} runs, registered families={sorted(families)}, paired origins required")

    files = manifest.get("artifact_sha256", manifest.get("files", {}))
    hashes_ok = bool(files)
    for rel, expected in files.items():
        path = (root / rel).resolve()
        try:
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            hashes_ok &= path.is_relative_to(root) and actual == expected
        except OSError:
            hashes_ok = False
    _check(checks, "artifact_hashes", bool(hashes_ok), f"verified {len(files)} listed files")

    recorded = verification.get("checks", {})
    required_checks = {"unauthorized_empirical_execution_rejected", "deterministic_replay", "train_only_preprocessing", "ewma_update_timing"}
    software_ok = required_checks <= set(recorded) and all(
        (v.get("status") if isinstance(v, Mapping) else v) == "PASS"
        for k, v in recorded.items() if k in required_checks
    )
    _check(checks, "software_verification_coverage", bool(software_ok),
           f"required verification checks present: {sorted(set(recorded) & required_checks)}")

    for name, result in checks.items():
        if result["status"] != "PASS":
            defects.append(name)
    return {
        "phase": 79,
        "verdict": "PASS" if not defects else "DEFECTS_FOUND",
        "scope": "Independent artifact audit of synthetic software verification; no empirical inference.",
        "checks": checks,
        "critical_findings": defects,
        "limitations": ["Synthetic execution does not establish predictive usefulness on market observations."],
    }
