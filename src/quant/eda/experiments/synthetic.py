"""Deterministic fixture-only experiment replay; it never loads market sources."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from quant.models.offline_volatility_training import qlike

from .contracts import ExperimentPlan, ExperimentRun, canonical_json, content_sha256
from .registry import (
    ExperimentRegistry,
    verify_artifact_manifest,
    write_artifact_manifest,
)

__all__ = [
    "FixtureGateFailure",
    "execute_approved_synthetic_ridge",
    "fixture_key_digest",
    "fixture_value_digest",
]


class FixtureGateFailure(RuntimeError):
    """A plan/fixture mismatch stopped execution before numerical work."""

    def __init__(self, message: str, *, gate: str):
        super().__init__(message)
        self.gate = gate


def fixture_key_digest(rows: list[dict[str, Any]]) -> str:
    return content_sha256([row["key"] for row in rows])


def fixture_value_digest(rows: list[dict[str, Any]]) -> str:
    return content_sha256(rows)


def _fit_fixed_synthetic_ridge(
    features: np.ndarray,
    targets: np.ndarray,
    keys: list[Any],
    *,
    inner_folds: list[tuple[list[int], list[int]]],
    outer_train_indices: list[int],
    outer_eval_indices: list[int],
    alpha: float,
    classification: str,
    fit_budget: int,
) -> dict[str, Any]:
    """Fit one plan-frozen Ridge configuration on an explicitly synthetic fixture."""
    if classification != "SYNTHETIC_SOFTWARE_TEST":
        raise FixtureGateFailure(
            "synthetic fit adapter refuses non-synthetic classification",
            gate="SYNTHETIC_SOURCE",
        )
    if not inner_folds:
        raise FixtureGateFailure(
            "at least one frozen inner fold is required", gate="SPLIT_CONTRACT"
        )
    x, y = np.asarray(features, dtype=float), np.asarray(targets, dtype=float)
    if x.ndim != 2 or y.shape != (len(x),) or len(keys) != len(x):
        raise FixtureGateFailure(
            "fixture features, targets, and row keys must align", gate="ROW_ALIGNMENT"
        )
    if (
        not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or (y < 0).any()
        or len({canonical_json(key) for key in keys}) != len(keys)
    ):
        raise FixtureGateFailure(
            "fixture values/keys violate finite, support, or uniqueness contract",
            gate="FIXTURE_SUPPORT",
        )

    def _ordered_indices(values: list[int], label: str) -> np.ndarray:
        if (
            not values
            or any(
                isinstance(item, bool) or not isinstance(item, (int, np.integer))
                for item in values
            )
            or len(set(values)) != len(values)
        ):
            raise FixtureGateFailure(
                f"{label} indices must be nonempty unique integers",
                gate="SPLIT_CONTRACT",
            )
        result = np.asarray(values, dtype=int)
        if (
            np.any(result < 0)
            or np.any(result >= len(y))
            or not np.all(np.diff(result) > 0)
        ):
            raise FixtureGateFailure(
                f"{label} indices must be in-range and strictly chronological",
                gate="SPLIT_CONTRACT",
            )
        return result

    outer_train = _ordered_indices(outer_train_indices, "outer_train")
    outer_eval = _ordered_indices(outer_eval_indices, "outer_eval")
    if outer_train[-1] >= outer_eval[0]:
        raise FixtureGateFailure(
            "outer training indices must precede outer evaluation", gate="SPLIT_LEAKAGE"
        )
    outer_train_set = set(outer_train.tolist())
    for fold_number, (inner_train, inner_eval) in enumerate(inner_folds):
        inner_train_array = _ordered_indices(inner_train, f"inner_{fold_number}_train")
        inner_eval_array = _ordered_indices(
            inner_eval, f"inner_{fold_number}_validation"
        )
        if (
            not set(inner_train_array.tolist()).issubset(outer_train_set)
            or not set(inner_eval_array.tolist()).issubset(outer_train_set)
            or inner_train_array[-1] >= inner_eval_array[0]
        ):
            raise FixtureGateFailure(
                f"inner fold {fold_number} leaks or lies outside outer training",
                gate="SPLIT_LEAKAGE",
            )
    if (
        not isinstance(alpha, (int, float))
        or isinstance(alpha, bool)
        or not np.isfinite(alpha)
        or alpha <= 0
    ):
        raise FixtureGateFailure(
            "fixed Ridge alpha must be finite and positive", gate="MODEL_CONTRACT"
        )
    required_fits = 1
    if (
        isinstance(fit_budget, bool)
        or not isinstance(fit_budget, int)
        or fit_budget != required_fits
    ):
        raise FixtureGateFailure(
            f"fit budget must be exactly one for the fixed synthetic model, got {fit_budget}",
            gate="FIT_BUDGET",
        )
    evaluation_indices = np.asarray(outer_eval_indices, dtype=int)
    if (
        not len(evaluation_indices)
        or len(set(evaluation_indices.tolist())) != len(evaluation_indices)
        or np.any(evaluation_indices < 0)
        or np.any(evaluation_indices >= len(y))
    ):
        raise FixtureGateFailure(
            "outer evaluation indices are invalid", gate="SPLIT_CONTRACT"
        )
    model = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=float(alpha))
    )
    model.fit(x[outer_train], np.log(np.maximum(y[outer_train], 1e-12)))
    predictions = np.exp(
        np.clip(model.predict(x[evaluation_indices]), np.log(1e-12), 10.0)
    )
    if (
        predictions.shape != (len(evaluation_indices),)
        or not np.isfinite(predictions).all()
        or (predictions <= 0).any()
    ):
        raise FixtureGateFailure(
            "synthetic Ridge returned invalid predictions", gate="PREDICTION_SUPPORT"
        )
    losses = qlike(y[evaluation_indices], predictions)
    row_scores = [
        {
            "key": keys[int(index)],
            "target": float(y[index]),
            "prediction": float(predictions[position]),
            "qlike": float(losses[position]),
        }
        for position, index in enumerate(evaluation_indices)
    ]
    return {
        "classification": "SYNTHETIC_SOFTWARE_TEST",
        "status": "COMPLETED",
        "model_family": "ridge",
        "fit_calls": required_fits,
        "fit_budget": fit_budget,
        "fixed_configuration": {
            "alpha": float(alpha),
            "standardization": "outer-train only",
        },
        "inner_trial_count": 0,
        "evaluation_row_count": len(row_scores),
        "row_scores": row_scores,
        "warning": "Synthetic training/QLIKE only; no empirical performance inference.",
    }


def execute_approved_synthetic_ridge(
    plan: ExperimentPlan,
    plan_sha256: str,
    raw_rows: list[dict[str, Any]],
    registry: ExperimentRegistry,
    output_root: str | Path,
) -> dict[str, Any]:
    """Run the raw-row causal Ridge path only for a registered, approved plan.

    Approval and plan identity are checked before the causal builder is called;
    the builder completes fingerprint, availability, target, and fold checks
    before this function transitions to RUNNING or calls the fitting/scoring
    adapter. This is a synthetic software-validation path, not a data runner.
    """
    if plan.plan_sha256 != plan_sha256 or registry.plan(plan_sha256) != plan.to_dict():
        raise FixtureGateFailure(
            "plan content does not match registered frozen identity",
            gate="PLAN_IDENTITY",
        )
    if registry.state(plan_sha256) != "APPROVED_FOR_SEPARATE_EXECUTION":
        raise FixtureGateFailure(
            "plan is not explicitly approved by a distinct actor", gate="PLAN_APPROVAL"
        )
    if "synthetic_causal_ridge_fit" not in plan.permitted_operations:
        raise FixtureGateFailure(
            "frozen plan does not permit the causal Ridge operation",
            gate="OPERATION_SCOPE",
        )
    if plan.research_budget.get("max_fits", 0) <= 0:
        raise FixtureGateFailure(
            "frozen plan has no synthetic fit budget", gate="FIT_BUDGET"
        )

    # Import here to keep the low-level supplied-score path independent of the
    # causal builder's FixtureGateFailure dependency.
    from .causal import construct_synthetic_causal_arrays

    try:
        arrays = construct_synthetic_causal_arrays(plan, raw_rows)
    except FixtureGateFailure as exc:
        registry.transition(
            plan_sha256,
            "STOPPED",
            actor_id="approved-synthetic-runner",
            decision=f"STOPPED_AT_CAUSAL_GATE::{exc.gate}::{exc}",
        )
        raise

    run_id = content_sha256(
        {"plan_sha256": plan_sha256, "raw_rows_sha256": content_sha256(raw_rows)}
    )
    run_dir = Path(output_root) / run_id
    if run_dir.exists():
        raise FixtureGateFailure(
            "causal run directory already exists", gate="DUPLICATE_RUN"
        )
    registry.transition(
        plan_sha256,
        "RUNNING",
        actor_id="approved-synthetic-runner",
        decision="SYNTHETIC_CAUSAL_RIDGE_ONLY::INTERRUPTED_ATTEMPT_POLICY=QUARANTINE_NEW_PLAN_REQUIRED",
        attempt_id=run_id,
    )
    run_dir.mkdir(parents=True, exist_ok=False)
    try:
        _write(run_dir / "plan.json", plan.to_dict())
        _write(run_dir / "raw_fixture.json", raw_rows)
        _write(run_dir / "causality_trace.json", arrays["trace"])
        result = _fit_fixed_synthetic_ridge(
            np.asarray(arrays["features"], dtype=float),
            np.asarray(arrays["targets"], dtype=float),
            arrays["keys"],
            inner_folds=arrays["inner_folds"],
            outer_train_indices=arrays["train_indices"],
            outer_eval_indices=arrays["validation_indices"],
            alpha=float(plan.models[0].configuration.get("alpha", 0.0)),
            classification="SYNTHETIC_SOFTWARE_TEST",
            fit_budget=int(plan.research_budget["max_fits"]),
        )
        raw_by_index = {int(row["key"]["observation_index"]): row for row in raw_rows}
        baseline_scores = []
        for score in result["row_scores"]:
            origin = int(score["key"]["observation_index"])
            history = [
                float(raw_by_index[i]["return"])
                for i in sorted(raw_by_index)
                if i <= origin
            ]
            variance = history[0] ** 2
            for value in history[1:]:
                variance = 0.94 * variance + 0.06 * value**2
            forecast = max(variance, 1e-12)
            target_value = float(score["target"])
            loss = float(qlike(np.asarray([target_value]), np.asarray([forecast]))[0])
            baseline_scores.append(
                {
                    "key": score["key"],
                    "target": target_value,
                    "prediction": forecast,
                    "qlike": loss,
                }
            )
        baseline_by_key = {
            canonical_json(item["key"]): item for item in baseline_scores
        }
        paired = [
            {
                "key": item["key"],
                "candidate_minus_ewma_qlike": float(
                    item["qlike"]
                    - baseline_by_key[canonical_json(item["key"])]["qlike"]
                ),
            }
            for item in result["row_scores"]
        ]
        result["baseline"] = {
            "model_family": "ewma",
            "decay": 0.94,
            "fit_calls": 0,
            "row_scores": baseline_scores,
        }
        result["paired_deltas"] = paired
        validation_indices = arrays["validation_indices"]
        _validate_causal_score_bundle(
            result,
            [arrays["keys"][i] for i in validation_indices],
            np.asarray(arrays["targets"], dtype=float)[validation_indices],
        )
        payload = {
            "schema_version": "1.0.0",
            "run_id": run_id,
            "plan_sha256": plan_sha256,
            "classification": "SYNTHETIC_SOFTWARE_VALIDATION",
            "status": "COMPLETED",
            "fit_result": result,
            "warning": "Synthetic fixture only; no empirical inference.",
        }
        _write(run_dir / "results.json", payload)
        manifest = write_artifact_manifest(run_dir)
        verification = verify_artifact_manifest(run_dir, manifest)
        if verification["status"] != "PASS":
            raise RuntimeError(f"synthetic causal run manifest failed: {verification}")
        registry.transition(
            plan_sha256,
            "COMPLETED",
            actor_id="approved-synthetic-runner",
            decision="SYNTHETIC_CAUSAL_RIDGE_COMPLETED",
            attempt_id=run_id,
        )
        return {
            "run_dir": str(run_dir),
            "run_id": run_id,
            "results": payload,
            "manifest": manifest,
            "verification": verification,
        }
    except Exception as exc:
        if registry.state(plan_sha256) == "RUNNING":
            registry.transition(
                plan_sha256,
                "FAILED",
                actor_id="approved-synthetic-runner",
                decision=f"{type(exc).__name__}: {exc}",
                attempt_id=run_id,
            )
        raise


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(canonical_json(value) + "\n", encoding="utf-8")


def _validate_causal_score_bundle(
    result: dict[str, Any], keys: list[Any], targets: np.ndarray
) -> None:
    """Reject internally inconsistent score rows before any result is persisted."""
    ridge_rows = result.get("row_scores")
    baseline = result.get("baseline", {})
    baseline_rows = baseline.get("row_scores")
    paired = result.get("paired_deltas")
    if (
        not isinstance(ridge_rows, list)
        or not isinstance(baseline_rows, list)
        or not isinstance(paired, list)
        or len(ridge_rows) != len(keys)
        or len(baseline_rows) != len(keys)
        or len(paired) != len(keys)
    ):
        raise FixtureGateFailure(
            "Ridge/EWMA rows and paired deltas must cover every validation key",
            gate="RESULT_INTEGRITY",
        )
    expected_keys = [canonical_json(key) for key in keys]
    targets_by_key = {
        canonical_json(key): float(target) for key, target in zip(keys, targets)
    }
    ridge_by_key, baseline_by_key, paired_by_key = {}, {}, {}
    for collection, lookup, label in (
        (ridge_rows, ridge_by_key, "Ridge"),
        (baseline_rows, baseline_by_key, "EWMA"),
    ):
        for row in collection:
            key = canonical_json(row.get("key"))
            if key in lookup or key not in targets_by_key:
                raise FixtureGateFailure(
                    f"{label} score keys are duplicate or unexpected",
                    gate="RESULT_INTEGRITY",
                )
            prediction, target, score = (
                float(row["prediction"]),
                float(row["target"]),
                float(row["qlike"]),
            )
            if (
                not np.isfinite([prediction, target, score]).all()
                or prediction <= 0
                or target != targets_by_key[key]
            ):
                raise FixtureGateFailure(
                    f"{label} score row has invalid support or target",
                    gate="RESULT_INTEGRITY",
                )
            expected_score = float(
                np.log(max(prediction, 1e-12)) + target / max(prediction, 1e-12)
            )
            if abs(score - expected_score) > 1e-12:
                raise FixtureGateFailure(
                    f"{label} QLIKE differs from prediction/target for key {row['key']}",
                    gate="RESULT_INTEGRITY",
                )
            lookup[key] = row
    for row in paired:
        key = canonical_json(row.get("key"))
        if key in paired_by_key or key not in targets_by_key:
            raise FixtureGateFailure(
                "paired delta keys are duplicate or unexpected", gate="RESULT_INTEGRITY"
            )
        paired_by_key[key] = float(row["candidate_minus_ewma_qlike"])
    if (
        list(ridge_by_key) != expected_keys
        or list(baseline_by_key) != expected_keys
        or list(paired_by_key) != expected_keys
    ):
        raise FixtureGateFailure(
            "Ridge/EWMA/delta rows must preserve exact validation-key order",
            gate="RESULT_INTEGRITY",
        )
    for key in expected_keys:
        delta = float(ridge_by_key[key]["qlike"] - baseline_by_key[key]["qlike"])
        if (
            not np.isfinite(paired_by_key[key])
            or abs(paired_by_key[key] - delta) > 1e-12
        ):
            raise FixtureGateFailure(
                f"paired QLIKE delta differs for key {ridge_by_key[key]['key']}",
                gate="RESULT_INTEGRITY",
            )


def _validate_fixture(plan: ExperimentPlan, fixture: dict[str, Any]) -> None:
    if plan.dataset.source_type != "SYNTHETIC":
        raise FixtureGateFailure(
            "fixture-only runner accepts only source_type=SYNTHETIC",
            gate="SYNTHETIC_SOURCE",
        )
    if plan.dataset.provenance_status == "VERIFIED":
        raise FixtureGateFailure(
            "synthetic fixture cannot claim verified source provenance",
            gate="PROVENANCE",
        )
    if fixture.get("classification") != "SYNTHETIC_SOFTWARE_TEST":
        raise FixtureGateFailure(
            "fixture must carry explicit synthetic classification",
            gate="CLASSIFICATION",
        )
    if (
        plan.target.target_kind != "variance"
        or plan.metric.metric_id not in {"QLIKE", "QLIKE_FIXTURE"}
        or plan.metric.formula.replace(" ", "") != "log(prediction)+target/prediction"
        or plan.metric.variance_floor != 1e-12
    ):
        raise FixtureGateFailure(
            "fixture QLIKE contract differs from the frozen supported scorer",
            gate="METRIC_CONTRACT",
        )
    rows = fixture.get("rows")
    if not isinstance(rows, list) or not rows:
        raise FixtureGateFailure("fixture rows must be nonempty", gate="ROWS")
    if len(rows) != plan.dataset.row_count:
        raise FixtureGateFailure(
            "fixture row count differs from frozen dataset contract", gate="ROW_COUNT"
        )
    if fixture_key_digest(rows) != plan.dataset.ordered_key_digest:
        raise FixtureGateFailure(
            "ordered fixture keys differ from frozen dataset digest",
            gate="KEY_FINGERPRINT",
        )
    if fixture_value_digest(rows) != plan.dataset.ordered_value_digest:
        raise FixtureGateFailure(
            "fixture values differ from frozen dataset digest", gate="VALUE_FINGERPRINT"
        )
    seen = set()
    model_ids = {model.model_id for model in plan.models}
    for row in rows:
        key = row.get("key")
        if not isinstance(key, dict) or not key:
            raise FixtureGateFailure(
                "every fixture row needs a composite key", gate="KEY_SCHEMA"
            )
        encoded_key = canonical_json(key)
        if encoded_key in seen:
            raise FixtureGateFailure(
                f"duplicate fixture key: {key}", gate="KEY_UNIQUENESS"
            )
        seen.add(encoded_key)
        if set(key) != set(plan.metric.key_columns):
            raise FixtureGateFailure(
                "fixture key columns differ from MetricSpec", gate="KEY_SCHEMA"
            )
        target = row.get("target")
        forecasts = row.get("predictions")
        if (
            not isinstance(target, (int, float))
            or isinstance(target, bool)
            or not np.isfinite(target)
            or target < 0
        ):
            raise FixtureGateFailure(
                f"target must be finite nonnegative variance for key={key}",
                gate="TARGET_SUPPORT",
            )
        if not isinstance(forecasts, dict) or set(forecasts) != model_ids:
            raise FixtureGateFailure(
                f"prediction model IDs differ from frozen plan for key={key}",
                gate="MODEL_KEYS",
            )
        for model_id, prediction in forecasts.items():
            if (
                not isinstance(prediction, (int, float))
                or isinstance(prediction, bool)
                or not np.isfinite(prediction)
                or prediction <= 0
            ):
                raise FixtureGateFailure(
                    f"prediction must be finite positive variance for key={key}, model={model_id}",
                    gate="PREDICTION_SUPPORT",
                )


def _replay_synthetic_fixture(
    plan: ExperimentPlan,
    plan_sha256: str,
    fixture: dict[str, Any],
    registry: ExperimentRegistry,
    output_root: str | Path,
) -> dict[str, Any]:
    """Score supplied tiny synthetic forecasts after every frozen gate passes.

    This function does not fit a model or obtain data. Given rows are explicitly
    synthetic forecasts to exercise key alignment, row scoring, and artifact replay.
    """
    if plan.plan_sha256 != plan_sha256 or registry.plan(plan_sha256) != plan.to_dict():
        raise FixtureGateFailure(
            "plan content does not match registered frozen identity",
            gate="PLAN_IDENTITY",
        )
    current_state = registry.state(plan_sha256)
    if current_state not in {"APPROVED_FOR_SEPARATE_EXECUTION", "COMPLETED"}:
        raise FixtureGateFailure(
            "plan is not explicitly approved by a distinct actor", gate="PLAN_APPROVAL"
        )
    if "synthetic_fixture_score_replay" not in plan.permitted_operations:
        raise FixtureGateFailure(
            "frozen plan does not permit supplied-score replay", gate="OPERATION_SCOPE"
        )
    # Run every structural/data gate before transitioning to RUNNING or scoring.
    try:
        _validate_fixture(plan, fixture)
    except FixtureGateFailure as exc:
        if current_state == "APPROVED_FOR_SEPARATE_EXECUTION":
            registry.transition(
                plan_sha256,
                "STOPPED",
                actor_id="fixture-runner",
                decision=f"STOPPED_AT_GATE::{exc.gate}::{exc}",
            )
        raise
    run_id = content_sha256(
        {
            "plan_sha256": plan_sha256,
            "fixture_sha256": fixture_value_digest(fixture["rows"]),
        }
    )
    run_dir = Path(output_root) / run_id
    if run_dir.exists():
        try:
            manifest = json.loads(
                (run_dir / "manifest.json").read_text(encoding="utf-8")
            )
            verification = verify_artifact_manifest(run_dir, manifest)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            verification = {"status": "FAIL", "reason": f"{type(exc).__name__}: {exc}"}
            manifest = {}
        if verification["status"] != "PASS":
            if current_state == "COMPLETED":
                registry.transition(
                    plan_sha256,
                    "QUARANTINED",
                    actor_id="fixture-runner",
                    decision="IDEMPOTENT_REPLAY_ARTIFACT_MISMATCH",
                )
            raise FixtureGateFailure(
                "existing run artifacts fail replay verification",
                gate="ARTIFACT_REPLAY",
            )
        if current_state == "COMPLETED":
            results = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
            return {
                "status": "IDEMPOTENT_REPLAY",
                "run_dir": str(run_dir),
                "manifest": manifest,
                "verification": verification,
                "results": results,
            }
        raise FixtureGateFailure(
            "run directory exists for a nonterminal plan state", gate="DUPLICATE_RUN"
        )
    if current_state != "APPROVED_FOR_SEPARATE_EXECUTION":
        raise FixtureGateFailure(
            "plan is not explicitly approved by a distinct actor", gate="PLAN_APPROVAL"
        )
    registry.transition(
        plan_sha256,
        "RUNNING",
        actor_id="fixture-runner",
        decision="SYNTHETIC_ONLY::INTERRUPTED_ATTEMPT_POLICY=QUARANTINE_NEW_PLAN_REQUIRED",
        attempt_id=run_id,
    )
    run_dir.mkdir(parents=True, exist_ok=False)
    try:
        _write(run_dir / "plan.json", plan.to_dict())
        _write(run_dir / "fixture.json", fixture)
        row_scores = []
        per_model = {model.model_id: [] for model in plan.models}
        for row in fixture["rows"]:
            for model_id in sorted(per_model):
                # Reuse production QLIKE only for this explicitly synthetic fixture.
                score = float(
                    qlike(
                        np.asarray([row["target"]]),
                        np.asarray([row["predictions"][model_id]]),
                    )[0]
                )
                record = {
                    "key": row["key"],
                    "model_id": model_id,
                    "target": float(row["target"]),
                    "prediction": float(row["predictions"][model_id]),
                    "qlike": score,
                }
                row_scores.append(record)
                per_model[model_id].append(score)
        results = {
            "schema_version": "1.0.0",
            "run_id": run_id,
            "plan_sha256": plan_sha256,
            "classification": "SYNTHETIC_SOFTWARE_TEST",
            "status": "COMPLETED",
            "row_score_count": len(row_scores),
            "summary": {
                model: {"row_count": len(values), "mean_qlike": float(np.mean(values))}
                for model, values in sorted(per_model.items())
            },
            "warning": "Synthetic software verification only; no empirical performance conclusion.",
        }
        _write(run_dir / "row_scores.json", row_scores)
        _write(run_dir / "results.json", results)
        source_files = {}
        for source in (
            Path(__file__).with_name("contracts.py"),
            Path(__file__).with_name("registry.py"),
            Path(__file__),
            Path(__file__).parents[2] / "models" / "offline_volatility_training.py",
        ):
            source_files[str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
        package_versions = {}
        for package in ("numpy", "pandas", "scikit-learn"):
            try:
                package_versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                package_versions[package] = "NOT_INSTALLED"
        try:
            git_head = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True, timeout=2
            ).strip()
            git_status_count = len(
                subprocess.check_output(
                    ["git", "status", "--short"], text=True, timeout=2
                ).splitlines()
            )
        except (OSError, subprocess.SubprocessError):
            git_head, git_status_count = None, None
        run_event = {
            "event": "SYNTHETIC_FIXTURE_SCORED",
            "run_id": run_id,
            "plan_sha256": plan_sha256,
            "runner": "replay_synthetic_fixture",
            "timestamp_utc": datetime.now(timezone.utc)
            .isoformat()
            .replace("+00:00", "Z"),
            "classification": "SYNTHETIC_SOFTWARE_TEST",
            "runtime": {
                "python": sys.version,
                "platform": platform.platform(),
                "numpy": np.__version__,
                "packages": package_versions,
            },
            "source_sha256": source_files,
            "git_head_metadata_only": git_head,
            "git_worktree_status_entries_metadata_only": git_status_count,
        }
        _write(run_dir / "run_event.json", run_event)
        event_bytes = (run_dir / "run_event.json").read_bytes()
        outputs = []
        for output_path in sorted(run_dir.iterdir()):
            if output_path.is_file() and output_path.name != "run_record.json":
                raw = output_path.read_bytes()
                outputs.append(
                    {
                        "path": output_path.name,
                        "bytes": len(raw),
                        "sha256": hashlib.sha256(raw).hexdigest(),
                    }
                )
        run_record = ExperimentRun(
            run_id=run_id,
            plan_sha256=plan_sha256,
            dataset_input_signature=plan.dataset.input_signature,
            source_code_digests=source_files,
            environment_fingerprint=content_sha256(run_event["runtime"]),
            started_at=run_event["timestamp_utc"],
            completed_at=run_event["timestamp_utc"],
            event_log_sha256=hashlib.sha256(event_bytes).hexdigest(),
            output_identities=tuple(outputs),
            status="COMPLETED",
            classification="SYNTHETIC_SOFTWARE_TEST",
            failures=(),
            reviewer_verdict=None,
            decision="SYNTHETIC_FIXTURE_REPLAY_COMPLETED",
            numerical_certification_status="PRODUCER_SCORE_ONLY",
            provenance_caveats=(
                "Synthetic fixtures only.",
                "No independent performance claim.",
                "Local metadata and hashes do not authenticate source timing.",
            ),
        )
        _write(run_dir / "run_record.json", run_record)
        manifest = write_artifact_manifest(run_dir)
        verification = verify_artifact_manifest(run_dir, manifest)
        if verification["status"] != "PASS":
            raise RuntimeError(
                f"synthetic output manifest verification failed: {verification}"
            )
        registry.transition(
            plan_sha256,
            "COMPLETED",
            actor_id="fixture-runner",
            decision="SYNTHETIC_SOFTWARE_TEST_ONLY",
        )
        return {
            "run_dir": str(run_dir),
            "manifest": manifest,
            "verification": verification,
            "results": results,
        }
    except Exception as exc:
        # Preserve exact failure detail in registry without generating faux outputs.
        if registry.state(plan_sha256) == "RUNNING":
            registry.transition(
                plan_sha256,
                "FAILED",
                actor_id="fixture-runner",
                decision=f"{type(exc).__name__}: {exc}",
            )
        raise
