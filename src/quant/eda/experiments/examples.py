"""Tiny deterministic fixture lifecycle for software verification only."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.metadata
from pathlib import Path
import platform
import sys
from typing import Any

from .contracts import (
    DatasetSnapshotContract,
    ExperimentPlan,
    FeatureSetContract,
    MetricSpec,
    ModelSpec,
    SplitContract,
    TargetContract,
    content_sha256,
)
from .registry import ExperimentRegistry
from .synthetic import (
    execute_approved_synthetic_ridge,
    fixture_key_digest,
    fixture_value_digest,
)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def synthetic_fixture() -> dict[str, Any]:
    return {
        "classification": "SYNTHETIC_SOFTWARE_TEST",
        "rows": [
            {
                "key": {"forecast_origin": "fixture-001", "horizon": 1},
                "target": 0.04,
                "predictions": {"ewma_fixture": 0.05, "candidate_fixture": 0.06},
            },
            {
                "key": {"forecast_origin": "fixture-002", "horizon": 1},
                "target": 0.09,
                "predictions": {"ewma_fixture": 0.08, "candidate_fixture": 0.1},
            },
            {
                "key": {"forecast_origin": "fixture-003", "horizon": 1},
                "target": 0.01,
                "predictions": {"ewma_fixture": 0.02, "candidate_fixture": 0.03},
            },
        ],
    }


def synthetic_fixture_plan(fixture: dict[str, Any] | None = None) -> ExperimentPlan:
    fixture = fixture or synthetic_fixture()
    rows = fixture["rows"]
    features = FeatureSetContract(
        feature_ids=("synthetic_lagged_variance",),
        registry_digest=_sha("synthetic registry v1"),
        definitions=(
            {
                "feature_id": "synthetic_lagged_variance",
                "formula": "supplied synthetic fixture feature",
                "version": "1.0.0",
                "formula_sha256": _sha("supplied synthetic fixture feature"),
                "lookback": 1,
                "lag": 1,
                "availability_assumption": "synthetic prior fixture row",
                "source_lineage": ["synthetic fixture"],
                "fold_local_transform": "none",
                "missing_policy": "reject",
                "clipping_policy": "none",
            },
        ),
        applicable_assets=("SYNTHETIC",),
        source_lineage=("synthetic_fixture_generator",),
        fold_local_transformations=("none",),
        missing_data_policy="reject",
        clipping_policy="none",
    )
    dataset = DatasetSnapshotContract(
        source_type="SYNTHETIC",
        source_identity="phase35_tiny_fixture_v1",
        namespace="synthetic-only",
        instrument_id="SYNTHETIC_ASSET",
        interval="1 synthetic row",
        observation_semantics="ordered fixture rows",
        schema_signature=_sha("key,target,predictions schema v1"),
        ordered_key_digest=fixture_key_digest(rows),
        ordered_value_digest=fixture_value_digest(rows),
        adapter_digest=_file_sha(Path(__file__)),
        snapshot_id="phase35-fixture-v1",
        row_count=len(rows),
        date_bounds=(None, None),
        acquisition_time=None,
        acquisition_time_provenance="NOT_APPLICABLE",
        acquisition_time_confidence=None,
        access_time=None,
        access_time_provenance="NOT_APPLICABLE",
        access_time_confidence=None,
        provenance_status="NOT_APPLICABLE",
        provenance_confidence=None,
    )
    target = TargetContract(
        task="software_fixture_variance_score",
        target_id="synthetic_forward_variance_h1",
        formula="fixture target supplied directly; no market target construction",
        target_kind="variance",
        units="variance",
        horizons=(1,),
        horizon_unit="synthetic_rows",
        origin_semantics="composite fixture origin key",
        target_interval_semantics="provided score fixture",
        native_observation_order="fixture list order",
        maturity_rule="fixture targets are static test values",
        leakage_constraints=("fixture-only", "no source data access"),
        source_fingerprint=fixture_value_digest(rows),
    )
    split = SplitContract(
        split_id="synthetic_fixture_split_v1",
        folds=(
            {
                "fold_id": "fixture-fold",
                "train_start": "2000-01-01",
                "train_end": "2000-01-02",
                "validation_start": "2000-01-03",
                "validation_end": "2000-01-04",
                "train_key_digest": _sha("fixture-train-keys"),
                "validation_key_digest": _sha("fixture-validation-keys"),
            },
        ),
        fold_membership_digest=_sha("synthetic-fold-membership"),
        purge_observations=0,
        embargo_observations=0,
        provenance="synthetic fixture only; no chronological market interpretation",
    )
    feature_digest = content_sha256(features)
    environment = {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {
            package: importlib.metadata.version(package)
            for package in ("numpy", "pandas", "scikit-learn")
        },
    }
    environment_digest = content_sha256(environment)
    scorer_digest = _file_sha(Path(__file__).with_name("synthetic.py"))
    models = tuple(
        ModelSpec(
            model_id=model_id,
            role=role,
            feature_contract_sha256=feature_digest,
            configuration={"mode": "supplied fixture prediction; no fitting"},
            random_seeds=(2026,),
            environment_fingerprint=environment_digest,
            fit_restrictions=(
                "no model fit",
                "no empirical source",
                "score supplied synthetic predictions only",
            ),
            code_digest=scorer_digest,
        )
        for model_id, role in (
            ("ewma_fixture", "baseline"),
            ("candidate_fixture", "synthetic_fixture"),
        )
    )
    metric = MetricSpec(
        metric_id="QLIKE_FIXTURE",
        formula="log(prediction)+target/prediction",
        target_only_constant="omitted; common across model comparisons",
        target_units="variance",
        prediction_units="variance",
        variance_floor=1e-12,
        clipping_rule="max(prediction, 1e-12); target finite nonnegative, prediction finite positive",
        key_columns=("forecast_origin", "horizon"),
        row_or_aggregate="row",
        fold_weighting="no cross-fold pooling",
        paired_comparison="same composite key only",
        uncertainty_method="none",
    )
    return ExperimentPlan(
        dataset=dataset,
        target=target,
        features=features,
        split=split,
        models=models,
        metric=metric,
        hypothesis="software contract: keyed synthetic row QLIKE can be replayed deterministically",
        research_budget={
            "max_model_fits": 0,
            "fixture_rows": len(rows),
            "empirical_scores": 0,
        },
        research_phase="synthetic_software_test",
        permitted_operations=(
            "validate_contracts",
            "score_fixture_rows",
            "synthetic_fixture_score_replay",
        ),
        stop_conditions=(
            "any fingerprint mismatch",
            "nonunique key",
            "unsupported numerical value",
            "non-synthetic source",
        ),
        author_id="phase35_synthetic_example_author",
        created_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    )


def synthetic_causal_rows(count: int = 50) -> list[dict[str, Any]]:
    """Return ordered, deterministic raw returns for the approved runner demo."""
    rows = []
    for index in range(count):
        stamp = f"2020-01-{(index // 24) + 1:02d}T{index % 24:02d}:00:00Z"
        rows.append(
            {
                "key": {"observation_index": index},
                "observed_at": stamp,
                "available_at": stamp,
                "return": 0.01 * ((index % 7) - 3),
            }
        )
    return rows


def synthetic_causal_plan(rows: list[dict[str, Any]]) -> ExperimentPlan:
    from .causal import (
        FEATURE_FORMULA,
        FOLD_MEMBERSHIP_DIGEST_SCHEMA,
        SYNTHETIC_RAW_SCHEMA_SHA256,
        TARGET_FORMULA,
    )

    train, purge, validation = list(range(2, 28)), [28, 29, 30], list(range(31, 41))
    inner_train, inner_purge, inner_validation = (
        list(range(2, 15)),
        [15, 16, 17],
        list(range(18, 27)),
    )
    fold = {
        "fold_id": "synthetic-causal-fold-1",
        "train_start": rows[2]["observed_at"],
        "train_end": rows[27]["observed_at"],
        "validation_start": rows[31]["observed_at"],
        "validation_end": rows[40]["observed_at"],
        "train_key_digest": content_sha256([rows[i]["key"] for i in train]),
        "validation_key_digest": content_sha256([rows[i]["key"] for i in validation]),
        "train_origin_indices": train,
        "purge_origin_indices": purge,
        "validation_origin_indices": validation,
        "inner_train_origin_indices": inner_train,
        "inner_purge_origin_indices": inner_purge,
        "inner_validation_origin_indices": inner_validation,
    }

    def membership(indices):
        return [rows[i]["key"] for i in indices]

    outer = {
        "fold_id": fold["fold_id"],
        "train_keys": membership(train),
        "purge_keys": membership(purge),
        "validation_keys": membership(validation),
    }
    inner = {
        "fold_id": fold["fold_id"],
        "train_keys": membership(inner_train),
        "purge_keys": membership(inner_purge),
        "validation_keys": membership(inner_validation),
    }
    fold_membership_digest = content_sha256(
        {
            "schema": FOLD_MEMBERSHIP_DIGEST_SCHEMA,
            "folds": [{"fold_id": fold["fold_id"], "outer": outer, "inner": inner}],
        }
    )
    split = SplitContract(
        "synthetic-causal-split-v1",
        (fold,),
        fold_membership_digest,
        purge_observations=3,
        embargo_observations=0,
        provenance="deterministic synthetic fixture indices",
    )
    definition = {
        "feature_id": "rolling_mean_squared_return",
        "formula": FEATURE_FORMULA,
        "version": "1.0.0",
        "formula_sha256": _sha(FEATURE_FORMULA),
        "lookback": 3,
        "lag": 0,
        "availability_assumption": "available_at<=origin_time",
        "source_lineage": ["synthetic raw returns"],
        "fold_local_transform": "none",
        "missing_policy": "reject",
        "clipping_policy": "none",
    }
    features = FeatureSetContract(
        ("rolling_mean_squared_return",),
        _sha("causal-feature-registry"),
        (definition,),
        ("SYNTHETIC",),
        ("synthetic fixture",),
        ("none",),
        "reject",
        "none",
    )
    dataset = DatasetSnapshotContract(
        "SYNTHETIC",
        "synthetic-causal-fixture-v1",
        "tests",
        "SYNTHETIC",
        "1h",
        "ordered synthetic returns",
        SYNTHETIC_RAW_SCHEMA_SHA256,
        content_sha256([row["key"] for row in rows]),
        content_sha256(rows),
        _sha("causal-adapter"),
        "causal-fixture-50",
        len(rows),
        (rows[0]["observed_at"], rows[-1]["observed_at"]),
        None,
        "UNKNOWN",
        None,
        None,
        "UNKNOWN",
        None,
        "UNVERIFIED",
    )
    target = TargetContract(
        "synthetic_variance",
        "forward_variance_1",
        TARGET_FORMULA,
        "variance",
        "synthetic_variance",
        (1,),
        "native_observations",
        "row t",
        "next h returns",
        "ordered observations",
        "all next rows available",
        ("strictly future target",),
        dataset.ordered_value_digest,
    )
    metric = MetricSpec(
        "QLIKE",
        "log(prediction)+target/prediction",
        "none",
        "synthetic_variance",
        "synthetic_variance",
        1e-12,
        "positive predictions",
        ("observation_index",),
        "row",
        "per row",
        "same key",
        "none",
    )
    model = ModelSpec(
        "ridge",
        "candidate",
        content_sha256(features),
        {"family": "ridge", "alpha": 1.0},
        (1,),
        _sha("environment"),
        ("synthetic only",),
        _sha("ridge-code"),
    )
    return ExperimentPlan(
        dataset,
        target,
        features,
        split,
        (model,),
        metric,
        "synthetic causal runner boundary",
        {"max_fits": 1},
        "synthetic_test",
        ("synthetic_causal_ridge_fit",),
        ("invalid raw fixture",),
        "causal-example-author",
        "2026-01-01T00:00:00Z",
    )


def run_synthetic_example(output_root: str | Path) -> dict[str, Any]:
    """Run the approved raw synthetic causal path with local demo identities."""
    output_root = Path(output_root)
    registry = ExperimentRegistry(output_root / "registry")
    rows = synthetic_causal_rows()
    plan = synthetic_causal_plan(rows)
    registered = registry.register(plan)
    digest = registered["plan_sha256"]
    registry.transition(digest, "FROZEN", actor_id=plan.author_id)
    registry.record_review(
        digest,
        reviewer_id="phase35_synthetic_example_reviewer",
        verdict="PASS",
        evidence_reference="SYNTHETIC_FIXTURE_HARNESS_ONLY",
        scope=("fixture contract", "keyed replay software path"),
    )
    registry.transition(
        digest,
        "APPROVED_FOR_SEPARATE_EXECUTION",
        actor_id="phase36_1_synthetic_example_harness",
        approval_reference="SYNTHETIC_ONLY_DEMO_NOT_OWNER_AUTHORIZATION",
    )
    result = execute_approved_synthetic_ridge(
        plan, digest, rows, registry, output_root / "runs"
    )
    (output_root / "registry_events.jsonl").write_text(
        (registry.plans / digest / "events.jsonl").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    return {
        "plan_sha256": digest,
        "plan": plan.to_dict(),
        "run": result,
        "registry_events_path": str(registry.plans / digest / "events.jsonl"),
        "scope": "synthetic software fixture only; harness identities are not human approval",
    }
