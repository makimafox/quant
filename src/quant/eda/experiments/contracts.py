"""Versioned, hash-addressed experiment contracts.

These contracts describe inputs and permissions. They do not certify source truth,
PIT availability, statistical validity, or execution authorization by themselves.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
import hashlib
import json
import math
from typing import Any

SCHEMA_VERSION = "1.0.0"
PROVENANCE_STATES = {"UNKNOWN", "NOT_APPLICABLE", "UNVERIFIED", "VERIFIED"}
VALID_CLASSIFICATIONS = {
    "SYNTHETIC_SOFTWARE_TEST",
    "EXPLORATORY_DEVELOPMENT",
    "INDEPENDENT_VALIDATION",
    "PROSPECTIVE",
}


def _normalize(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        return _normalize(asdict(value))
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("canonical JSON object keys must be strings")
        return {key: _normalize(value[key]) for key in sorted(value)}
    if isinstance(value, (list, tuple)):
        return [_normalize(item) for item in value]
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("canonical timestamps must be timezone-aware")
        return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("canonical JSON cannot contain NaN or infinity")
        return value
    if value is None or isinstance(value, (str, int, bool)):
        return value
    raise TypeError(f"unsupported canonical JSON value: {type(value).__name__}")


def canonical_json(value: Any) -> str:
    """Canonical UTF-8 JSON: sorted keys, compact separators, finite numbers only."""
    return json.dumps(
        _normalize(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def content_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _required_text(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def _digest_or_none(value: str | None, name: str) -> None:
    if value is None:
        return
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(c not in "0123456789abcdef" for c in value)
    ):
        raise ValueError(f"{name} must be lowercase SHA-256 or None")


@dataclass(frozen=True)
class DatasetSnapshotContract:
    source_type: str
    source_identity: str | None
    namespace: str | None
    instrument_id: str | None
    interval: str | None
    observation_semantics: str
    schema_signature: str
    ordered_key_digest: str | None
    ordered_value_digest: str | None
    adapter_digest: str | None
    snapshot_id: str
    row_count: int
    date_bounds: tuple[str | None, str | None]
    acquisition_time: str | None
    acquisition_time_provenance: str
    acquisition_time_confidence: float | None
    access_time: str | None
    access_time_provenance: str
    access_time_confidence: float | None
    provenance_status: str
    provenance_confidence: float | None = None
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError("unsupported dataset snapshot schema version")
        _required_text(self.source_type, "source_type")
        _required_text(self.observation_semantics, "observation_semantics")
        _required_text(self.schema_signature, "schema_signature")
        _required_text(self.snapshot_id, "snapshot_id")
        _digest_or_none(self.schema_signature, "schema_signature")
        if self.schema_signature is None:
            raise ValueError("schema_signature must be a SHA-256 digest")
        if self.row_count < 0:
            raise ValueError("row_count must be nonnegative")
        if self.provenance_status not in PROVENANCE_STATES:
            raise ValueError("invalid provenance status")
        if (
            self.provenance_confidence is not None
            and not 0 <= self.provenance_confidence <= 1
        ):
            raise ValueError("provenance_confidence must be in [0,1]")
        for label in ("acquisition_time", "access_time"):
            stamp = getattr(self, label)
            confidence = getattr(self, f"{label}_confidence")
            provenance = getattr(self, f"{label}_provenance")
            if stamp is None:
                if confidence is not None or provenance not in PROVENANCE_STATES:
                    raise ValueError(
                        f"missing {label} must carry explicit status and no confidence"
                    )
            else:
                try:
                    parsed = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
                except (AttributeError, ValueError) as exc:
                    raise ValueError(f"{label} must be an ISO timestamp") from exc
                if parsed.tzinfo is None or provenance not in PROVENANCE_STATES:
                    raise ValueError(
                        f"{label} requires timezone and explicit provenance status"
                    )
                if confidence is not None and not 0 <= confidence <= 1:
                    raise ValueError(f"{label}_confidence must be in [0,1]")
                if provenance == "VERIFIED" and confidence is None:
                    raise ValueError(
                        f"verified {label} requires an explicit confidence value"
                    )
                object.__setattr__(
                    self,
                    label,
                    parsed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
                )
        for field in ("ordered_key_digest", "ordered_value_digest", "adapter_digest"):
            _digest_or_none(getattr(self, field), field)
        if len(self.date_bounds) != 2:
            raise ValueError("date_bounds must contain start and end or nulls")
        if any(
            value is not None and not isinstance(value, str)
            for value in self.date_bounds
        ):
            raise ValueError("date_bounds must be ISO date/timestamp strings or null")
        if self.date_bounds[0] is not None and self.date_bounds[1] is not None:
            start, end = (
                _parse_boundary(self.date_bounds[0]),
                _parse_boundary(self.date_bounds[1]),
            )
            if type(start) is not type(end) or start > end:
                raise ValueError(
                    "date_bounds must be ordered and use the same date/timestamp form"
                )
            if isinstance(start, datetime):
                object.__setattr__(
                    self,
                    "date_bounds",
                    tuple(
                        stamp.astimezone(timezone.utc)
                        .isoformat()
                        .replace("+00:00", "Z")
                        for stamp in (start, end)
                    ),
                )

    @property
    def input_signature(self) -> str:
        return content_sha256(self)


@dataclass(frozen=True)
class TargetContract:
    task: str
    target_id: str
    formula: str
    target_kind: str
    units: str
    horizons: tuple[int, ...]
    horizon_unit: str
    origin_semantics: str
    target_interval_semantics: str
    native_observation_order: str
    maturity_rule: str
    leakage_constraints: tuple[str, ...]
    source_fingerprint: str | None
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError("unsupported target contract schema version")
        for name in (
            "task",
            "target_id",
            "formula",
            "target_kind",
            "units",
            "horizon_unit",
            "origin_semantics",
            "target_interval_semantics",
            "native_observation_order",
            "maturity_rule",
        ):
            _required_text(getattr(self, name), name)
        if self.target_kind not in {
            "variance",
            "volatility",
            "return",
            "risk_event",
            "other",
        }:
            raise ValueError("unsupported target_kind")
        if not self.horizons or any(
            isinstance(h, bool) or not isinstance(h, int) or h <= 0
            for h in self.horizons
        ):
            raise ValueError("horizons must be positive integers")
        if len(set(self.horizons)) != len(self.horizons):
            raise ValueError("horizons must be unique")
        if not self.leakage_constraints or any(
            not item.strip() for item in self.leakage_constraints
        ):
            raise ValueError("leakage_constraints must be explicit")
        _digest_or_none(self.source_fingerprint, "source_fingerprint")


@dataclass(frozen=True)
class FeatureSetContract:
    feature_ids: tuple[str, ...]
    registry_digest: str
    definitions: tuple[dict[str, Any], ...]
    applicable_assets: tuple[str, ...]
    source_lineage: tuple[str, ...]
    fold_local_transformations: tuple[str, ...]
    missing_data_policy: str
    clipping_policy: str
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError("unsupported feature set schema version")
        if not self.feature_ids or any(not item for item in self.feature_ids):
            raise ValueError("feature_ids must be nonempty")
        if len(set(self.feature_ids)) != len(self.feature_ids):
            raise ValueError(
                "feature_ids must be unique; horizon readiness rows are not feature IDs"
            )
        for text in (self.missing_data_policy, self.clipping_policy):
            _required_text(text, "feature policy")
        _digest_or_none(self.registry_digest, "registry_digest")
        if self.registry_digest is None:
            raise ValueError("registry_digest is required")
        by_id = {
            item.get("feature_id")
            for item in self.definitions
            if isinstance(item, dict)
        }
        if len(by_id) != len(self.definitions) or by_id != set(self.feature_ids):
            raise ValueError(
                "definitions must contain exactly one definition for each unique feature_id"
            )
        for definition in self.definitions:
            for field in (
                "formula",
                "version",
                "formula_sha256",
                "lookback",
                "lag",
                "availability_assumption",
                "source_lineage",
                "fold_local_transform",
                "missing_policy",
                "clipping_policy",
            ):
                if field not in definition:
                    raise ValueError(f"feature definition missing {field}")
            _digest_or_none(definition["formula_sha256"], "formula_sha256")
            for field in (
                "formula",
                "version",
                "availability_assumption",
                "fold_local_transform",
                "missing_policy",
                "clipping_policy",
            ):
                _required_text(definition[field], f"feature.{field}")
            if (
                hashlib.sha256(definition["formula"].encode("utf-8")).hexdigest()
                != definition["formula_sha256"]
            ):
                raise ValueError(
                    "feature formula hash does not match its exact formula text"
                )
            if (
                isinstance(definition["lookback"], bool)
                or not isinstance(definition["lookback"], int)
                or definition["lookback"] < 0
                or isinstance(definition["lag"], bool)
                or not isinstance(definition["lag"], int)
            ):
                raise ValueError(
                    "feature lookback must be nonnegative and lag must be an integer"
                )
            canonical_json(definition)


@dataclass(frozen=True)
class SplitContract:
    split_id: str
    folds: tuple[dict[str, Any], ...]
    fold_membership_digest: str
    purge_observations: int
    embargo_observations: int
    provenance: str
    inner_split_contract_digest: str | None = None
    outer_split_contract_digest: str | None = None
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError("unsupported split contract schema version")
        _required_text(self.split_id, "split_id")
        _digest_or_none(self.fold_membership_digest, "fold_membership_digest")
        _digest_or_none(self.inner_split_contract_digest, "inner_split_contract_digest")
        _digest_or_none(self.outer_split_contract_digest, "outer_split_contract_digest")
        if (
            not self.folds
            or self.purge_observations < 0
            or self.embargo_observations < 0
        ):
            raise ValueError("split requires folds and nonnegative purge/embargo")
        if len({fold.get("fold_id") for fold in self.folds}) != len(self.folds):
            raise ValueError("fold_id values must be unique")
        if self.fold_membership_digest is None:
            raise ValueError("fold membership digest is required")
        previous_validation_end = None
        previous_train_end = None
        canonical_folds = []
        for i, fold in enumerate(self.folds):
            required = {
                "fold_id",
                "train_start",
                "train_end",
                "validation_start",
                "validation_end",
                "train_key_digest",
                "validation_key_digest",
            }
            if not required.issubset(fold):
                raise ValueError(
                    f"fold {i} missing required boundary or membership fields"
                )
            _digest_or_none(fold["train_key_digest"], "train_key_digest")
            _digest_or_none(fold["validation_key_digest"], "validation_key_digest")
            train_start = _parse_boundary(fold["train_start"])
            train_end = _parse_boundary(fold["train_end"])
            validation_start = _parse_boundary(fold["validation_start"])
            validation_end = _parse_boundary(fold["validation_end"])
            if not (
                type(train_start)
                is type(train_end)
                is type(validation_start)
                is type(validation_end)
            ):
                raise ValueError(
                    "all boundaries within a fold must use consistent date or timestamp types"
                )
            if previous_validation_end is not None and type(
                validation_start
            ) is not type(previous_validation_end):
                raise ValueError(
                    "all folds must use consistent date or timestamp boundary types"
                )
            if previous_train_end is not None and train_end < previous_train_end:
                raise ValueError("walk-forward training end must be nondecreasing")
            if not train_start <= train_end < validation_start <= validation_end:
                raise ValueError(
                    f"fold {i} training and validation boundaries overlap or lack purge gap"
                )
            if (
                previous_validation_end is not None
                and validation_start <= previous_validation_end
            ):
                raise ValueError(
                    "validation fold boundaries must be strictly chronological and nonoverlapping"
                )
            previous_validation_end = validation_end
            previous_train_end = train_end
            canonical_fold = dict(fold)
            for name, boundary in (
                ("train_start", train_start),
                ("train_end", train_end),
                ("validation_start", validation_start),
                ("validation_end", validation_end),
            ):
                canonical_fold[name] = (
                    boundary.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
                    if isinstance(boundary, datetime)
                    else boundary.isoformat()
                )
            canonical_folds.append(canonical_fold)
        object.__setattr__(self, "folds", tuple(canonical_folds))


def _parse_boundary(value: Any) -> date | datetime:
    if not isinstance(value, str):
        raise ValueError(
            "fold boundaries must be ISO date or timezone-aware timestamp strings"
        )
    try:
        parsed = (
            datetime.fromisoformat(value.replace("Z", "+00:00"))
            if "T" in value
            else date.fromisoformat(value)
        )
    except ValueError as exc:
        raise ValueError(
            "fold boundaries must be ISO date or timezone-aware timestamp strings"
        ) from exc
    if isinstance(parsed, datetime) and parsed.tzinfo is None:
        raise ValueError("fold timestamp boundaries must be timezone-aware")
    return parsed


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    role: str
    feature_contract_sha256: str
    configuration: dict[str, Any]
    random_seeds: tuple[int, ...]
    environment_fingerprint: str
    fit_restrictions: tuple[str, ...]
    code_digest: str
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError("unsupported model spec schema version")
        _required_text(self.model_id, "model_id")
        if self.role not in {"baseline", "candidate", "synthetic_fixture"}:
            raise ValueError("invalid model role")
        if not self.random_seeds or any(
            isinstance(seed, bool) or not isinstance(seed, int)
            for seed in self.random_seeds
        ):
            raise ValueError("random_seeds must be an explicit nonempty integer tuple")
        canonical_json(self.configuration)
        for name in (
            "feature_contract_sha256",
            "environment_fingerprint",
            "code_digest",
        ):
            _digest_or_none(getattr(self, name), name)
            if getattr(self, name) is None:
                raise ValueError(f"{name} is required")
        if len(set(self.random_seeds)) != len(self.random_seeds):
            raise ValueError("random_seeds must be unique")


@dataclass(frozen=True)
class MetricSpec:
    metric_id: str
    formula: str
    target_only_constant: str
    target_units: str
    prediction_units: str
    variance_floor: float | None
    clipping_rule: str
    key_columns: tuple[str, ...]
    row_or_aggregate: str
    fold_weighting: str
    paired_comparison: str
    uncertainty_method: str
    rng_seed: int | None = None
    rng_stream_order: str | None = None
    block_size: int | None = None
    resampling_order: str | None = None
    percentile_method: str | None = None
    float_precision: str = "IEEE-754 binary64"
    serialization: str = "canonical-json UTF-8"
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError("unsupported metric spec schema version")
        _required_text(self.metric_id, "metric_id")
        for name in (
            "formula",
            "target_only_constant",
            "target_units",
            "prediction_units",
            "clipping_rule",
            "fold_weighting",
            "paired_comparison",
            "uncertainty_method",
            "float_precision",
            "serialization",
        ):
            _required_text(getattr(self, name), name)
        if not self.key_columns or len(set(self.key_columns)) != len(self.key_columns):
            raise ValueError("metric key_columns must be unique and nonempty")
        if self.row_or_aggregate not in {"row", "aggregate"}:
            raise ValueError("row_or_aggregate must be row or aggregate")
        if self.variance_floor is not None and self.variance_floor <= 0:
            raise ValueError("variance_floor must be positive")
        if self.uncertainty_method.lower() != "none":
            if (
                self.rng_seed is None
                or not self.rng_stream_order
                or not self.resampling_order
                or not self.percentile_method
            ):
                raise ValueError(
                    "uncertainty procedure must freeze RNG, resampling order, and percentile method"
                )
            if self.block_size is None or self.block_size <= 0:
                raise ValueError("uncertainty procedure requires positive block_size")


@dataclass(frozen=True)
class ExperimentPlan:
    dataset: DatasetSnapshotContract
    target: TargetContract
    features: FeatureSetContract
    split: SplitContract
    models: tuple[ModelSpec, ...]
    metric: MetricSpec
    hypothesis: str
    research_budget: dict[str, Any]
    research_phase: str
    permitted_operations: tuple[str, ...]
    stop_conditions: tuple[str, ...]
    author_id: str
    created_at: str
    supersedes_plan_sha256: str | None = None
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError("unsupported experiment plan schema version")
        for field in ("hypothesis", "research_phase", "author_id"):
            _required_text(getattr(self, field), field)
        if not self.models or not self.research_budget or not self.stop_conditions:
            raise ValueError(
                "plan requires models, bounded research_budget, and stop_conditions"
            )
        if len({model.model_id for model in self.models}) != len(self.models):
            raise ValueError("model_id values must be unique")
        if not self.permitted_operations:
            raise ValueError("permitted_operations must be explicit")
        if any(
            not item.strip()
            for item in self.permitted_operations + self.stop_conditions
        ):
            raise ValueError(
                "permitted operations and stop conditions cannot contain blank values"
            )
        canonical_json(self.research_budget)
        if (
            self.dataset.provenance_status == "VERIFIED"
            and self.dataset.source_type == "SYNTHETIC"
        ):
            raise ValueError(
                "synthetic provenance cannot be upgraded to VERIFIED source truth"
            )
        feature_digest = content_sha256(self.features)
        if (
            self.metric.target_units != self.target.units
            or self.metric.prediction_units != self.target.units
        ):
            raise ValueError(
                "metric target/prediction units must match target units; variance and volatility differ"
            )
        if any(
            model.feature_contract_sha256 != feature_digest for model in self.models
        ):
            raise ValueError(
                "every ModelSpec must reference the content hash of the frozen FeatureSetContract"
            )
        _digest_or_none(self.supersedes_plan_sha256, "supersedes_plan_sha256")
        # Parse canonical UTC timestamp; store canonical form on the immutable instance.
        stamp = datetime.fromisoformat(self.created_at.replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            raise ValueError("created_at must be timezone-aware")
        object.__setattr__(
            self,
            "created_at",
            stamp.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
        )

    def to_dict(self) -> dict[str, Any]:
        return _normalize(self)

    @property
    def plan_sha256(self) -> str:
        return content_sha256(self.to_dict())


@dataclass(frozen=True)
class ExperimentRun:
    """Immutable output record for exactly one frozen plan."""

    run_id: str
    plan_sha256: str
    dataset_input_signature: str
    source_code_digests: dict[str, str]
    environment_fingerprint: str
    started_at: str
    completed_at: str | None
    event_log_sha256: str
    output_identities: tuple[dict[str, Any], ...]
    status: str
    classification: str
    failures: tuple[dict[str, Any], ...]
    reviewer_verdict: str | None
    decision: str
    numerical_certification_status: str
    provenance_caveats: tuple[str, ...]
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        for field in ("run_id", "decision", "numerical_certification_status"):
            _required_text(getattr(self, field), field)
        for field in (
            "plan_sha256",
            "dataset_input_signature",
            "environment_fingerprint",
            "event_log_sha256",
        ):
            _digest_or_none(getattr(self, field), field)
            if getattr(self, field) is None:
                raise ValueError(f"{field} is required")
        if self.status not in {
            "RUNNING",
            "COMPLETED",
            "STOPPED",
            "FAILED",
            "QUARANTINED",
        }:
            raise ValueError("invalid ExperimentRun status")
        if self.classification not in VALID_CLASSIFICATIONS:
            raise ValueError("invalid experiment research classification")
        if not self.source_code_digests:
            raise ValueError("ExperimentRun must record source file content digests")
        if self.status == "RUNNING" and self.completed_at is not None:
            raise ValueError("running ExperimentRun cannot have completed_at")
        if (
            self.status in {"COMPLETED", "STOPPED", "FAILED", "QUARANTINED"}
            and self.completed_at is None
        ):
            raise ValueError("terminal ExperimentRun requires completed_at")
        for name, digest in self.source_code_digests.items():
            _required_text(name, "source code path")
            _digest_or_none(digest, "source code digest")
        for stamp in (self.started_at, self.completed_at):
            if stamp is None:
                continue
            parsed = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                raise ValueError("ExperimentRun timestamps must be timezone-aware")
