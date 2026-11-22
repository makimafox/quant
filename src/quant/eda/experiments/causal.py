"""Causal preparation gates for deterministic synthetic-only training fixtures."""

from __future__ import annotations

from datetime import datetime
import math
from typing import Any

from .contracts import ExperimentPlan, canonical_json, content_sha256
from .synthetic import FixtureGateFailure


SYNTHETIC_RAW_SCHEMA = {
    "fields": ["key.observation_index", "observed_at", "available_at", "return"],
    "types": [
        "integer",
        "timezone-aware timestamp",
        "timezone-aware timestamp",
        "finite float64",
    ],
}
SYNTHETIC_RAW_SCHEMA_SHA256 = content_sha256(SYNTHETIC_RAW_SCHEMA)
FEATURE_FORMULA = "mean_squared_return_window_through_origin"
TARGET_FORMULA = "sum_squared_return_next_h"
FOLD_MEMBERSHIP_DIGEST_SCHEMA = "synthetic_causal_fold_membership_v1"
OUTER_SPLIT_DIGEST_SCHEMA = "synthetic_causal_outer_split_v1"
INNER_SPLIT_DIGEST_SCHEMA = "synthetic_causal_inner_split_v1"


def _timestamp(value: Any, *, label: str, key: Any) -> datetime:
    if not isinstance(value, str) or "T" not in value:
        raise FixtureGateFailure(
            f"{label} needs an explicit timestamp, not a date label; key={key}",
            gate="CLOCK_UNVERIFIED",
        )
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise FixtureGateFailure(
            f"invalid {label} timestamp; key={key}", gate="CLOCK_INVALID"
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise FixtureGateFailure(
            f"{label} timestamp must be timezone-aware; key={key}",
            gate="CLOCK_UNVERIFIED",
        )
    return parsed


def validate_synthetic_snapshot(
    plan: ExperimentPlan, rows: list[dict[str, Any]]
) -> dict[str, Any]:
    """Check the frozen raw fixture before constructing any feature or target."""
    dataset = plan.dataset
    if dataset.source_type != "SYNTHETIC" or dataset.provenance_status == "VERIFIED":
        raise FixtureGateFailure(
            "causal adapter accepts only explicitly synthetic, unverified fixture inputs",
            gate="SYNTHETIC_SOURCE",
        )
    if dataset.schema_signature != SYNTHETIC_RAW_SCHEMA_SHA256:
        raise FixtureGateFailure(
            "raw fixture schema differs from frozen contract", gate="SCHEMA_FINGERPRINT"
        )
    if not isinstance(rows, list) or not rows or len(rows) != dataset.row_count:
        raise FixtureGateFailure(
            "raw fixture row count differs from frozen dataset snapshot",
            gate="ROW_COUNT",
        )
    expected_fields = {"key", "observed_at", "available_at", "return"}
    keys = []
    times = []
    for position, row in enumerate(rows):
        if not isinstance(row, dict) or set(row) != expected_fields:
            raise FixtureGateFailure(
                f"raw fixture schema mismatch at row {position}",
                gate="SCHEMA_FINGERPRINT",
            )
        key = row["key"]
        if not isinstance(key, dict) or set(key) != {"observation_index"}:
            raise FixtureGateFailure(
                f"raw key schema mismatch at row {position}", gate="KEY_SCHEMA"
            )
        index = key["observation_index"]
        if isinstance(index, bool) or not isinstance(index, int) or index != position:
            raise FixtureGateFailure(
                f"raw observation keys must be contiguous and ordered at row {position}",
                gate="KEY_FINGERPRINT",
            )
        value = row["return"]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise FixtureGateFailure(
                f"raw return must be finite at key={key}", gate="RAW_VALUE_SUPPORT"
            )
        observed_at = _timestamp(row["observed_at"], label="observed_at", key=key)
        available_at = _timestamp(row["available_at"], label="available_at", key=key)
        if available_at > observed_at:
            raise FixtureGateFailure(
                f"observation unavailable at its declared origin; key={key}",
                gate="FUTURE_FEATURE",
            )
        if times and (observed_at <= times[-1] or available_at < times[-1]):
            raise FixtureGateFailure(
                f"raw observation clocks are not strictly ordered; key={key}",
                gate="CLOCK_ORDER",
            )
        keys.append(key)
        times.append(observed_at)
    if len({canonical_json(key) for key in keys}) != len(keys):
        raise FixtureGateFailure(
            "raw observation keys are duplicated", gate="KEY_UNIQUENESS"
        )
    if content_sha256(keys) != dataset.ordered_key_digest:
        raise FixtureGateFailure(
            "ordered raw keys differ from frozen dataset digest", gate="KEY_FINGERPRINT"
        )
    if content_sha256(rows) != dataset.ordered_value_digest:
        raise FixtureGateFailure(
            "raw fixture values differ from frozen dataset digest",
            gate="VALUE_FINGERPRINT",
        )
    if plan.target.source_fingerprint != dataset.ordered_value_digest:
        raise FixtureGateFailure(
            "target source fingerprint differs from frozen raw snapshot",
            gate="TARGET_SOURCE",
        )
    return {
        "row_count": len(rows),
        "ordered_key_digest": dataset.ordered_key_digest,
        "ordered_value_digest": dataset.ordered_value_digest,
        "schema_signature": dataset.schema_signature,
        "first_observed_at": rows[0]["observed_at"],
        "last_observed_at": rows[-1]["observed_at"],
    }


def construct_synthetic_causal_arrays(
    plan: ExperimentPlan, rows: list[dict[str, Any]]
) -> dict[str, Any]:
    """Construct supported rolling-variance features and future variance labels.

    Call only after the frozen plan has been explicitly approved. This helper
    revalidates the raw fingerprint before touching target values.
    """
    snapshot = validate_synthetic_snapshot(plan, rows)
    if len(plan.target.horizons) != 1 or plan.target.formula != TARGET_FORMULA:
        raise FixtureGateFailure(
            "unsupported frozen synthetic target formula/horizon",
            gate="TARGET_CONTRACT",
        )
    horizon = plan.target.horizons[0]
    if (
        plan.target.target_kind != "variance"
        or plan.target.units != "synthetic_variance"
    ):
        raise FixtureGateFailure(
            "synthetic target must use variance kind and units", gate="UNIT_MISMATCH"
        )
    if len(plan.features.definitions) != 1:
        raise FixtureGateFailure(
            "causal fixture supports one exact feature definition",
            gate="FEATURE_CONTRACT",
        )
    definition = plan.features.definitions[0]
    if (
        definition["feature_id"] != "rolling_mean_squared_return"
        or definition["formula"] != FEATURE_FORMULA
        or definition["lag"] != 0
        or definition["availability_assumption"] != "available_at<=origin_time"
    ):
        raise FixtureGateFailure(
            "feature identity, formula, lag or availability differs from supported contract",
            gate="FEATURE_CONTRACT",
        )
    lookback = definition["lookback"]
    if isinstance(lookback, bool) or not isinstance(lookback, int) or lookback <= 0:
        raise FixtureGateFailure(
            "feature lookback must be a positive integer", gate="FEATURE_CONTRACT"
        )
    folds = plan.split.folds
    if len(folds) != 1:
        raise FixtureGateFailure(
            "synthetic causal acceptance fixture expects one frozen outer fold",
            gate="SPLIT_CONTRACT",
        )
    fold = folds[0]
    train_origins = list(fold.get("train_origin_indices", ()))
    purge_origins = list(fold.get("purge_origin_indices", ()))
    validation_origins = list(fold.get("validation_origin_indices", ()))
    inner_train = list(fold.get("inner_train_origin_indices", ()))
    inner_purge = list(fold.get("inner_purge_origin_indices", ()))
    inner_validation = list(fold.get("inner_validation_origin_indices", ()))
    if (
        not train_origins
        or not validation_origins
        or not inner_train
        or not inner_validation
    ):
        raise FixtureGateFailure(
            "split contract lacks explicit train, purge, validation and inner boundaries",
            gate="SPLIT_CONTRACT",
        )
    all_partitions = (
        train_origins,
        purge_origins,
        validation_origins,
        inner_train,
        inner_purge,
        inner_validation,
    )
    for part in all_partitions:
        if (
            any(isinstance(i, bool) or not isinstance(i, int) for i in part)
            or len(part) != len(set(part))
            or part != sorted(part)
        ):
            raise FixtureGateFailure(
                "split indices must be unique, integer and strictly ordered",
                gate="SPLIT_ORDER",
            )
    boundary_indices = (
        ("train_start", train_origins[0]),
        ("train_end", train_origins[-1]),
        ("validation_start", validation_origins[0]),
        ("validation_end", validation_origins[-1]),
    )
    for boundary_name, row_index in boundary_indices:
        boundary = _timestamp(
            fold.get(boundary_name),
            label=boundary_name,
            key={"observation_index": row_index},
        )
        observed = _timestamp(
            rows[row_index]["observed_at"],
            label="observed_at",
            key=rows[row_index]["key"],
        )
        if boundary != observed:
            raise FixtureGateFailure(
                f"frozen {boundary_name} does not match fold origin key",
                gate="FOLD_BOUNDARY_MISMATCH",
            )
    if plan.split.purge_observations < horizon or len(purge_origins) < horizon:
        raise FixtureGateFailure(
            "outer purge is shorter than the frozen target horizon",
            gate="PURGE_TOO_SHORT",
        )
    if len(inner_purge) < horizon:
        raise FixtureGateFailure(
            "inner purge is shorter than the frozen target horizon",
            gate="PURGE_TOO_SHORT",
        )
    if plan.split.embargo_observations != 0:
        raise FixtureGateFailure(
            "nonzero embargo is unsupported by the single-fold synthetic contract",
            gate="EMBARGO_UNSUPPORTED",
        )

    eligible = list(range(lookback - 1, len(rows) - horizon))
    eligible_set = set(eligible)
    partitions = (train_origins, purge_origins, validation_origins)
    if any(
        any(isinstance(i, bool) or not isinstance(i, int) for i in part)
        for part in partitions
    ):
        raise FixtureGateFailure(
            "split indices must be integers", gate="SPLIT_CONTRACT"
        )
    if any(not set(part).issubset(eligible_set) for part in partitions):
        raise FixtureGateFailure(
            "split includes an ineligible origin", gate="SPLIT_CONTRACT"
        )
    if (
        set(train_origins) & set(purge_origins)
        or set(train_origins) & set(validation_origins)
        or set(purge_origins) & set(validation_origins)
    ):
        raise FixtureGateFailure(
            "outer train, purge and validation origins overlap", gate="SPLIT_OVERLAP"
        )
    if (
        train_origins != sorted(train_origins)
        or purge_origins != sorted(purge_origins)
        or validation_origins != sorted(validation_origins)
    ):
        raise FixtureGateFailure(
            "split origin lists must be ordered", gate="SPLIT_ORDER"
        )
    if max(train_origins) + horizon >= min(validation_origins):
        raise FixtureGateFailure(
            "training target interval overlaps validation origin", gate="LABEL_OVERLAP"
        )
    expected_purge = list(range(max(train_origins) + 1, min(validation_origins)))
    required_purge = max(horizon, plan.split.purge_observations)
    if purge_origins != expected_purge or len(purge_origins) != required_purge:
        raise FixtureGateFailure(
            "outer purge indices do not exactly match the frozen chronological gap",
            gate="PURGE_MISMATCH",
        )
    if fold.get("train_key_digest") != content_sha256(
        [rows[i]["key"] for i in train_origins]
    ):
        raise FixtureGateFailure(
            "outer training key digest differs from raw row identities",
            gate="FOLD_KEY_DIGEST",
        )
    if fold.get("validation_key_digest") != content_sha256(
        [rows[i]["key"] for i in validation_origins]
    ):
        raise FixtureGateFailure(
            "outer validation key digest differs from raw row identities",
            gate="FOLD_KEY_DIGEST",
        )
    if not set(train_origins + purge_origins + validation_origins).issubset(
        set(eligible)
    ):
        raise FixtureGateFailure(
            "outer split membership invalid", gate="SPLIT_CONTRACT"
        )
    if not set(inner_train + inner_purge + inner_validation).issubset(
        set(train_origins)
    ):
        raise FixtureGateFailure(
            "inner split must be a subset of outer training origins",
            gate="SPLIT_LEAKAGE",
        )
    if (
        set(inner_train) & set(inner_purge)
        or set(inner_train) & set(inner_validation)
        or set(inner_purge) & set(inner_validation)
    ):
        raise FixtureGateFailure(
            "inner train, purge and validation origins overlap", gate="SPLIT_OVERLAP"
        )
    if max(inner_train) + horizon >= min(inner_validation):
        raise FixtureGateFailure(
            "inner training target interval overlaps inner validation origin",
            gate="LABEL_OVERLAP",
        )
    expected_inner_purge = list(range(max(inner_train) + 1, min(inner_validation)))
    if inner_purge != expected_inner_purge or len(inner_purge) != required_purge:
        raise FixtureGateFailure(
            "inner purge indices do not exactly match the frozen chronological gap",
            gate="PURGE_MISMATCH",
        )
    inner_membership = {
        "fold_id": fold["fold_id"],
        "train_keys": [rows[i]["key"] for i in inner_train],
        "purge_keys": [rows[i]["key"] for i in inner_purge],
        "validation_keys": [rows[i]["key"] for i in inner_validation],
    }
    outer_membership = {
        "fold_id": fold["fold_id"],
        "train_keys": [rows[i]["key"] for i in train_origins],
        "purge_keys": [rows[i]["key"] for i in purge_origins],
        "validation_keys": [rows[i]["key"] for i in validation_origins],
    }
    frozen_membership = [
        {
            "fold_id": fold["fold_id"],
            "outer": outer_membership,
            "inner": inner_membership,
        }
    ]
    if plan.split.fold_membership_digest != content_sha256(
        {"schema": FOLD_MEMBERSHIP_DIGEST_SCHEMA, "folds": frozen_membership}
    ):
        raise FixtureGateFailure(
            "aggregate fold membership digest differs from raw row identities",
            gate="FOLD_MEMBERSHIP_DIGEST",
        )
    if plan.split.outer_split_contract_digest is not None:
        outer_contract = {
            "schema": OUTER_SPLIT_DIGEST_SCHEMA,
            "folds": [
                {
                    "fold_id": fold["fold_id"],
                    "train_start": fold["train_start"],
                    "train_end": fold["train_end"],
                    "validation_start": fold["validation_start"],
                    "validation_end": fold["validation_end"],
                    "purge_observations": plan.split.purge_observations,
                    "embargo_observations": plan.split.embargo_observations,
                    "membership": outer_membership,
                }
            ],
        }
        if plan.split.outer_split_contract_digest != content_sha256(outer_contract):
            raise FixtureGateFailure(
                "outer split contract digest differs from validated boundaries/membership",
                gate="OUTER_SPLIT_DIGEST",
            )
    if plan.split.inner_split_contract_digest is not None:
        inner_contract = {
            "schema": INNER_SPLIT_DIGEST_SCHEMA,
            "horizon": horizon,
            "purge_observations": plan.split.purge_observations,
            "membership": [inner_membership],
        }
        if plan.split.inner_split_contract_digest != content_sha256(inner_contract):
            raise FixtureGateFailure(
                "inner split contract digest differs from validated membership",
                gate="INNER_SPLIT_DIGEST",
            )

    values = [float(row["return"]) for row in rows]
    features, targets, keys = [], [], []
    origin_to_position = {}
    for origin in eligible:
        origin_time = _timestamp(
            rows[origin]["observed_at"], label="origin_time", key=rows[origin]["key"]
        )
        start = origin - lookback + 1
        for feature_index in range(start, origin + 1):
            available = _timestamp(
                rows[feature_index]["available_at"],
                label="available_at",
                key=rows[feature_index]["key"],
            )
            if available > origin_time:
                raise FixtureGateFailure(
                    "feature information arrives after its origin",
                    gate="FUTURE_FEATURE",
                )
        features.append(
            [sum(values[i] ** 2 for i in range(start, origin + 1)) / lookback]
        )
        targets.append(
            sum(values[i] ** 2 for i in range(origin + 1, origin + horizon + 1))
        )
        keys.append(
            {
                "observation_index": origin,
                "target_end_index": origin + horizon,
                "fold_id": fold["fold_id"],
                "horizon": horizon,
            }
        )
        origin_to_position[origin] = len(keys) - 1

    train_positions = [origin_to_position[i] for i in train_origins]
    validation_positions = [origin_to_position[i] for i in validation_origins]
    inner_folds = [
        (
            [origin_to_position[i] for i in inner_train],
            [origin_to_position[i] for i in inner_validation],
        )
    ]
    trace = {
        "classification": "SYNTHETIC_SOFTWARE_VALIDATION",
        "dataset_snapshot": snapshot,
        "feature_id": definition["feature_id"],
        "feature_formula": definition["formula"],
        "feature_lookback": lookback,
        "feature_lag": definition["lag"],
        "availability_rule": "available_at<=origin_time",
        "target_formula": plan.target.formula,
        "target_kind": plan.target.target_kind,
        "target_units": plan.target.units,
        "horizon": horizon,
        "eligible_origin_count": len(eligible),
        "outer_train_origins": train_origins,
        "outer_purge_origins": purge_origins,
        "outer_validation_origins": validation_origins,
        "max_train_label_end_index": max(train_origins) + horizon,
        "first_validation_origin_index": min(validation_origins),
        "inner_train_origins": inner_train,
        "inner_purge_origins": inner_purge,
        "inner_validation_origins": inner_validation,
        "training_only_transform_fit": True,
    }
    return {
        "features": features,
        "targets": targets,
        "keys": keys,
        "train_indices": train_positions,
        "validation_indices": validation_positions,
        "inner_folds": inner_folds,
        "trace": trace,
    }
