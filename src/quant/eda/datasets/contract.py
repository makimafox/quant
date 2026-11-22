"""Inspectable dataset contract with an explicitly gated engineering-demo mode."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
from typing import Any

import numpy as np
import pandas as pd

from quant.eda.datasets.readiness import verify_readiness_evidence
from quant.eda.features.registry import (
    FEATURE_REGISTRY,
    FEATURE_REGISTRY_VERSION,
    feature_catalog,
)

CONTRACT_VERSION = "1.6.0"
SUPPORTED_CONTRACT_VERSIONS = {
    "1.0.0",
    "1.1.0",
    "1.2.0",
    "1.3.0",
    "1.4.0",
    "1.5.0",
    CONTRACT_VERSION,
}
RESEARCH_CLASSIFICATIONS = {
    "SYNTHETIC_TEST",
    "UNVERIFIED_EXPLORATORY_REAL",
    "VERIFIED_PIT",
}
DEMO_WARNING = "NOT VALIDATED / NOT FOR TRADING"
EXPLORATORY_WARNING = "UNVERIFIED_EXPLORATORY_REAL / NOT VALIDATED / NOT FOR TRADING"
TEMPORAL_METADATA = (
    "decision_time",
    "feature_available_at",
    "target_end_time",
    "label_available_at",
)
IDENTITY_METADATA = ("instrument_id", "source_id")
EVENT_INTERVAL_METADATA = ("event_start_time", "event_end_time")
ROW_RUN_METADATA = ("target_horizon_observations", "run_id", "config_version")


def _row_metadata_schema(mode: str) -> dict[str, Any]:
    exploratory = mode == "exploratory_unverified"
    required = [
        *IDENTITY_METADATA,
        *(
            ("observation_date", "timing_status")
            if exploratory
            else (*TEMPORAL_METADATA, *EVENT_INTERVAL_METADATA)
        ),
        *ROW_RUN_METADATA,
    ]
    return {
        "required_per_row": required,
        "event_interval_semantics": (
            "UNKNOWN; no event timestamps inferred from observation labels"
            if exploratory
            else "explicit [event_start_time, event_end_time] interval; end is no later than decision_time"
        ),
        "exploratory_clock_status": "UNVERIFIED_OBSERVATION_LABEL"
        if exploratory
        else None,
    }


def _validated_row_horizon(metadata: pd.DataFrame) -> pd.Series:
    raw = metadata["target_horizon_observations"]
    is_boolean = raw.map(lambda value: isinstance(value, (bool, np.bool_)))
    horizon = pd.to_numeric(raw, errors="coerce")
    if (
        is_boolean.any()
        or horizon.isna().any()
        or (horizon <= 0).any()
        or (horizon % 1 != 0).any()
        or horizon.nunique() != 1
    ):
        raise ValueError(
            "target_horizon_observations must be one positive integer horizon for the dataset"
        )
    return horizon.astype("int64")


def _feature_registry_snapshot(feature_columns: list[str]) -> dict[str, Any]:
    catalog = feature_catalog()
    catalog_bytes = json.dumps(
        catalog, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    catalog_by_id = {item["feature_id"]: item for item in catalog}
    registered = [
        feature_id for feature_id in feature_columns if feature_id in catalog_by_id
    ]
    return {
        "version": FEATURE_REGISTRY_VERSION,
        "catalog_sha256": hashlib.sha256(catalog_bytes).hexdigest(),
        "feature_columns": feature_columns,
        "registered_feature_columns": registered,
        "unregistered_feature_columns": [
            feature_id
            for feature_id in feature_columns
            if feature_id not in catalog_by_id
        ],
        "catalog": catalog,
    }


def _derive_research_classification(
    mode: str,
    metadata: pd.DataFrame,
    provenance: dict[str, Any],
    readiness: dict[str, Any],
) -> str:
    """Classify from the dataset's observed lineage and verified evidence, never mode alone."""
    sources = metadata["source_id"].astype(str).str.lower()
    instruments = metadata["instrument_id"].astype(str).str.upper()
    if mode == "validated":
        if readiness.get("status") != "VERIFIED_PIT_TRAINABLE":
            raise PermissionError(
                "VERIFIED_PIT classification requires fully verified PIT readiness evidence"
            )
        return "VERIFIED_PIT"
    if mode == "engineering_demo":
        source = provenance.get("source", {})
        synthetic_metadata = all("SYNTHETIC" in value for value in instruments) and all(
            any(token in value for token in ("synthetic", "fixture"))
            for value in sources
        )
        provenance_source_id = (
            source.get("source_id") if isinstance(source, dict) else None
        )
        synthetic_source_evidence = not source or (
            isinstance(source, dict)
            and source.get("status") == "SYNTHETIC_ONLY"
            and isinstance(provenance_source_id, str)
            and bool(provenance_source_id)
            and all(provenance_source_id.lower() in value for value in sources)
        )
        synthetic_lineage = synthetic_metadata and synthetic_source_evidence
        if not synthetic_lineage:
            raise ValueError(
                "SYNTHETIC_TEST requires explicit synthetic source lineage and synthetic instrument metadata"
            )
        return "SYNTHETIC_TEST"
    if mode == "exploratory_unverified":
        evidence = provenance.get("evidence", {})
        source_label = str(evidence.get("source_label", "")).lower()
        source_hash = evidence.get("source_file_sha256")
        origin = evidence.get("classification")
        valid_hash = (
            isinstance(source_hash, str)
            and len(source_hash) == 64
            and all(char in "0123456789abcdefABCDEF" for char in source_hash)
        )
        real_lineage = (
            origin == "EXPLORATORY_UNVERIFIED_SOURCE_CLOCKS"
            and valid_hash
            and evidence.get("instrument_label") == "XAUUSD"
            and bool(source_label)
            and not any(
                token in source_label for token in ("synthetic", "fixture", "test")
            )
            and instruments.eq("XAUUSD").all()
            and sources.eq(source_label).all()
        )
        if not real_lineage:
            raise ValueError(
                "UNVERIFIED_EXPLORATORY_REAL requires matching XAUUSD source lineage and an input fingerprint"
            )
        return "UNVERIFIED_EXPLORATORY_REAL"
    raise ValueError(f"unsupported dataset mode for research classification: {mode}")


def _validate_feature_registry_snapshot(
    snapshot: dict[str, Any], feature_columns: list[str]
) -> None:
    if not isinstance(snapshot, dict) or not isinstance(snapshot.get("catalog"), list):
        raise ValueError("dataset contract lacks a frozen feature registry snapshot")
    try:
        payload = json.dumps(
            snapshot["catalog"], sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "dataset feature registry catalog is not canonical JSON"
        ) from exc
    if hashlib.sha256(payload).hexdigest() != snapshot.get("catalog_sha256"):
        raise ValueError("dataset feature registry catalog checksum mismatch")
    catalog_by_id = {
        item.get("feature_id"): item
        for item in snapshot["catalog"]
        if isinstance(item, dict)
    }
    registered = [
        feature_id for feature_id in feature_columns if feature_id in catalog_by_id
    ]
    unregistered = [
        feature_id for feature_id in feature_columns if feature_id not in catalog_by_id
    ]
    if (
        len(catalog_by_id) != len(snapshot["catalog"])
        or snapshot.get("feature_columns") != feature_columns
        or snapshot.get("registered_feature_columns") != registered
        or snapshot.get("unregistered_feature_columns") != unregistered
        or not isinstance(snapshot.get("version"), str)
        or not snapshot["version"]
    ):
        raise ValueError(
            "dataset feature registry snapshot does not match its feature columns"
        )


def _missingness_flags(
    features: pd.DataFrame, metadata: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Record feature nulls as metadata flags without imputing or changing X."""
    result = metadata.copy()
    columns: dict[str, str] = {}
    counts: dict[str, int] = {}
    for feature_id in features.columns:
        flag_column = f"missing__{feature_id}"
        if flag_column in result.columns or flag_column in features.columns:
            raise ValueError(
                f"reserved missingness flag column already exists: {flag_column}"
            )
        missing = features[feature_id].isna()
        result[flag_column] = missing.astype("int8")
        columns[str(feature_id)] = flag_column
        counts[str(feature_id)] = int(missing.sum())
    return result, {
        "policy": "Preserve feature NaN values in X; add aligned 0/1 flags to metadata; never impute or forward-fill during export.",
        "feature_order": [str(feature_id) for feature_id in features.columns],
        "flag_columns": columns,
        "missing_count_by_feature": counts,
        "rows_with_any_missing_feature": int(features.isna().any(axis=1).sum()),
        "warmup_policy": "Export exactly the rows supplied; caller-side warmup exclusions must be recorded in provenance.processing_config.",
        "stale_observation_policy": "No age threshold is inferred; source- and market-specific stale-value limits require explicit evidence and upstream validation.",
        "multi_asset_session_policy": "No automatic session alignment; cross-asset joins require per-feature availability and session evidence before validated use.",
    }


def _validate_missingness_flags(
    features: pd.DataFrame, metadata: pd.DataFrame, contract: dict[str, Any]
) -> None:
    missingness = contract.get("missingness")
    if not isinstance(missingness, dict):
        raise ValueError("dataset contract lacks missingness policy")
    flag_columns = missingness.get("flag_columns")
    feature_order = missingness.get("feature_order")
    if (
        not isinstance(flag_columns, dict)
        or not isinstance(feature_order, list)
        or feature_order != list(features.columns)
        or set(flag_columns) != set(features.columns)
    ):
        raise ValueError("dataset missingness flags do not match frozen feature order")
    for feature_id, flag_column in flag_columns.items():
        if flag_column not in metadata:
            raise ValueError(
                f"dataset metadata missing feature missingness flag: {flag_column}"
            )
        actual = pd.to_numeric(metadata[flag_column], errors="coerce")
        expected = features[feature_id].isna().astype("int8")
        if (
            actual.isna().any()
            or not actual.isin([0, 1]).all()
            or not actual.astype("int8").equals(expected)
        ):
            raise ValueError(
                f"dataset missingness flag does not match X for feature {feature_id}"
            )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_temporal_metadata(
    metadata: pd.DataFrame, *, require_row_contract: bool = False
) -> pd.DataFrame:
    """Validate row identity and causal availability clocks without filling them."""
    required = (
        *IDENTITY_METADATA,
        *TEMPORAL_METADATA,
        *(EVENT_INTERVAL_METADATA if require_row_contract else ()),
        *(ROW_RUN_METADATA if require_row_contract else ()),
    )
    missing = [column for column in required if column not in metadata.columns]
    if missing:
        raise ValueError(f"metadata missing required model-ready fields: {missing}")
    if metadata.loc[:, IDENTITY_METADATA].isna().any().any():
        raise ValueError("instrument_id and source_id must be present for every row")
    parsed = metadata.copy()
    clock_columns = (
        *TEMPORAL_METADATA,
        *(EVENT_INTERVAL_METADATA if require_row_contract else ()),
    )
    for column in clock_columns:
        values = []
        for value in metadata[column]:
            try:
                stamp = pd.Timestamp(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{column} must contain valid timezone-aware timestamps"
                ) from exc
            if pd.isna(stamp) or stamp.tzinfo is None:
                raise ValueError(
                    f"{column} must contain valid timezone-aware timestamps"
                )
            values.append(stamp.tz_convert("UTC"))
        parsed[column] = pd.DatetimeIndex(values)
    decisions = parsed["decision_time"]
    if not decisions.is_monotonic_increasing or decisions.duplicated().any():
        raise ValueError("decision_time must be strictly increasing")
    if (parsed["feature_available_at"] > decisions).any():
        raise ValueError("feature_available_at must be no later than decision_time")
    if (parsed["target_end_time"] < decisions).any():
        raise ValueError("target_end_time must be at or after decision_time")
    if (parsed["label_available_at"] < parsed["target_end_time"]).any():
        raise ValueError("label_available_at must be at or after target_end_time")
    if require_row_contract:
        if (parsed["event_start_time"] > parsed["event_end_time"]).any() or (
            parsed["event_end_time"] > decisions
        ).any():
            raise ValueError(
                "event interval must be ordered and end no later than decision_time"
            )
        parsed["target_horizon_observations"] = _validated_row_horizon(metadata)
        for column in ("run_id", "config_version"):
            values = metadata[column].astype("string")
            if (
                values.isna().any()
                or values.str.strip().eq("").any()
                or values.nunique() != 1
            ):
                raise ValueError(
                    f"{column} must be one non-empty value for every dataset row"
                )
    return parsed


def _validate_feature_readiness_rows(
    features: pd.DataFrame, metadata: pd.DataFrame, feature_readiness: dict[str, Any]
) -> None:
    """Bind the frozen row audit to exported feature columns and decision clocks."""
    selected = feature_readiness.get("selected_features")
    audit_features = feature_readiness.get("availability_audit", {}).get("features", {})
    if selected != list(features.columns):
        raise PermissionError(
            "validated feature columns do not match integrated feature readiness"
        )
    decision_times = _validate_temporal_metadata(metadata)["decision_time"]
    _validate_registry_features(selected)
    for feature_id in selected:
        definition = FEATURE_REGISTRY[feature_id]
        item = feature_readiness.get("features", {}).get(feature_id, {})
        if item.get("semantic_version") != definition.semantic_version or item.get(
            "lineage"
        ) != list(definition.lineage):
            raise PermissionError(
                f"validated feature {feature_id} registry version or lineage does not match"
            )
        feature_availability = audit_features.get(feature_id, {})
        if definition.dependency_offsets is None or feature_availability.get(
            "dependency_row_offsets"
        ) != list(definition.dependency_offsets):
            raise PermissionError(
                f"validated feature {feature_id} dependency offsets do not match the feature registry"
            )
        row_audit = feature_availability.get("rows")
        if (
            item.get("status") != "PREDICTIVE_ELIGIBLE"
            or not isinstance(row_audit, list)
            or len(row_audit) != len(features)
        ):
            raise PermissionError(
                f"validated feature {feature_id} lacks an aligned row-level availability audit"
            )
        values = features[feature_id]
        non_null_positions = [
            position for position, value in enumerate(values) if pd.notna(value)
        ]
        declared_positions = item.get("availability_evidence", {}).get(
            "non_null_row_positions"
        )
        if declared_positions != non_null_positions:
            raise PermissionError(
                f"validated feature {feature_id} non-null rows differ from availability evidence"
            )
        for position in non_null_positions:
            row = row_audit[position]
            if (
                not isinstance(row, dict)
                or row.get("status") != "PIT_ELIGIBLE_FOR_REVIEW"
            ):
                raise PermissionError(
                    f"validated feature {feature_id} row {position} is not PIT eligible for review"
                )
            audited_decision = pd.to_datetime(
                row.get("decision_time"), utc=True, errors="coerce"
            )
            if (
                pd.isna(audited_decision)
                or audited_decision != decision_times.iloc[position]
            ):
                raise PermissionError(
                    f"validated feature {feature_id} row {position} decision clock is misaligned"
                )


def _validate_registry_features(feature_ids: list[str]) -> None:
    """Refuse validated columns that the versioned registry has not enabled."""
    for feature_id in feature_ids:
        definition = FEATURE_REGISTRY.get(feature_id)
        if definition is None or not definition.eligible_for_predictive_screening:
            raise PermissionError(
                f"validated feature {feature_id} is unknown or disabled in the feature registry"
            )


def _development_split_definition(
    metadata: pd.DataFrame, train_fraction: float
) -> dict[str, Any]:
    """Freeze exact chronological development membership at dataset export."""
    from quant.eda.validation.chronological import create_purged_walk_forward_splits

    if not 0 < train_fraction < 1:
        raise ValueError("development_train_fraction must be between zero and one")
    decisions = pd.to_datetime(metadata["decision_time"], utc=True, errors="raise")
    labels = pd.to_datetime(metadata["label_available_at"], utc=True, errors="raise")
    n_rows = len(metadata)
    boundary = int(n_rows * train_fraction)
    if boundary < 2 or boundary >= n_rows:
        raise ValueError(
            "development split needs at least two initial training rows and one evaluation row"
        )
    candidate_train = list(range(boundary))
    evaluation = list(range(boundary, n_rows))
    first_evaluation_time = decisions.iloc[boundary]
    purged = [
        index
        for index in candidate_train
        if labels.iloc[index] >= first_evaluation_time
    ]
    train = [index for index in candidate_train if index not in set(purged)]
    if len(train) < 2:
        raise ValueError(
            "label-overlap purging leaves fewer than two development training rows"
        )
    outer_folds: list[dict[str, Any]] = []
    if boundary >= 6:
        folds = create_purged_walk_forward_splits(
            decisions.iloc[:boundary].tolist(),
            labels.iloc[:boundary].tolist(),
            n_splits=3,
            min_train_size=max(2, boundary // 2),
            embargo_observations=0,
        )
        outer_folds = [
            {
                "fold": fold.fold,
                "train_row_indices": list(fold.train_indices),
                "validation_row_indices": list(fold.validation_indices),
                "purged_row_indices": list(fold.purged_indices),
                "embargoed_row_indices": list(fold.embargoed_indices),
                "validation_start": fold.validation_start,
                "validation_end": fold.validation_end,
            }
            for fold in folds
        ]
    return {
        "schema_version": "1.0.0",
        "method": "chronological_expanding_walk_forward_with_final_development_evaluation",
        "train_fraction_before_label_purge": train_fraction,
        "label_purge_clock": "label_available_at",
        "purge_rule": "retain training rows only when label_available_at < first validation/evaluation decision_time",
        "embargo_observations": 0,
        "final_development_split": {
            "train_row_indices": train,
            "evaluation_row_indices": evaluation,
            "purged_row_indices": purged,
            "evaluation_start": first_evaluation_time.isoformat(),
            "evaluation_end": decisions.iloc[-1].isoformat(),
        },
        "outer_walk_forward_splits": outer_folds,
    }


def _exploratory_split_definition(
    metadata: pd.DataFrame, train_fraction: float, target_horizon_observations: int
) -> dict[str, Any]:
    """Freeze row-order-only splits without treating observation labels as clocks."""
    if (
        isinstance(target_horizon_observations, bool)
        or not isinstance(target_horizon_observations, int)
        or target_horizon_observations < 1
    ):
        raise ValueError("target_horizon_observations must be a positive integer")
    if not 0 < train_fraction < 1:
        raise ValueError("development_train_fraction must be between zero and one")
    n_rows = len(metadata)
    boundary = int(n_rows * train_fraction)
    evaluation = list(range(boundary, n_rows))
    purged = list(range(max(0, boundary - target_horizon_observations), boundary))
    train = list(range(max(0, boundary - target_horizon_observations)))
    if len(train) < 2 or not evaluation:
        raise ValueError(
            "row-order development split leaves too few training or evaluation rows"
        )
    outer_folds = []
    min_train_size = max(2, boundary // 2, target_horizon_observations + 2)
    if boundary - min_train_size >= 3:
        validation_blocks = [
            block.tolist()
            for block in np.array_split(np.arange(min_train_size, boundary), 3)
        ]
        for fold_id, block in enumerate(validation_blocks, start=1):
            if not block:
                continue
            start, end = block[0], block[-1]
            fold_purged = list(
                range(max(0, start - target_horizon_observations), start)
            )
            fold_train = list(range(max(0, start - target_horizon_observations)))
            outer_folds.append(
                {
                    "fold": fold_id,
                    "train_row_indices": fold_train,
                    "validation_row_indices": block,
                    "purged_row_indices": fold_purged,
                    "embargoed_row_indices": [],
                    "validation_start_row": start,
                    "validation_end_row": end,
                }
            )
    return {
        "schema_version": "1.0.0",
        "temporal_basis": "row_order_only_unverified_observation_labels",
        "train_fraction_before_horizon_purge": train_fraction,
        "target_horizon_observations": target_horizon_observations,
        "purge_rule": "remove the final target_horizon_observations rows before each validation boundary",
        "embargo_observations": 0,
        "final_development_split": {
            "train_row_indices": train,
            "evaluation_row_indices": evaluation,
            "purged_row_indices": purged,
        },
        "outer_walk_forward_splits": outer_folds,
        "limitation": "Observation labels establish row order only; this split does not establish decision time, feature availability, or PIT eligibility.",
    }


def _validate_exploratory_metadata(
    metadata: pd.DataFrame, *, require_row_contract: bool = False
) -> pd.DataFrame:
    required = (*IDENTITY_METADATA, "observation_date", "timing_status")
    missing = [column for column in required if column not in metadata]
    if missing:
        raise ValueError(f"exploratory metadata missing required fields: {missing}")
    if metadata.loc[:, IDENTITY_METADATA].isna().any().any():
        raise ValueError("exploratory instrument_id and source_id must be present")
    if not metadata["timing_status"].eq("UNVERIFIED_OBSERVATION_LABEL").all():
        raise ValueError(
            "exploratory rows must explicitly mark observation timing as unverified"
        )
    parsed = pd.to_datetime(metadata["observation_date"], errors="coerce")
    if (
        parsed.isna().any()
        or not parsed.is_monotonic_increasing
        or parsed.duplicated().any()
    ):
        raise ValueError(
            "exploratory observation_date labels must be valid, unique, and ordered"
        )
    if require_row_contract:
        missing_extended = [
            column for column in ROW_RUN_METADATA if column not in metadata
        ]
        if missing_extended:
            raise ValueError(
                f"exploratory metadata missing row-contract fields: {missing_extended}"
            )
        _validated_row_horizon(metadata)
        for column in ("run_id", "config_version"):
            values = metadata[column].astype("string")
            if (
                values.isna().any()
                or values.str.strip().eq("").any()
                or values.nunique() != 1
            ):
                raise ValueError(
                    f"{column} must be one non-empty value for every dataset row"
                )
    return metadata.copy()


def _validate_development_split(split: dict[str, Any], metadata: pd.DataFrame) -> None:
    if split.get("schema_version") != "1.0.0":
        raise ValueError("unsupported or malformed development split definition")
    if split.get("temporal_basis") == "row_order_only_unverified_observation_labels":
        _validate_exploratory_metadata(metadata)
        final = split.get("final_development_split", {})
        train, evaluation, purged = (
            final.get("train_row_indices"),
            final.get("evaluation_row_indices"),
            final.get("purged_row_indices"),
        )
        groups = (train, evaluation, purged)
        n_rows = len(metadata)
        if any(
            not isinstance(group, list)
            or any(not isinstance(i, int) or isinstance(i, bool) for i in group)
            for group in groups
        ):
            raise ValueError("exploratory split row memberships must be integer lists")
        if (
            any(i < 0 or i >= n_rows for group in groups for i in group)
            or any(group != sorted(set(group)) for group in groups)
            or set(train) & set(evaluation)
            or set(train) & set(purged)
            or set(evaluation) & set(purged)
            or sorted(train + evaluation + purged) != list(range(n_rows))
            or not train
            or not evaluation
            or max(train) >= min(evaluation)
        ):
            raise ValueError(
                "exploratory split must be unique, disjoint, exhaustive, and chronological"
            )
        boundary = min(evaluation)
        horizon = split.get("target_horizon_observations")
        if (
            not isinstance(horizon, int)
            or isinstance(horizon, bool)
            or horizon < 1
            or purged != list(range(max(0, boundary - horizon), boundary))
            or train != list(range(max(0, boundary - horizon)))
        ):
            raise ValueError(
                "exploratory split does not match its row-horizon purge policy"
            )
        if (
            "target_horizon_observations" in metadata
            and not pd.to_numeric(
                metadata["target_horizon_observations"], errors="coerce"
            )
            .eq(horizon)
            .all()
        ):
            raise ValueError(
                "exploratory row target horizon does not match the frozen split horizon"
            )
        for fold in split.get("outer_walk_forward_splits", []):
            fold_train = fold.get("train_row_indices", [])
            fold_valid = fold.get("validation_row_indices", [])
            fold_purged = fold.get("purged_row_indices", [])
            fold_start = min(fold_valid) if fold_valid else None
            if (
                fold_start is None
                or not fold_train
                or max(fold_train) >= fold_start
                or fold_purged != list(range(max(0, fold_start - horizon), fold_start))
                or fold_train != list(range(max(0, fold_start - horizon)))
            ):
                raise ValueError(
                    "exploratory outer fold violates row-horizon purge policy"
                )
        return
    if split.get("label_purge_clock") != "label_available_at":
        raise ValueError("unsupported or malformed development split definition")
    decisions = pd.to_datetime(metadata["decision_time"], utc=True, errors="raise")
    labels = pd.to_datetime(metadata["label_available_at"], utc=True, errors="raise")
    final = split.get("final_development_split", {})
    train = final.get("train_row_indices")
    evaluation = final.get("evaluation_row_indices")
    purged = final.get("purged_row_indices")
    n_rows = len(metadata)
    groups = (train, evaluation, purged)
    if any(
        not isinstance(group, list)
        or any(not isinstance(i, int) or isinstance(i, bool) for i in group)
        for group in groups
    ):
        raise ValueError("development split row memberships must be integer lists")
    if any(i < 0 or i >= n_rows for group in groups for i in group):
        raise ValueError("development split contains an out-of-range row index")
    if (
        train != sorted(set(train))
        or evaluation != sorted(set(evaluation))
        or purged != sorted(set(purged))
        or set(train) & set(evaluation)
        or set(train) & set(purged)
        or set(evaluation) & set(purged)
        or sorted(train + evaluation + purged) != list(range(n_rows))
    ):
        raise ValueError(
            "development split memberships must be unique, disjoint, and exhaustive"
        )
    if not train or not evaluation or max(train) >= min(evaluation):
        raise ValueError("development split must preserve chronological order")
    boundary = min(evaluation)
    if any(labels.iloc[index] >= decisions.iloc[boundary] for index in train):
        raise ValueError(
            "development training split contains a label unavailable by evaluation start"
        )
    if any(labels.iloc[index] < decisions.iloc[boundary] for index in purged):
        raise ValueError(
            "development split purged a label available before evaluation start"
        )
    for fold in split.get("outer_walk_forward_splits", []):
        fold_train = fold.get("train_row_indices", [])
        fold_validation = fold.get("validation_row_indices", [])
        fold_purged = fold.get("purged_row_indices", [])
        fold_embargoed = fold.get("embargoed_row_indices", [])
        if (
            not fold_train
            or not fold_validation
            or set(fold_train) & set(fold_validation)
            or max(fold_train) >= min(fold_validation)
        ):
            raise ValueError(
                "outer walk-forward fold is not a valid chronological partition"
            )
        validation_start = decisions.iloc[min(fold_validation)]
        if any(labels.iloc[index] >= validation_start for index in fold_train):
            raise ValueError(
                "outer fold training label crosses its validation boundary"
            )
        if any(index not in range(n_rows) for index in fold_purged + fold_embargoed):
            raise ValueError(
                "outer fold contains an out-of-range purged or embargoed row"
            )


def export_dataset(
    features: pd.DataFrame,
    target: pd.Series,
    metadata: pd.DataFrame,
    output_dir: str | Path,
    *,
    mode: str = "engineering_demo",
    readiness_evidence: dict[str, Any] | None = None,
    provenance: dict[str, Any] | None = None,
    development_train_fraction: float = 0.8,
    target_horizon_observations: int | None = None,
) -> dict[str, Any]:
    """Write X/y/metadata plus a hash-linked contract; existing paths are never overwritten.

    ``validated`` is intentionally fail-closed and requires affirmative source, PIT,
    and untouched-holdout evidence. Demo exports always carry a conspicuous warning.
    """
    if mode not in {"engineering_demo", "exploratory_unverified", "validated"}:
        raise ValueError(
            "mode must be engineering_demo, exploratory_unverified, or validated"
        )
    if mode == "validated":
        _validate_registry_features(list(features.columns))
    try:
        lineage = json.loads(json.dumps(provenance or {}, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "provenance must be JSON serializable and contain no NaN values"
        ) from exc
    readiness: dict[str, Any] = {
        "status": "BLOCKED",
        "source_verified": False,
        "pit_verified": False,
        "untouched_holdout_verified": False,
        "trading_ready": False,
        "blockers": (
            ["unverified exploratory export is never PIT-trainable"]
            if mode == "exploratory_unverified"
            else [
                "engineering-demo export has no authenticated source/PIT/holdout evidence"
            ]
        ),
    }
    if mode == "validated":
        checked = verify_readiness_evidence(readiness_evidence or {})
        if checked["status"] != "VERIFIED_PIT_TRAINABLE":
            raise PermissionError(
                "validated export blocked: " + "; ".join(checked["blockers"])
            )
        readiness = checked
        feature_item = readiness_evidence["feature_readiness"]
        feature_path = Path(feature_item["path"])
        feature_audit = json.loads(feature_path.read_text(encoding="utf-8"))
        _validate_feature_readiness_rows(features, metadata, feature_audit)
    if not (len(features) == len(target) == len(metadata)):
        raise ValueError("features, target, and metadata must have equal row counts")
    if features.empty or features.columns.has_duplicates:
        raise ValueError("features must be non-empty and have unique column names")
    if not all(isinstance(column, str) and column for column in features.columns):
        raise ValueError("feature column names must be non-empty strings")
    if not features.index.equals(target.index) or not features.index.equals(
        metadata.index
    ):
        raise ValueError("features, target, and metadata indexes must match exactly")
    metadata, missingness = _missingness_flags(features, metadata)
    if mode == "exploratory_unverified":
        if target_horizon_observations is None:
            raise ValueError(
                "exploratory_unverified export requires target_horizon_observations"
            )
        parsed_metadata = _validate_exploratory_metadata(
            metadata, require_row_contract=True
        )
        if (
            not parsed_metadata["target_horizon_observations"]
            .eq(target_horizon_observations)
            .all()
        ):
            raise ValueError(
                "exploratory row target horizon does not match target_horizon_observations"
            )
        split_definition = _exploratory_split_definition(
            parsed_metadata, development_train_fraction, target_horizon_observations
        )
    else:
        parsed_metadata = _validate_temporal_metadata(
            metadata, require_row_contract=True
        )
        split_definition = _development_split_definition(
            parsed_metadata, development_train_fraction
        )
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in features.dtypes):
        raise ValueError("all feature columns must be numeric")
    if target.isna().any() or not pd.api.types.is_numeric_dtype(target.dtype):
        raise ValueError("target must be numeric and contain no missing values")

    research_classification = _derive_research_classification(
        mode, metadata, lineage, readiness
    )
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=False)
    frozen_evidence: dict[str, dict[str, str]] = {}
    if mode == "validated":
        evidence_root = destination / "evidence"
        evidence_root.mkdir()
        assert readiness_evidence is not None
        for key in ("source_pit_audit", "feature_readiness", "holdout_protocol"):
            item = readiness_evidence[key]
            source_path = Path(item["path"])
            filename = f"{key}.json"
            target_path = evidence_root / filename
            shutil.copyfile(source_path, target_path)
            frozen_evidence[key] = {
                "path": f"evidence/{filename}",
                "sha256": item["sha256"],
            }
        feature_path = evidence_root / "feature_readiness.json"
        feature_audit = json.loads(feature_path.read_text(encoding="utf-8"))
        for feature_id, feature_item in feature_audit.get("features", {}).items():
            availability = feature_item.get("availability_evidence", {})
            source_path_raw = availability.get("path")
            if not isinstance(source_path_raw, str):
                continue
            source_path = Path(source_path_raw)
            suffix = (
                source_path.suffix
                if source_path.suffix and source_path.suffix[1:].isalnum()
                else ".bin"
            )
            frozen_name = f"availability_{availability['sha256']}{suffix}"
            shutil.copyfile(source_path, evidence_root / frozen_name)
            availability["path"] = f"evidence/{frozen_name}"
        feature_path.write_text(
            json.dumps(feature_audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        frozen_evidence["feature_readiness"]["sha256"] = _sha256(feature_path)
        readiness = verify_readiness_evidence(frozen_evidence, root=destination)
    x_path, y_path, meta_path = (
        destination / name for name in ("X.csv", "y.csv", "metadata.csv")
    )
    features.to_csv(x_path, index=False, float_format="%.17g")
    pd.DataFrame({"target": target.to_numpy()}).to_csv(
        y_path, index=False, float_format="%.17g"
    )
    metadata.reset_index(drop=True).to_csv(meta_path, index=False)
    split_path = destination / "development_split.json"
    split_path.write_text(
        json.dumps(split_definition, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    registry_snapshot = _feature_registry_snapshot(list(features.columns))
    status = {
        "engineering_demo": "ENGINEERING_DEMO",
        "exploratory_unverified": "EXPLORATORY_ONLY",
        "validated": "VERIFIED_PIT_TRAINABLE",
    }[mode]
    contract = {
        "contract_version": CONTRACT_VERSION,
        "mode": mode,
        "status": status,
        "research_classification": research_classification,
        "warning": DEMO_WARNING
        if mode == "engineering_demo"
        else EXPLORATORY_WARNING
        if mode == "exploratory_unverified"
        else None,
        "rows": len(features),
        "feature_columns": list(features.columns),
        "feature_registry": registry_snapshot,
        "missingness": missingness,
        "development_split": {
            "path": split_path.name,
            "sha256": _sha256(split_path),
            "schema_version": split_definition["schema_version"],
        },
        "target_column": "target",
        "metadata_columns": list(metadata.columns),
        "row_metadata_schema": _row_metadata_schema(mode),
        "files": {
            p.name: {"sha256": _sha256(p), "bytes": p.stat().st_size}
            for p in (x_path, y_path, meta_path)
        },
        "readiness": readiness,
        "readiness_evidence": frozen_evidence,
        "provenance": {
            "schema_version": "1.0.0",
            "status": "SUPPLIED_UNVERIFIED" if lineage else "NOT_SUPPLIED",
            "evidence": lineage,
            "limitation": "Provenance fields are descriptive metadata and do not authenticate a source or grant PIT eligibility.",
        },
    }
    if mode == "exploratory_unverified":
        contract["temporal_semantics"] = {
            "status": "UNVERIFIED",
            "observation_date_is_decision_time": False,
            "feature_availability_status": "UNKNOWN",
            "predictive_eligibility": "BLOCKED_PIT",
            "limitation": "Row order is used for exploratory splits; no source availability or decision-time claim is made.",
        }
    (destination / "contract.json").write_text(
        json.dumps(contract, indent=2, sort_keys=True) + "\n"
    )
    readiness_report = {
        "dataset_status": status,
        "research_classification": research_classification,
        "source_verified": readiness.get("source_verified", False),
        "pit_verified": readiness.get("pit_verified", False),
        "untouched_holdout_verified": readiness.get(
            "untouched_holdout_verified", False
        ),
        "validated_training": mode == "validated",
        "trading_ready": False,
        "warning": DEMO_WARNING
        if mode == "engineering_demo"
        else EXPLORATORY_WARNING
        if mode == "exploratory_unverified"
        else None,
        "reasons": readiness.get("blockers", [])
        if mode == "validated"
        else readiness["blockers"]
        + [
            (
                "source clocks are unverified; row-order evaluation is exploratory only"
                if mode == "exploratory_unverified"
                else "no trading approval or performance claim is granted by dataset export"
            )
        ],
    }
    (destination / "readiness.json").write_text(
        json.dumps(readiness_report, indent=2, sort_keys=True) + "\n"
    )
    artifacts = {}
    artifact_paths = [
        x_path,
        y_path,
        meta_path,
        split_path,
        destination / "contract.json",
        destination / "readiness.json",
    ]
    artifact_paths.extend(
        sorted(path for path in (destination / "evidence").glob("*") if path.is_file())
        if frozen_evidence
        else []
    )
    for path in artifact_paths:
        artifacts[str(path.relative_to(destination))] = {
            "sha256": _sha256(path),
            "bytes": path.stat().st_size,
        }
    (destination / "manifest.json").write_text(
        json.dumps(
            {
                "contract_version": CONTRACT_VERSION,
                "mode": mode,
                "research_classification": research_classification,
                "feature_registry_version": registry_snapshot["version"],
                "feature_registry_catalog_sha256": registry_snapshot["catalog_sha256"],
                "provenance": contract["provenance"],
                "artifacts": artifacts,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    return contract


def load_dataset(
    dataset_dir: str | Path, *, mode: str = "engineering_demo"
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, dict[str, Any]]:
    """Load and verify dataset files against their frozen contract."""
    root = Path(dataset_dir)
    contract = json.loads((root / "contract.json").read_text())
    contract_version = contract.get("contract_version")
    if contract_version not in SUPPORTED_CONTRACT_VERSIONS:
        raise ValueError("unsupported dataset contract version")
    if contract.get("mode") != mode:
        raise PermissionError(
            f"dataset mode {contract.get('mode')!r} cannot be loaded as {mode!r}"
        )
    for filename, details in contract["files"].items():
        path = root / filename
        if (
            not path.is_file()
            or _sha256(path) != details["sha256"]
            or path.stat().st_size != details["bytes"]
        ):
            raise ValueError(f"dataset file failed contract checksum: {filename}")
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError("dataset manifest is missing")
    manifest = json.loads(manifest_path.read_text())
    checked_readiness = None
    for filename, details in manifest.get("artifacts", {}).items():
        path = root / filename
        if (
            not path.is_file()
            or _sha256(path) != details["sha256"]
            or path.stat().st_size != details["bytes"]
        ):
            raise ValueError(f"dataset manifest checksum mismatch: {filename}")
    if contract_version in {"1.2.0", "1.3.0", "1.4.0", "1.5.0", CONTRACT_VERSION}:
        split_ref = contract.get("development_split")
        if not isinstance(split_ref, dict) or not isinstance(
            split_ref.get("path"), str
        ):
            raise ValueError("dataset contract lacks a development split reference")
        split_relative = Path(split_ref["path"])
        if split_relative.is_absolute() or ".." in split_relative.parts:
            raise ValueError(
                "development split path must remain inside the dataset directory"
            )
        split_path = root / split_relative
        if not split_path.is_file() or _sha256(split_path) != split_ref.get("sha256"):
            raise ValueError("development split failed contract checksum")
        manifest_split = manifest.get("artifacts", {}).get(str(split_relative))
        if (
            not isinstance(manifest_split, dict)
            or manifest_split.get("sha256") != split_ref["sha256"]
        ):
            raise ValueError("development split is not linked by the dataset manifest")
    if mode == "validated":
        checked = verify_readiness_evidence(
            contract.get("readiness_evidence", {}), root=root
        )
        if (
            checked["status"] != "VERIFIED_PIT_TRAINABLE"
            or contract.get("status") != checked["status"]
        ):
            raise PermissionError(
                "validated dataset readiness evidence no longer passes"
            )
        checked_readiness = checked
    x = pd.read_csv(root / "X.csv")
    y = pd.read_csv(root / "y.csv")["target"]
    metadata = pd.read_csv(root / "metadata.csv")
    if list(x.columns) != contract["feature_columns"] or len(x) != contract["rows"]:
        raise ValueError("dataset schema does not match contract")
    if contract_version in {
        "1.1.0",
        "1.2.0",
        "1.3.0",
        "1.4.0",
        "1.5.0",
        CONTRACT_VERSION,
    }:
        _validate_missingness_flags(x, metadata, contract)
    if contract_version in {"1.4.0", "1.5.0", CONTRACT_VERSION}:
        registry_snapshot = contract.get("feature_registry")
        _validate_feature_registry_snapshot(registry_snapshot, list(x.columns))
        if (
            manifest.get("feature_registry_version") != registry_snapshot["version"]
            or manifest.get("feature_registry_catalog_sha256")
            != registry_snapshot["catalog_sha256"]
        ):
            raise ValueError(
                "dataset manifest does not bind the frozen feature registry snapshot"
            )
    if contract_version == CONTRACT_VERSION and contract.get(
        "row_metadata_schema"
    ) != _row_metadata_schema(mode):
        raise ValueError(
            "dataset row metadata schema does not match contract version and mode"
        )
    if mode == "exploratory_unverified":
        _validate_exploratory_metadata(
            metadata, require_row_contract=contract_version == CONTRACT_VERSION
        )
    else:
        _validate_temporal_metadata(
            metadata, require_row_contract=contract_version == CONTRACT_VERSION
        )
    if contract_version in {"1.2.0", "1.3.0", "1.4.0", "1.5.0", CONTRACT_VERSION}:
        _validate_development_split(
            json.loads(split_path.read_text(encoding="utf-8")), metadata
        )
    if contract_version == CONTRACT_VERSION:
        provenance = contract.get("provenance", {}).get("evidence", {})
        expected_classification = _derive_research_classification(
            mode,
            metadata,
            provenance,
            checked_readiness or contract.get("readiness", {}),
        )
        if contract.get("research_classification") != expected_classification:
            raise ValueError(
                "dataset research classification does not match its mode, lineage, and verified evidence"
            )
        if manifest.get("research_classification") != expected_classification:
            raise ValueError(
                "dataset manifest does not bind the derived research classification"
            )
    if mode == "validated":
        feature_path = (
            root / contract["readiness_evidence"]["feature_readiness"]["path"]
        )
        feature_audit = json.loads(feature_path.read_text(encoding="utf-8"))
        _validate_feature_readiness_rows(x, metadata, feature_audit)
    return x, y, metadata, contract
