"""Shared contracts for reproducible, multi-dataset feature engineering."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
import pandas as pd


HISTORICAL_DESCRIPTIVE_ONLY = "HISTORICAL_DESCRIPTIVE_ONLY"
PIT_VERIFIED = "PIT_VERIFIED"


@dataclass(frozen=True)
class FeatureDefinition:
    """Mathematical and temporal contract for one feature output."""

    feature_id: str
    dataset_id: str
    source_columns: tuple[str, ...]
    formula: str
    lookback: int
    required_history: int
    availability_rule: str
    missing_value_policy: str
    hypothesis_id: str
    version: str
    availability_status: str = HISTORICAL_DESCRIPTIVE_ONLY
    units: str = "unspecified"

    def __post_init__(self) -> None:
        if (
            not self.feature_id
            or not self.dataset_id
            or not self.hypothesis_id
            or not self.version
        ):
            raise ValueError(
                "feature, dataset, hypothesis, and version identifiers are required"
            )
        if not self.source_columns or any(not column for column in self.source_columns):
            raise ValueError("at least one source column is required")
        if self.lookback < 0 or self.required_history < max(1, self.lookback):
            raise ValueError("required_history must be at least max(1, lookback)")
        if (
            not self.formula
            or not self.availability_rule
            or not self.missing_value_policy
        ):
            raise ValueError(
                "formula, availability rule, and missing-value policy are required"
            )
        if self.availability_status not in (HISTORICAL_DESCRIPTIVE_ONLY, PIT_VERIFIED):
            raise ValueError("unsupported availability status")

    def to_record(self) -> dict:
        record = asdict(self)
        record["source_columns"] = list(self.source_columns)
        return record


def _digest(value: object) -> str:
    serialized = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _frame_digest(frame: pd.DataFrame) -> str:
    if frame.empty:
        return hashlib.sha256(b"").hexdigest()
    values = (
        pd.util.hash_pandas_object(frame, index=True, categorize=True)
        .to_numpy()
        .tobytes()
    )
    schema = json.dumps(
        {"columns": list(frame.columns), "dtypes": [str(x) for x in frame.dtypes]},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(schema.encode("utf-8") + values).hexdigest()


def verify_availability_evidence(
    *,
    path: str,
    sha256: str,
    reviewed_by: str,
    dataset_id: str,
) -> dict:
    """Verify a reviewed, dataset-specific PIT evidence manifest by content hash.

    The signature/hash proves which evidence bytes were reviewed, not whether a
    reviewer or source claim is legally or scientifically correct.
    """
    evidence_path = Path(path)
    if not evidence_path.is_file():
        raise ValueError("availability evidence file is missing")
    content = evidence_path.read_bytes()
    actual_sha256 = hashlib.sha256(content).hexdigest()
    if actual_sha256 != sha256:
        raise ValueError("availability evidence SHA-256 mismatch")
    if not reviewed_by or not reviewed_by.strip():
        raise ValueError("availability evidence reviewer is required")
    try:
        record = json.loads(content)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(
            "availability evidence must be a UTF-8 JSON review manifest"
        ) from exc
    if record.get("status") != PIT_VERIFIED:
        raise ValueError("availability evidence status must be PIT_VERIFIED")
    if record.get("dataset_id") != dataset_id:
        raise ValueError("availability evidence dataset_id mismatch")
    if record.get("reviewed_by") != reviewed_by:
        raise ValueError("availability evidence reviewer mismatch")
    if (
        not isinstance(record.get("availability_semantics"), str)
        or not record["availability_semantics"].strip()
    ):
        raise ValueError("availability evidence must document availability semantics")
    return {
        "path": str(evidence_path),
        "sha256": actual_sha256,
        "reviewed_by": reviewed_by,
    }


def verify_data_use_authorization(
    *,
    path: str,
    sha256: str,
    dataset_id: str,
    purpose: str = "feature_engineering",
) -> dict:
    """Verify the dataset scope against the hash-bound owner attestation."""
    manifest_path = Path(path).resolve()
    if not manifest_path.is_file():
        raise ValueError("data-use authorization manifest is missing")
    content = manifest_path.read_bytes()
    if hashlib.sha256(content).hexdigest() != sha256:
        raise ValueError("data-use authorization manifest SHA-256 mismatch")
    try:
        record = json.loads(content)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(
            "data-use authorization must be a UTF-8 JSON manifest"
        ) from exc
    if record.get("status") != "OWNER_ATTESTED":
        raise ValueError("data-use authorization status must be OWNER_ATTESTED")
    if dataset_id not in record.get("authorized_datasets", []):
        raise ValueError(
            f"dataset is not listed in the authorization manifest: {dataset_id}"
        )
    if purpose not in record.get("authorized_purposes", []):
        raise ValueError(
            f"purpose is not listed in the authorization manifest: {purpose}"
        )
    evidence_path = (
        manifest_path.parent / record.get("authority_source_file", "")
    ).resolve()
    if not evidence_path.is_file():
        raise ValueError("owner-attestation source file is missing")
    if hashlib.sha256(evidence_path.read_bytes()).hexdigest() != record.get(
        "authority_source_sha256"
    ):
        raise ValueError("owner-attestation source SHA-256 mismatch")
    return {
        "path": str(manifest_path),
        "sha256": sha256,
        "authorization_id": record.get("authorization_id"),
        "status": record["status"],
        "authority_source": record.get("authority_source"),
        "authority_type": record.get("authority_type"),
    }


def build_feature_matrix(
    source: pd.DataFrame,
    definitions: tuple[FeatureDefinition, ...] | list[FeatureDefinition],
    transform: Callable[[pd.DataFrame], pd.DataFrame],
    *,
    dataset_id: str,
    timestamp_column: str,
    source_snapshot_id: str,
    instrument_column: str | None = None,
    availability_status: str = HISTORICAL_DESCRIPTIVE_ONLY,
    available_at_column: str | None = None,
    availability_evidence_ref: str | None = None,
    availability_evidence_path: str | None = None,
    availability_evidence_sha256: str | None = None,
    availability_reviewer: str | None = None,
    lineage_columns: tuple[str, ...] | None = None,
    data_use_authorization_path: str | None = None,
    data_use_authorization_sha256: str | None = None,
    data_use_purpose: str = "feature_engineering",
) -> tuple[pd.DataFrame, dict]:
    """Build a deterministic feature matrix without silently joining clocks.

    Feature transforms receive one instrument/series at a time and must retain
    source row index and order. Historical descriptive matrices deliberately
    have no `available_at` value. PIT status requires explicit source
    availability values and an evidence reference; it is never inferred from
    observation dates or ingestion timestamps.
    """
    if not isinstance(source, pd.DataFrame) or source.empty:
        raise ValueError("source must be a non-empty DataFrame")
    if not definitions:
        raise ValueError("at least one feature definition is required")
    if availability_status not in (HISTORICAL_DESCRIPTIVE_ONLY, PIT_VERIFIED):
        raise ValueError("unsupported matrix availability status")
    if not source_snapshot_id:
        raise ValueError("source_snapshot_id is required")
    if not data_use_authorization_path or not data_use_authorization_sha256:
        raise ValueError(
            "hash-verified dataset-specific data-use authorization is required"
        )
    data_authorization = verify_data_use_authorization(
        path=data_use_authorization_path,
        sha256=data_use_authorization_sha256,
        dataset_id=dataset_id,
        purpose=data_use_purpose,
    )
    if timestamp_column not in source:
        raise ValueError(f"missing timestamp column: {timestamp_column}")
    if availability_status == PIT_VERIFIED:
        if not available_at_column or available_at_column not in source:
            raise ValueError(
                "PIT matrix requires an explicit available_at source column"
            )
        if not availability_evidence_ref:
            raise ValueError("PIT matrix requires an availability evidence reference")
        if (
            not availability_evidence_path
            or not availability_evidence_sha256
            or not availability_reviewer
        ):
            raise ValueError(
                "PIT matrix requires a hash-verified reviewed evidence manifest"
            )
        evidence = verify_availability_evidence(
            path=availability_evidence_path,
            sha256=availability_evidence_sha256,
            reviewed_by=availability_reviewer,
            dataset_id=dataset_id,
        )
        if availability_evidence_ref != evidence["path"]:
            raise ValueError(
                "availability_evidence_ref must equal the verified manifest path"
            )
    elif available_at_column is not None:
        raise ValueError(
            "descriptive-only matrix cannot attach inferred availability timestamps"
        )

    ids = [item.feature_id for item in definitions]
    if len(set(ids)) != len(ids):
        raise ValueError("feature_id values must be unique within a matrix")
    if any(item.dataset_id != dataset_id for item in definitions):
        raise ValueError("feature definitions must match matrix dataset_id")
    required_status = (
        PIT_VERIFIED
        if availability_status == PIT_VERIFIED
        else HISTORICAL_DESCRIPTIVE_ONLY
    )
    if any(item.availability_status != required_status for item in definitions):
        raise ValueError(f"feature definitions must declare {required_status}")
    required = {timestamp_column}
    if instrument_column:
        required.add(instrument_column)
    for item in definitions:
        required.update(item.source_columns)
    selected_lineage_columns = lineage_columns or tuple(
        name
        for name in (
            "source",
            "provider_symbol",
            "source_exchange",
            "source_interval",
            "source_timestamp_th",
            "provider_timestamp_raw",
            "ingested_at",
        )
        if name in source.columns
    )
    missing_lineage = set(selected_lineage_columns).difference(source.columns)
    if missing_lineage:
        raise ValueError(
            f"source is missing requested lineage columns: {sorted(missing_lineage)}"
        )
    required.update(selected_lineage_columns)
    if availability_status == PIT_VERIFIED:
        required.add(available_at_column)
    missing = required.difference(source.columns)
    if missing:
        raise ValueError(f"source is missing required columns: {sorted(missing)}")

    key_columns = ([instrument_column] if instrument_column else []) + [
        timestamp_column
    ]
    if source.duplicated(key_columns).any():
        raise ValueError("duplicate dataset observation keys")
    if not source.index.is_unique:
        raise ValueError("source index must be unique to preserve row lineage")
    if instrument_column and source[instrument_column].isna().any():
        raise ValueError("instrument identifiers must be present")

    working = source.copy()
    working[timestamp_column] = pd.to_datetime(
        working[timestamp_column], errors="coerce"
    )
    if working[timestamp_column].isna().any():
        raise ValueError("observation timestamps must be valid")
    if availability_status == PIT_VERIFIED:
        available = pd.to_datetime(
            working[available_at_column], errors="coerce", utc=True
        )
        if available.isna().any():
            raise ValueError(
                "verified available_at values must be present and parseable"
            )
        working[available_at_column] = available

    group_key = instrument_column or "__single_dataset__"
    if instrument_column is None:
        working[group_key] = "__single_dataset__"
    value_frames: list[pd.DataFrame] = []
    versions = {
        f"{item.feature_id}@{item.version}": item.version for item in definitions
    }
    versions_json = json.dumps(versions, sort_keys=True, separators=(",", ":"))
    matrix_feature_cols = [f"{item.feature_id}@{item.version}" for item in definitions]

    for instrument, group in working.groupby(group_key, sort=False, dropna=False):
        timestamps = group[timestamp_column]
        if not timestamps.is_monotonic_increasing:
            raise ValueError(
                f"timestamps must be strictly chronological for {instrument}"
            )
        source_for_transform = group.drop(
            columns=[group_key] if instrument_column is None else []
        ).copy()
        computed = transform(source_for_transform)
        if not isinstance(computed, pd.DataFrame):
            raise TypeError("transform must return a DataFrame")
        if not computed.index.equals(source_for_transform.index):
            raise ValueError("transform must preserve source index and row order")
        if computed.columns.has_duplicates or not set(ids).issubset(computed.columns):
            raise ValueError(
                "transform must return each registered feature exactly once"
            )
        values = computed.loc[:, ids].apply(pd.to_numeric, errors="coerce")
        values.columns = matrix_feature_cols
        values = values.replace([np.inf, -np.inf], np.nan)

        source_fp = _frame_digest(source.loc[group.index, sorted(required)])
        dependency_row_hashes = {}
        for definition in definitions:
            dependency_frame = source.loc[group.index, list(definition.source_columns)]
            dependency_row_hashes[f"{definition.feature_id}@{definition.version}"] = (
                pd.util.hash_pandas_object(
                    dependency_frame, index=True, categorize=True
                ).to_numpy(dtype="uint64")
            )
        identity_columns = [
            name
            for name in (
                "source",
                "provider_symbol",
                "source_exchange",
                "source_interval",
            )
            if name in group.columns
        ]
        source_identity = {
            name: (None if pd.isna(group[name].iloc[0]) else str(group[name].iloc[0]))
            for name in identity_columns
        }
        instrument_values = (
            group[instrument_column].astype(str)
            if instrument_column
            else pd.Series("__single_dataset__", index=group.index)
        )
        lineage_refs = []
        computation_hashes = []
        for position, (idx, row) in enumerate(group.iterrows()):
            feature_lineage = {}
            for definition in definitions:
                start = max(0, position - definition.required_history + 1)
                row_hashes = dependency_row_hashes[
                    f"{definition.feature_id}@{definition.version}"
                ]
                feature_lineage[f"{definition.feature_id}@{definition.version}"] = (
                    hashlib.sha256(
                        row_hashes[start : position + 1].tobytes()
                    ).hexdigest()
                )
            lineage = {
                "dataset_id": dataset_id,
                "instrument_id": str(instrument),
                "observation_timestamp": timestamps.iloc[position].isoformat(),
                "source_snapshot_id": source_snapshot_id,
                "source_fingerprint": source_fp,
                "feature_dependencies": feature_lineage,
            }
            lineage_refs.append(_digest(lineage))
            computed_values = {
                key: (None if pd.isna(value) else float(value))
                for key, value in values.iloc[position].items()
            }
            computation_hashes.append(
                _digest(
                    {
                        "lineage": lineage,
                        "values": computed_values,
                        "feature_versions": versions,
                    }
                )
            )

        out = pd.DataFrame(
            {
                "dataset_id": dataset_id,
                "instrument_id": instrument_values.to_numpy(),
                "observation_timestamp": timestamps.to_numpy(),
                "availability_status": availability_status,
                "available_at": (
                    group[available_at_column].to_numpy()
                    if availability_status == PIT_VERIFIED
                    else pd.NaT
                ),
                "availability_evidence_ref": (
                    availability_evidence_ref
                    if availability_status == PIT_VERIFIED
                    else None
                ),
                "availability_evidence_sha256": (
                    availability_evidence_sha256
                    if availability_status == PIT_VERIFIED
                    else None
                ),
                "availability_reviewer": (
                    availability_reviewer
                    if availability_status == PIT_VERIFIED
                    else None
                ),
                "data_use_authorization_ref": data_authorization["path"],
                "data_use_authorization_sha256": data_authorization["sha256"],
                "source_snapshot_id": source_snapshot_id,
                "lineage_ref": lineage_refs,
                "source_lineage": json.dumps(
                    source_identity, sort_keys=True, separators=(",", ":")
                ),
                "computation_hash": computation_hashes,
                "feature_versions": versions_json,
            },
            index=group.index,
        )
        value_frames.append(pd.concat([out, values], axis=1))

    matrix = (
        pd.concat(value_frames)
        .sort_values(["instrument_id", "observation_timestamp"], kind="stable")
        .reset_index(drop=True)
    )
    feature_hash = _frame_digest(matrix)
    manifest = {
        "manifest_version": 1,
        "dataset_id": dataset_id,
        "source_snapshot_id": source_snapshot_id,
        "source_fingerprint": _frame_digest(source.loc[:, sorted(required)]),
        "availability_status": availability_status,
        "availability_evidence_ref": availability_evidence_ref
        if availability_status == PIT_VERIFIED
        else None,
        "availability_evidence_sha256": availability_evidence_sha256
        if availability_status == PIT_VERIFIED
        else None,
        "availability_reviewer": availability_reviewer
        if availability_status == PIT_VERIFIED
        else None,
        "data_use_authorization": data_authorization,
        "data_use_purpose": data_use_purpose,
        "row_count": len(matrix),
        "instrument_count": matrix["instrument_id"].nunique(),
        "feature_columns": matrix_feature_cols,
        "feature_definitions": [item.to_record() for item in definitions],
        "missing_values": {
            column: int(matrix[column].isna().sum()) for column in matrix_feature_cols
        },
        "matrix_sha256": feature_hash,
        "lineage_semantics": "Each row has a hash over its registered source dependency windows and source group fingerprint.",
    }
    return matrix, manifest


def align_features_asof(
    decisions: pd.DataFrame,
    feature_matrix: pd.DataFrame,
    *,
    feature_manifest: dict,
    decision_time_column: str = "decision_time",
    instrument_column: str = "instrument_id",
) -> pd.DataFrame:
    """Backward as-of align verified features; reject unverified clocks."""
    required_decisions = {decision_time_column, instrument_column}
    required_features = {
        "instrument_id",
        "available_at",
        "availability_status",
        "availability_evidence_ref",
        "availability_evidence_sha256",
        "availability_reviewer",
        "dataset_id",
        "data_use_authorization_ref",
        "data_use_authorization_sha256",
    }
    if required_decisions.difference(decisions.columns):
        raise ValueError(
            f"decision frame missing columns: {sorted(required_decisions.difference(decisions.columns))}"
        )
    if required_features.difference(feature_matrix.columns):
        raise ValueError(
            f"feature matrix missing columns: {sorted(required_features.difference(feature_matrix.columns))}"
        )
    statuses = set(feature_matrix["availability_status"].dropna().unique())
    if statuses != {PIT_VERIFIED}:
        raise ValueError("as-of alignment requires PIT_VERIFIED feature availability")
    if not isinstance(feature_manifest, Mapping):
        raise ValueError("as-of alignment requires the matrix reproducibility manifest")
    if feature_manifest.get("dataset_id") != feature_matrix["dataset_id"].iloc[0]:
        raise ValueError("feature matrix and manifest dataset_id mismatch")
    if feature_manifest.get("matrix_sha256") != _frame_digest(feature_matrix):
        raise ValueError("feature matrix does not match its reproducibility manifest")
    if (
        feature_matrix["source_snapshot_id"].nunique(dropna=False) != 1
        or feature_manifest.get("source_snapshot_id")
        != feature_matrix["source_snapshot_id"].iloc[0]
    ):
        raise ValueError("feature matrix and manifest source_snapshot_id mismatch")
    authorization = feature_manifest.get("data_use_authorization")
    if (
        not isinstance(authorization, Mapping)
        or authorization.get("path")
        not in set(feature_matrix["data_use_authorization_ref"].astype(str))
        or authorization.get("sha256")
        not in set(feature_matrix["data_use_authorization_sha256"].astype(str))
        or feature_manifest.get("data_use_purpose") != "feature_engineering"
    ):
        raise ValueError("feature matrix and manifest authorization context mismatch")
    if (
        feature_matrix["available_at"].isna().any()
        or feature_matrix["availability_evidence_ref"].isna().any()
        or feature_matrix["availability_evidence_sha256"].isna().any()
        or feature_matrix["availability_reviewer"].isna().any()
        or feature_matrix["data_use_authorization_ref"].isna().any()
        or feature_matrix["data_use_authorization_sha256"].isna().any()
    ):
        raise ValueError(
            "verified availability timestamp and evidence reference are required"
        )
    if feature_matrix["availability_evidence_ref"].astype(str).str.strip().eq("").any():
        raise ValueError("availability evidence reference cannot be empty")
    evidence_records = feature_matrix[
        [
            "availability_evidence_ref",
            "availability_evidence_sha256",
            "availability_reviewer",
            "dataset_id",
        ]
    ].drop_duplicates()
    for evidence in evidence_records.to_dict(orient="records"):
        verified = verify_availability_evidence(
            path=str(evidence["availability_evidence_ref"]),
            sha256=str(evidence["availability_evidence_sha256"]),
            reviewed_by=str(evidence["availability_reviewer"]),
            dataset_id=str(evidence["dataset_id"]),
        )
        if verified["path"] != evidence["availability_evidence_ref"]:
            raise ValueError("availability evidence reference path mismatch")
    authorization_records = feature_matrix[
        ["data_use_authorization_ref", "data_use_authorization_sha256", "dataset_id"]
    ].drop_duplicates()
    for authorization in authorization_records.to_dict(orient="records"):
        verify_data_use_authorization(
            path=str(authorization["data_use_authorization_ref"]),
            sha256=str(authorization["data_use_authorization_sha256"]),
            dataset_id=str(authorization["dataset_id"]),
            purpose="feature_engineering",
        )

    left = decisions.copy()
    right = feature_matrix.copy()
    left[decision_time_column] = pd.to_datetime(
        left[decision_time_column], errors="coerce", utc=True
    )
    right["available_at"] = pd.to_datetime(
        right["available_at"], errors="coerce", utc=True
    )
    if left[decision_time_column].isna().any() or right["available_at"].isna().any():
        raise ValueError("decision and availability timestamps must be valid")
    left = left.sort_values(decision_time_column, kind="stable")
    right = right.sort_values("available_at", kind="stable")
    merged = pd.merge_asof(
        left,
        right,
        left_on=decision_time_column,
        right_on="available_at",
        by=instrument_column,
        direction="backward",
        allow_exact_matches=True,
        suffixes=("", "_feature"),
    )
    if (
        merged["available_at"].notna()
        & (merged["available_at"] > merged[decision_time_column])
    ).any():
        raise AssertionError("as-of join included a future-available feature")
    return merged.reset_index(drop=True)


def combine_feature_matrices_asof(
    decisions: pd.DataFrame,
    feature_matrices: Mapping[str, pd.DataFrame],
    *,
    feature_manifests: Mapping[str, dict],
    decision_time_column: str = "decision_time",
    instrument_column: str = "instrument_id",
) -> pd.DataFrame:
    """Combine multiple dataset matrices at explicit, verified availability cuts.

    Source matrices must share actual `instrument_id` values with the decision
    rows. Crosswalk mappings are not inferred or accepted by this API.
    Observation-date equality is never used for alignment.
    """
    if not feature_matrices:
        raise ValueError("at least one feature matrix is required")
    if set(feature_manifests) != set(feature_matrices):
        raise ValueError(
            "a reproducibility manifest is required for each feature matrix"
        )
    decision_keys = [instrument_column, decision_time_column]
    if set(decision_keys).difference(decisions.columns):
        raise ValueError("decision rows require instrument and decision-time keys")
    if decisions.duplicated(decision_keys).any():
        raise ValueError("decision instrument/time keys must be unique")
    combined = decisions.copy()
    used_features: set[str] = set()
    shared_snapshot: str | None = None
    shared_authorization: tuple[str, str, str] | None = None
    metadata_columns = {
        "dataset_id",
        "instrument_id",
        "observation_timestamp",
        "availability_status",
        "available_at",
        "availability_evidence_ref",
        "availability_evidence_sha256",
        "availability_reviewer",
        "source_snapshot_id",
        "lineage_ref",
        "source_lineage",
        "computation_hash",
        "feature_versions",
        "data_use_authorization_ref",
        "data_use_authorization_sha256",
    }
    for dataset_id, matrix in feature_matrices.items():
        observed_datasets = set(
            matrix.get("dataset_id", pd.Series(dtype=str)).dropna().astype(str).unique()
        )
        if observed_datasets != {dataset_id}:
            raise ValueError(f"feature matrix dataset_id mismatch for {dataset_id}")
        decision_instruments = set(decisions[instrument_column].astype(str))
        source_instruments = set(matrix["instrument_id"].astype(str))
        if source_instruments != decision_instruments:
            raise ValueError(
                f"instrument identity mismatch for as-of dataset {dataset_id}; no crosswalk was supplied"
            )
        manifest = feature_manifests[dataset_id]
        snapshot = str(manifest.get("source_snapshot_id"))
        authorization = manifest.get("data_use_authorization")
        if not isinstance(authorization, Mapping):
            raise ValueError(
                f"authorization context missing for as-of dataset {dataset_id}"
            )
        authorization_context = (
            str(authorization.get("path")),
            str(authorization.get("sha256")),
            str(manifest.get("data_use_purpose")),
        )
        if shared_snapshot is None:
            shared_snapshot = snapshot
        elif snapshot != shared_snapshot:
            raise ValueError("as-of feature matrices must share one source snapshot")
        if shared_authorization is None:
            shared_authorization = authorization_context
        elif authorization_context != shared_authorization:
            raise ValueError(
                "as-of feature matrices must share one authorization context"
            )
        aligned = align_features_asof(
            decisions,
            matrix,
            decision_time_column=decision_time_column,
            instrument_column=instrument_column,
            feature_manifest=feature_manifests[dataset_id],
        )
        value_columns = [
            column for column in matrix.columns if column not in metadata_columns
        ]
        collisions = used_features.intersection(value_columns)
        if collisions:
            raise ValueError(
                f"feature ids collide across matrices: {sorted(collisions)}"
            )
        used_features.update(value_columns)
        prefix = dataset_id.replace(".", "_")
        selected = aligned[
            decision_keys
            + value_columns
            + [
                column
                for column in (
                    "observation_timestamp",
                    "availability_status",
                    "available_at",
                    "availability_evidence_ref",
                    "availability_evidence_sha256",
                    "availability_reviewer",
                    "source_snapshot_id",
                    "lineage_ref",
                    "source_lineage",
                    "computation_hash",
                    "feature_versions",
                    "data_use_authorization_ref",
                    "data_use_authorization_sha256",
                )
                if column in aligned.columns
            ]
        ].copy()
        for column in selected.columns:
            if column not in decision_keys and column not in value_columns:
                selected.rename(columns={column: f"{prefix}__{column}"}, inplace=True)
        combined = combined.merge(
            selected, on=decision_keys, how="left", validate="one_to_one"
        )
    return combined
