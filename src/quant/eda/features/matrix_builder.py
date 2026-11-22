"""Load verified, immutable historical feature matrices for research workflows.

This module only reads snapshot bundles already produced by ``feature_matrix``.
It never queries the warehouse or aligns different source datasets.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import pandas as pd

from quant.eda.features.quality.diagnostics import verify_matrix_bundle


_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_DEFAULT_SNAPSHOT = (
    _REPOSITORY_ROOT / "research/features/matrices/2026-11-13_snapshot_783"
)
_DEFAULT_QUALITY_REGISTRY = (
    _REPOSITORY_ROOT / "research/features/quality/feature_quality_registry.json"
)
_DATASET_FILES = {
    "market_prices": "market_prices",
    "public.market_prices": "market_prices",
    "macro_indicators": "macro_indicators",
    "public.macro_indicators": "macro_indicators",
    "cot_positioning": "cot_positioning",
    "public.cot_positioning": "cot_positioning",
}


def _dataset_key(dataset: str) -> str:
    try:
        return _DATASET_FILES[dataset]
    except KeyError as exc:
        raise ValueError(
            f"unsupported dataset {dataset!r}; choose market_prices, macro_indicators, or cot_positioning"
        ) from exc


def _feature_id(column: str) -> str:
    return column.rsplit("@", 1)[0]


def build_feature_matrix(
    snapshot_dir: str | Path = _DEFAULT_SNAPSHOT,
    *,
    dataset: str,
    instruments: str | Iterable[str] | None = None,
    features: Iterable[str] | None = None,
    feature_families: str | Iterable[str] | None = None,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    dispositions: str | Iterable[str] | None = None,
    quality_registry: str | Path = _DEFAULT_QUALITY_REGISTRY,
    verify: bool = True,
    include_lineage: bool = False,
) -> pd.DataFrame:
    """Return a deterministic filtered view of one verified snapshot dataset.

    Feature names may be registry IDs (``parkinson_volatility_20``) or full
    versioned columns (``parkinson_volatility_20@1.0.0``). Families and
    curated dispositions are taken from the bundled feature/quality registries.
    Missing feature values remain NaN. Only historical descriptive records are
    returned; this API does not assert PIT or model eligibility.
    """
    root = Path(snapshot_dir).resolve()
    key = _dataset_key(dataset)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # This verifier checks matrix bytes, row counts, registry hashes, source
    # snapshot/inventory, authorization, and implementation hashes.
    verification = verify_matrix_bundle(root) if verify else None
    matrix_info = manifest["matrices"][key]
    file_info = manifest["matrix_files"][key]
    path = (root / file_info["path"]).resolve()
    if path.parent != root:
        raise ValueError("matrix file must remain inside snapshot directory")
    frame = pd.read_csv(path, parse_dates=["observation_timestamp"])
    feature_columns = list(matrix_info["feature_columns"])
    registry_path = (root / manifest["feature_registry_path"]).resolve()
    if registry_path.parent != root:
        raise ValueError("feature registry must remain inside snapshot directory")
    registry_items = json.loads(registry_path.read_text(encoding="utf-8"))
    definitions = {item["feature_id"]: item for item in registry_items}

    available_ids = {_feature_id(column) for column in feature_columns}
    requested_features = (
        None
        if features is None
        else ({features} if isinstance(features, str) else set(features))
    )
    if requested_features is not None:
        unknown = requested_features - available_ids - set(feature_columns)
        if unknown:
            raise ValueError(f"features are not in {key} snapshot: {sorted(unknown)}")
        requested_features = {_feature_id(item) for item in requested_features}

    families = (
        None
        if feature_families is None
        else (
            {feature_families}
            if isinstance(feature_families, str)
            else set(feature_families)
        )
    )
    selected = []
    for column in feature_columns:
        fid = _feature_id(column)
        definition = definitions.get(fid)
        if definition is None:
            raise ValueError(f"feature {fid!r} has no definition in snapshot registry")
        if requested_features is not None and fid not in requested_features:
            continue
        selected.append(column)

    quality_payload = json.loads(Path(quality_registry).read_text(encoding="utf-8"))
    if verification is not None:
        if quality_payload.get("source_snapshot_id") != manifest.get(
            "database_snapshot_id"
        ):
            raise ValueError(
                "quality registry snapshot does not match feature matrix snapshot"
            )
        if quality_payload.get("source_matrix_hashes") != verification["matrix_sha256"]:
            raise ValueError(
                "quality registry matrix hashes do not match feature matrix snapshot"
            )
    quality = {
        item["feature_id"]: item["recommended_descriptive_library_disposition"]
        for item in quality_payload.get("features", [])
    }
    # Resolve family from the feature quality registry, whose per-feature
    # records are the curated source of research family labels.
    qfeatures = {
        item["feature_id"]: item for item in quality_payload.get("features", [])
    }
    if families is not None:
        selected = [
            c
            for c in selected
            if qfeatures.get(_feature_id(c), {}).get(
                "feature_family",
                definitions.get(_feature_id(c), {}).get("feature_family"),
            )
            in families
        ]
    allowed_dispositions = (
        None
        if dispositions is None
        else ({dispositions} if isinstance(dispositions, str) else set(dispositions))
    )
    if allowed_dispositions is not None:
        valid_dispositions = {v for v in quality.values()}
        unknown = allowed_dispositions - valid_dispositions
        if unknown:
            raise ValueError(f"unknown curated dispositions: {sorted(unknown)}")
        selected = [
            c for c in selected if quality.get(_feature_id(c)) in allowed_dispositions
        ]
    if not selected:
        raise ValueError("selection produced no feature columns")

    result = frame.copy()
    if instruments is not None:
        requested_instruments = (
            {instruments} if isinstance(instruments, str) else set(instruments)
        )
        absent = requested_instruments - set(
            result["instrument_id"].dropna().astype(str)
        )
        if absent:
            raise ValueError(f"instruments are not present in {key}: {sorted(absent)}")
        result = result[result["instrument_id"].astype(str).isin(requested_instruments)]
    if start_date is not None:
        result = result[result["observation_timestamp"] >= pd.Timestamp(start_date)]
    if end_date is not None:
        result = result[result["observation_timestamp"] <= pd.Timestamp(end_date)]
    if (
        start_date is not None
        and end_date is not None
        and pd.Timestamp(start_date) > pd.Timestamp(end_date)
    ):
        raise ValueError("start_date must be on or before end_date")

    # Stable order independent of input CSV order, without joining populations.
    result = result.sort_values(
        ["instrument_id", "observation_timestamp"], kind="mergesort"
    )
    columns = [
        "dataset_id",
        "instrument_id",
        "observation_timestamp",
        "availability_status",
        "available_at",
        "source_snapshot_id",
        *selected,
    ]
    if include_lineage:
        lineage_columns = [
            "lineage_ref",
            "source_lineage",
            "computation_hash",
            "feature_versions",
            "data_use_authorization_ref",
            "data_use_authorization_sha256",
        ]
        columns[6:6] = [
            column for column in lineage_columns if column in result.columns
        ]
    result = result.loc[:, columns].reset_index(drop=True)
    result.attrs.update(
        {
            "dataset": key,
            "snapshot_dir": str(root),
            "database_snapshot_id": manifest.get("database_snapshot_id"),
            "availability_status": "HISTORICAL_DESCRIPTIVE_ONLY",
            "research_eligibility": {
                "ENGINEERING_VALID": "manifest/source verification required",
                "DESCRIPTIVE_ANALYZED": "curated evidence only; not implied by matrix selection",
                "PIT_VERIFIED": False,
                "MODEL_ELIGIBLE": False,
                "MODEL_VALIDATED": False,
            },
            "verification": verification,
            "feature_columns": selected,
        }
    )
    return result
