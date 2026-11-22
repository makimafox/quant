"""Load and validate frozen development data for feature-importance research."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ResearchData:
    dataset_dir: Path
    split_path: Path
    split: dict[str, Any]
    boundary: int
    features: pd.DataFrame
    metadata: pd.DataFrame
    dates: pd.Series
    close: np.ndarray
    groups: dict[str, str]
    feature_sets: dict[str, list[str]]
    reference_hashes: dict[str, str]


def load_research_data(
    dataset_dir: Path,
    correlation_dir: Path,
    *,
    expected_feature_count: int,
    expected_boundary: int,
    load_dataset: Any,
    feature_groups: Any,
    feature_sets: Any,
    ensure_reference_correlation: Any,
) -> ResearchData:
    """Validate the frozen feature contract and isolate development rows."""
    x_full, _, metadata_full, contract = load_dataset(
        dataset_dir, mode="exploratory_unverified"
    )
    if (
        list(x_full.columns) != list(contract.get("feature_columns", []))
        or len(x_full.columns) != expected_feature_count
    ):
        raise ValueError(
            f"dataset does not match its frozen {expected_feature_count}-feature contract"
        )
    split_path = dataset_dir / contract["development_split"]["path"]
    split = json.loads(split_path.read_text(encoding="utf-8"))
    boundary = int(split["final_development_split"]["evaluation_row_indices"][0])
    if boundary != expected_boundary:
        raise ValueError(
            f"expected frozen inspected-evaluation boundary {expected_boundary}; found {boundary}"
        )
    # Only rows through boundary-1 enter any target, correlation, selection, or model operation.
    x = x_full.iloc[:boundary].reset_index(drop=True).copy()
    metadata = metadata_full.iloc[:boundary].reset_index(drop=True).copy()
    if len(x) != boundary or len(metadata) != boundary:
        raise ValueError(
            "canonical development prefix is shorter than the inspected-period boundary"
        )
    dates = pd.to_datetime(metadata.observation_date, errors="coerce")
    if (
        dates.isna().any()
        or dates.duplicated().any()
        or not dates.is_monotonic_increasing
    ):
        raise ValueError(
            "canonical timeline dates must be valid, unique, and chronological"
        )
    close = pd.to_numeric(metadata.origin_gold_close, errors="coerce").to_numpy(float)
    if not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError("development Gold closes must be finite and positive")
    groups = feature_groups(list(x.columns))
    sets = feature_sets(list(x.columns))
    reference_hashes = ensure_reference_correlation(correlation_dir, list(x.columns))
    return ResearchData(
        dataset_dir=dataset_dir,
        split_path=split_path,
        split=split,
        boundary=boundary,
        features=x,
        metadata=metadata,
        dates=dates,
        close=close,
        groups=groups,
        feature_sets=sets,
        reference_hashes=reference_hashes,
    )
