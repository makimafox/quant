"""Canonical Gold timeline and feature-row alignment validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def canonical_inputs(
    dataset_path: Path, *, load_dataset: Any, sha256: Any
) -> tuple[
    pd.DataFrame, pd.DataFrame, dict[str, Any], np.ndarray, np.ndarray, np.ndarray
]:
    x_rows, target_h1, metadata, contract = load_dataset(
        dataset_path,
        mode="exploratory_unverified",
    )
    timeline_ref = contract.get("canonical_timeline")
    if (
        not isinstance(timeline_ref, dict)
        or timeline_ref.get("path") != "canonical_timeline.csv"
    ):
        raise ValueError(
            "dataset lacks canonical_timeline.csv; rebuild it with the updated Gold dataset builder"
        )
    timeline_path = dataset_path / "canonical_timeline.csv"
    if (
        not timeline_path.is_file()
        or sha256(timeline_path) != timeline_ref.get("sha256")
        or timeline_path.stat().st_size != timeline_ref.get("bytes")
    ):
        raise ValueError("canonical Gold timeline failed its dataset contract hash")
    timeline = pd.read_csv(timeline_path)
    required_timeline = {"canonical_timeline_index", "observation_date", "gold_close"}
    if not required_timeline.issubset(timeline.columns):
        raise ValueError(
            "canonical timeline is missing an index, date, or close column"
        )
    indices = pd.to_numeric(
        timeline["canonical_timeline_index"], errors="coerce"
    ).to_numpy(float)
    closes = pd.to_numeric(timeline["gold_close"], errors="coerce").to_numpy(float)
    dates = pd.to_datetime(timeline["observation_date"], errors="coerce")
    if (
        not np.isfinite(indices).all()
        or not np.array_equal(indices, np.arange(len(timeline)))
        or not np.isfinite(closes).all()
        or (closes <= 0).any()
        or dates.isna().any()
        or dates.duplicated().any()
        or not dates.is_monotonic_increasing
    ):
        raise ValueError(
            "canonical timeline must be complete, positive, unique, and chronological"
        )
    if (
        len(x_rows) != len(metadata)
        or len(x_rows) != len(target_h1)
        or not {
            "canonical_timeline_index",
            "observation_date",
            "origin_gold_close",
        }.issubset(metadata.columns)
    ):
        raise ValueError("feature rows lack the canonical timeline alignment contract")
    row_indices_float = pd.to_numeric(
        metadata.canonical_timeline_index, errors="coerce"
    ).to_numpy(float)
    if not np.isfinite(row_indices_float).all() or not np.array_equal(
        row_indices_float, row_indices_float.astype(int)
    ):
        raise ValueError("dataset row canonical indices must be finite integers")
    row_indices = row_indices_float.astype(int)
    if (
        (row_indices < 0).any()
        or (row_indices + 1 >= len(timeline)).any()
        or np.any(np.diff(row_indices) <= 0)
    ):
        raise ValueError(
            "dataset row canonical indices must be unique, increasing, and in timeline range"
        )
    origin_close = pd.to_numeric(metadata.origin_gold_close, errors="coerce").to_numpy(
        float
    )
    if not np.allclose(origin_close, closes[row_indices], rtol=1e-12, atol=1e-10):
        raise ValueError("dataset origin prices do not align to the canonical timeline")
    if (
        "target_gold_close" not in metadata
        or "target_horizon_observations" not in metadata
    ):
        raise ValueError(
            "dataset lacks its frozen forward-price target alignment fields"
        )
    if (
        not pd.to_numeric(metadata.target_horizon_observations, errors="coerce")
        .eq(1)
        .all()
    ):
        raise ValueError(
            "the unified runner requires the existing one-observation target dataset"
        )
    target_close = pd.to_numeric(metadata.target_gold_close, errors="coerce").to_numpy(
        float
    )
    if not np.allclose(target_close, closes[row_indices + 1], rtol=1e-12, atol=1e-10):
        raise ValueError(
            "stored H1 target closes do not align to canonical observation indices"
        )
    stored_target = pd.to_numeric(target_h1, errors="coerce").to_numpy(float)
    if not np.allclose(
        stored_target, np.log(target_close / origin_close), rtol=1e-10, atol=1e-12
    ):
        raise ValueError("stored H1 returns do not match canonical target prices")
    metadata_dates = pd.to_datetime(metadata.observation_date, errors="coerce")
    if metadata_dates.isna().any() or not np.array_equal(
        metadata_dates.to_numpy(), dates.iloc[row_indices].to_numpy()
    ):
        raise ValueError(
            "dataset observation dates do not align to the canonical timeline"
        )
    x_full = pd.DataFrame(
        np.nan, index=np.arange(len(timeline)), columns=x_rows.columns, dtype=float
    )
    x_full.iloc[row_indices] = (
        x_rows.apply(pd.to_numeric, errors="coerce")
        .replace(
            [np.inf, -np.inf],
            np.nan,
        )
        .to_numpy(float)
    )
    target_full = np.full(len(timeline), np.nan, dtype=float)
    target_full[row_indices] = pd.to_numeric(target_h1, errors="coerce").to_numpy(float)
    return x_full, timeline, contract, row_indices, closes, target_full
