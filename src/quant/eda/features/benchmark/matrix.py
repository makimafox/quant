"""Curated, source-separated descriptive matrices for benchmark preparation.

The loader consumes a single immutable feature snapshot. It does not construct
labels, combine datasets, or establish predictive eligibility.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from quant.eda.features.matrix_builder import build_feature_matrix as _load_matrix


def build_research_matrix(
    *,
    dataset: str,
    snapshot_dir: str | Path | None = None,
    instruments: str | Iterable[str] | None = None,
    features: str | Iterable[str] | None = None,
    feature_families: str | Iterable[str] | None = None,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    include_warning: bool = False,
    acknowledge_warning: bool = False,
    include_redundant: bool = False,
    quality_registry: str | Path | None = None,
    verify: bool = True,
) -> pd.DataFrame:
    """Select a curated feature matrix from exactly one verified source.

    By default only ``RETAIN`` features are selected. Warning features require
    both ``include_warning`` and ``acknowledge_warning``. Redundant features
    can be included explicitly with ``include_redundant``. The returned values
    remain historical descriptive observations irrespective of these choices.
    """
    if not isinstance(dataset, str) or "+" in dataset or "," in dataset:
        raise ValueError(
            "one dataset must be selected; cross-source joins are unsupported"
        )
    if include_warning and not acknowledge_warning:
        raise ValueError("include_warning requires acknowledge_warning=True")
    if acknowledge_warning and not include_warning:
        raise ValueError("acknowledge_warning requires include_warning=True")

    dispositions = ["RETAIN"]
    if include_warning:
        dispositions.append("RETAIN_WITH_WARNING")
    if include_redundant:
        dispositions.append("DEPRIORITIZE_AS_REDUNDANT")

    kwargs = {
        "dataset": dataset,
        "instruments": instruments,
        "features": features,
        "feature_families": feature_families,
        "start_date": start_date,
        "end_date": end_date,
        "dispositions": dispositions,
        "verify": verify,
        "include_lineage": True,
    }
    if snapshot_dir is not None:
        kwargs["snapshot_dir"] = snapshot_dir
    if quality_registry is not None:
        kwargs["quality_registry"] = quality_registry
    frame = _load_matrix(**kwargs)

    # Fail closed if a matrix contains rows from a different or mixed source
    # snapshot than the manifest selected above.
    snapshot_ids = set(frame["source_snapshot_id"].dropna().astype(str))
    expected_snapshot = str(frame.attrs.get("database_snapshot_id"))
    if snapshot_ids != {expected_snapshot}:
        raise ValueError("matrix rows contain mixed or unexpected source snapshots")
    if frame["dataset_id"].nunique(dropna=False) > 1:
        raise ValueError(
            "matrix contains multiple datasets; cross-source joins are unsupported"
        )
    frame.attrs.update(
        {
            "selection_dispositions": dispositions,
            "availability_status": "HISTORICAL_DESCRIPTIVE_ONLY",
            "predictive_evaluation_eligible": False,
            "target_generation_performed": False,
            "cross_source_join_performed": False,
        }
    )
    return frame
