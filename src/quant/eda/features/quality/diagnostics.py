"""Deterministic, within-population diagnostics for descriptive feature matrices.

These routines consume immutable CSV artifacts and do not access the warehouse,
targets, or external sources. Undefined statistics are represented by ``None``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quant.eda.features.matrix_diagnostics import build_matrix_diagnostics


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_matrix_bundle(matrix_directory: str | Path) -> dict[str, Any]:
    """Verify declared CSV and registry hashes, row counts, columns, and IDs."""
    root = Path(matrix_directory)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    matrices: dict[str, Any] = {}
    for name, entry in sorted(manifest["matrix_files"].items()):
        path = root / entry["path"]
        if path.resolve().parent != root.resolve():
            raise ValueError(f"matrix path escapes bundle: {entry['path']}")
        actual = _digest(path)
        if actual != entry["sha256"]:
            raise ValueError(f"matrix SHA-256 mismatch: {name}")
        frame = pd.read_csv(path)
        if len(frame) != int(entry["rows"]):
            raise ValueError(f"matrix row count mismatch: {name}")
        info = manifest["matrices"][name]
        feature_columns = info["feature_columns"]
        if len(feature_columns) != len(set(feature_columns)):
            raise ValueError(f"duplicate feature IDs in {name}")
        if not set(feature_columns).issubset(frame.columns):
            raise ValueError(f"feature ID missing from matrix {name}")
        if frame["availability_status"].isna().any() or set(
            frame["availability_status"].astype(str)
        ) != {"HISTORICAL_DESCRIPTIVE_ONLY"}:
            raise ValueError(f"unexpected availability status in {name}")
        if frame["available_at"].notna().any():
            raise ValueError(f"unexpected available_at values in {name}")
        matrices[name] = {
            "path": entry["path"],
            "sha256": actual,
            "rows": len(frame),
            "instrument_count": int(frame["instrument_id"].nunique()),
            "feature_columns": feature_columns,
        }
    registry_path = root / manifest["feature_registry_path"]
    registry_sha = _digest(registry_path)
    if registry_sha != manifest["feature_registry_sha256"]:
        raise ValueError("feature registry SHA-256 mismatch")
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    observed_ids = {
        column.rsplit("@", 1)[0]
        for info in matrices.values()
        for column in info["feature_columns"]
    }
    registry_ids = {item["feature_id"] for item in registry}
    if observed_ids != registry_ids:
        raise ValueError("matrix feature IDs do not match feature registry")
    baseline = build_matrix_diagnostics(root)
    return {
        "manifest_sha256": _digest(manifest_path),
        "database_snapshot_id": manifest.get("database_snapshot_id"),
        "matrix_sha256": {name: info["sha256"] for name, info in matrices.items()},
        "matrices": matrices,
        "feature_count": len(observed_ids),
        "feature_ids": sorted(observed_ids),
        "phase68_bundle_verification": {
            "status": baseline["bundle_artifact_verification"]["status"],
            "verified_artifact_count": len(
                baseline["bundle_artifact_verification"]["verified_sha256"]
            ),
            "input_verification_status": baseline["input_verification"]["status"],
            "implementation_hashes": {
                path.split(":", 1)[1]: digest
                for path, digest in baseline["bundle_artifact_verification"][
                    "verified_sha256"
                ].items()
                if path.startswith("implementation:")
            },
        },
    }


def _finite(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    return values.where(np.isfinite(values))


def analyze_feature_pairs(
    frame: pd.DataFrame,
    feature_columns: list[str],
    *,
    minimum_pairs: int = 30,
    redundancy_threshold: float = 0.98,
) -> dict[str, Any]:
    """Compute pairwise complete-case Pearson/Spearman per supplied population."""
    if minimum_pairs < 2:
        raise ValueError("minimum_pairs must be at least 2")
    features: dict[str, Any] = {}
    series = {column: _finite(frame[column]) for column in feature_columns}
    for column, values in series.items():
        valid = values.dropna()
        features[column] = {
            "valid_n": int(valid.size),
            "missing_n": int(len(frame) - valid.size),
            "unique_n": int(valid.nunique()),
            "variance": float(valid.var(ddof=1)) if valid.size > 1 else None,
            "constant": bool(valid.size > 0 and valid.nunique() == 1),
        }
    pairs = []
    for i, first in enumerate(feature_columns):
        for second in feature_columns[i + 1 :]:
            aligned = pd.concat([series[first], series[second]], axis=1).dropna()
            sufficient = len(aligned) >= minimum_pairs
            nonconstant = aligned.nunique().min() > 1 if len(aligned) else False
            if sufficient and nonconstant:
                pearson = aligned.iloc[:, 0].corr(aligned.iloc[:, 1], method="pearson")
                spearman = aligned.iloc[:, 0].corr(
                    aligned.iloc[:, 1], method="spearman"
                )
                pearson = float(pearson) if pd.notna(pearson) else None
                spearman = float(spearman) if pd.notna(spearman) else None
            else:
                pearson = spearman = None
            pairs.append(
                {
                    "feature_a": first,
                    "feature_b": second,
                    "sample_size": int(len(frame)),
                    "paired_finite_n": int(len(aligned)),
                    "pairwise_missing_n": int(len(frame) - len(aligned)),
                    "analysis_method": "pairwise complete finite Pearson correlation and Spearman rank correlation",
                    "pearson_r": pearson,
                    "spearman_rho": spearman,
                    "high_rank_overlap": bool(
                        spearman is not None and abs(spearman) >= redundancy_threshold
                    ),
                    "undefined_reason": None
                    if spearman is not None
                    else (
                        "insufficient paired observations"
                        if not sufficient
                        else "constant feature in aligned sample"
                    ),
                    "uncertainty_or_limitation": "Descriptive in-sample association; serial dependence is present and no inferential confidence interval is claimed.",
                }
            )
    return {"row_count": len(frame), "features": features, "pairs": pairs}


def analyze_temporal_windows(
    frame: pd.DataFrame,
    feature_columns: list[str],
    *,
    timestamp_column: str = "observation_timestamp",
    windows: int = 4,
    minimum_window_n: int = 20,
) -> dict[str, Any]:
    """Summarize time-ordered equal-row windows within one instrument."""
    ordered = frame.copy()
    ordered[timestamp_column] = pd.to_datetime(
        ordered[timestamp_column], errors="coerce", utc=True
    )
    ordered = ordered.sort_values(timestamp_column, kind="mergesort").reset_index(
        drop=True
    )
    boundaries = np.linspace(
        0, len(ordered), min(windows, max(len(ordered), 1)) + 1, dtype=int
    )
    chunks = [
        ordered.iloc[left:right]
        for left, right in zip(boundaries[:-1], boundaries[1:])
        if right > left
    ]
    output = []
    quarter_median_rank = {}
    for index, chunk in enumerate(chunks):
        feature_stats = {}
        for column in feature_columns:
            valid = _finite(chunk[column]).dropna()
            feature_stats[column] = {
                "valid_n": int(len(valid)),
                "missing_n": int(len(chunk) - len(valid)),
                "mean": float(valid.mean()) if len(valid) else None,
                "variance": float(valid.var(ddof=1)) if len(valid) > 1 else None,
                "median": float(valid.median()) if len(valid) else None,
                "q10": float(valid.quantile(0.1)) if len(valid) else None,
                "q90": float(valid.quantile(0.9)) if len(valid) else None,
                "evidence_status": "SUFFICIENT_FOR_DESCRIPTION"
                if len(valid) >= minimum_window_n
                else "INSUFFICIENT_SAMPLE",
            }
        for column in feature_columns:
            median = feature_stats[column]["median"]
            quarter_median_rank.setdefault(column, []).append(median)
        output.append(
            {
                "window_index": index,
                "row_count": len(chunk),
                "start": chunk[timestamp_column].min().isoformat()
                if chunk[timestamp_column].notna().any()
                else None,
                "end": chunk[timestamp_column].max().isoformat()
                if chunk[timestamp_column].notna().any()
                else None,
                "feature_stats": feature_stats,
            }
        )
    midpoint = len(ordered) // 2
    half_stats = {}
    median_rank_trends = {}
    for column, medians in quarter_median_rank.items():
        valid_medians = pd.Series(medians, dtype="float64").dropna()
        if len(valid_medians) >= 2 and valid_medians.nunique() > 1:
            rho = float(
                pd.Series(np.arange(len(valid_medians))).corr(
                    valid_medians.rank(method="average")
                )
            )
        else:
            rho = None
        median_rank_trends[column] = {
            "spearman_rho": rho,
            "valid_quarter_count": int(len(valid_medians)),
            "interpretation": "descriptive rank trend across quarter medians; not inferential",
        }
    for column in feature_columns:
        first = _finite(ordered.iloc[:midpoint][column]).dropna()
        second = _finite(ordered.iloc[midpoint:][column]).dropna()
        enough = min(len(first), len(second)) >= minimum_window_n
        if enough:
            pooled_var = (
                (len(first) - 1) * first.var(ddof=1)
                + (len(second) - 1) * second.var(ddof=1)
            ) / max(len(first) + len(second) - 2, 1)
            pooled_sd = float(np.sqrt(pooled_var))
            smd = (
                float((second.mean() - first.mean()) / pooled_sd)
                if pooled_sd > 0
                else None
            )
            var_ratio = (
                float(second.var(ddof=1) / first.var(ddof=1))
                if first.var(ddof=1) > 0
                else None
            )
        else:
            smd = var_ratio = None
        half_stats[column] = {
            "first_half_valid_n": int(len(first)),
            "second_half_valid_n": int(len(second)),
            "analysis_method": "chronological first/second half means, pooled standardized mean difference, and sample variance ratio",
            "first_half_mean": float(first.mean()) if len(first) else None,
            "second_half_mean": float(second.mean()) if len(second) else None,
            "pooled_standardized_mean_difference": smd,
            "variance_ratio_second_over_first": var_ratio,
            "evidence_status": "DESCRIPTIVE_COMPARISON"
            if enough
            else "INSUFFICIENT_SAMPLE",
        }
    return {
        "row_count": len(ordered),
        "invalid_timestamp_n": int(ordered[timestamp_column].isna().sum()),
        "unique_timestamp_n": int(ordered[timestamp_column].nunique()),
        "irregular_intervals": None
        if len(ordered) < 3
        else bool(
            not (ordered[timestamp_column].dropna().diff().dropna().nunique() == 1)
        ),
        "windows": output,
        "half_comparison": half_stats,
        "quarter_median_time_rank_spearman": median_rank_trends,
        "limitation": "Equal-row windows characterize stored observation order; they do not establish stationarity or predictive stability.",
    }


def outlier_sensitivity(values: pd.Series, *, quantile: float = 0.99) -> dict[str, Any]:
    """Report actual-tail influence on mean and standard deviation; remove nothing."""
    if not 0.5 < quantile < 1:
        raise ValueError("quantile must be between 0.5 and 1")
    valid = _finite(values).dropna()
    if not len(valid):
        return {
            "valid_n": 0,
            "tail_n": 0,
            "full_mean": None,
            "trimmed_mean": None,
            "mean_shift": None,
            "full_std": None,
            "tail_threshold": None,
        }
    threshold = float(valid.abs().quantile(quantile))
    retained = valid[valid.abs() <= threshold]
    mean = float(valid.mean())
    trimmed_mean = float(retained.mean()) if len(retained) else None
    return {
        "valid_n": int(len(valid)),
        "tail_n": int((valid.abs() > threshold).sum()),
        "quantile": quantile,
        "tail_threshold_abs": threshold,
        "full_mean": mean,
        "trimmed_mean": trimmed_mean,
        "mean_shift_after_tail_exclusion": (trimmed_mean - mean)
        if trimmed_mean is not None
        else None,
        "full_std": float(valid.std(ddof=1)) if len(valid) > 1 else None,
        "interpretation": "Sensitivity diagnostic only; actual observations retained in the source matrix and analysis.",
        "analysis_method": f"Compare full sample with actual observations beyond absolute-value quantile {quantile} excluded from sensitivity calculation",
        "uncertainty_or_limitation": "Descriptive influence measure; quantile tail is not an outlier or error label.",
    }
