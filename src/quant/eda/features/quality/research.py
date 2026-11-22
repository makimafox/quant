"""Rebuild Phase 69 redundancy, temporal, and robustness artifacts from CSVs."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quant.eda.features.quality.diagnostics import (
    analyze_feature_pairs,
    analyze_temporal_windows,
    outlier_sensitivity,
    verify_matrix_bundle,
)


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def build_quality_research(matrix_directory: str | Path) -> dict[str, dict[str, Any]]:
    """Run all three analyses by dataset and instrument without cross-pooling."""
    root = Path(matrix_directory)
    verified = verify_matrix_bundle(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    redundancy_groups = []
    temporal_groups = []
    robustness_groups = []
    matrix_index = {}
    definitions = json.loads(
        (root / manifest["feature_registry_path"]).read_text(encoding="utf-8")
    )
    formula_groups: dict[str, list[str]] = {}
    for definition in definitions:
        formula_groups.setdefault(definition["formula"], []).append(
            definition["feature_id"]
        )
    exact_formula_duplicates = [
        {
            "feature_ids": sorted(ids),
            "formula": formula,
            "interpretation": "same registered expression; inspect population/dependency semantics before consolidation",
        }
        for formula, ids in sorted(formula_groups.items())
        if len(ids) > 1
    ]
    formula_by_id = {item["feature_id"]: item["formula"] for item in definitions}
    formula_review = []

    for name, metadata in sorted(verified["matrices"].items()):
        frame = pd.read_csv(root / metadata["path"])
        info = manifest["matrices"][name]
        feature_columns = info["feature_columns"]
        matrix_index[name] = {
            "path": metadata["path"],
            "sha256": metadata["sha256"],
            "row_count": len(frame),
        }
        for instrument, group in frame.groupby(
            "instrument_id", sort=True, dropna=False
        ):
            group = group.reset_index(drop=True)
            label = str(instrument)
            pairs = analyze_feature_pairs(group, feature_columns)
            for pair in pairs["pairs"]:
                feature_a = pair["feature_a"].split("@", 1)[0]
                feature_b = pair["feature_b"].split("@", 1)[0]
                formula_review.append(
                    {
                        "dataset": name,
                        "instrument": label,
                        "feature_a": feature_a,
                        "feature_b": feature_b,
                        "formula_a": formula_by_id[feature_a],
                        "formula_b": formula_by_id[feature_b],
                        "identical_registered_expression": formula_by_id[feature_a]
                        == formula_by_id[feature_b],
                        "interpretation": "Expression comparison only; no symbolic algebraic equivalence claim.",
                    }
                )
            redundancy_groups.append(
                {
                    "dataset": name,
                    "instrument": label,
                    "source_matrix_hash": metadata["sha256"],
                    **pairs,
                }
            )
            time_result = analyze_temporal_windows(group, feature_columns)
            temporal_groups.append(
                {
                    "dataset": name,
                    "instrument": label,
                    "source_matrix_hash": metadata["sha256"],
                    "features": time_result,
                }
            )
            timestamp = pd.to_datetime(
                group["observation_timestamp"], errors="coerce", utc=True
            )
            intervals = (
                timestamp.sort_values().diff().dropna().dt.total_seconds() / 86400
            )
            median_interval = float(intervals.median()) if len(intervals) else None
            robust_features = {}
            for column in feature_columns:
                values = pd.to_numeric(group[column], errors="coerce")
                finite = values.where(np.isfinite(values)).dropna()
                robust_features[column] = {
                    "valid_n": int(len(finite)),
                    "missing_n": int(len(group) - len(finite)),
                    "coverage": float(len(finite) / len(group)) if len(group) else None,
                    "constant": bool(len(finite) > 0 and finite.nunique() == 1),
                    "outlier_sensitivity": outlier_sensitivity(values),
                }
            robustness_groups.append(
                {
                    "dataset": name,
                    "instrument": label,
                    "source_matrix_hash": metadata["sha256"],
                    "row_count": len(group),
                    "duplicate_timestamp_count": int(
                        group["observation_timestamp"].duplicated().sum()
                    ),
                    "invalid_timestamp_count": int(timestamp.isna().sum()),
                    "median_interval_days": median_interval,
                    "irregular_intervals": None
                    if len(intervals) < 2
                    else bool(intervals.nunique() != 1),
                    "feature_diagnostics": robust_features,
                    "provenance_integrity": {
                        column: {
                            "missing_count": int(group[column].isna().sum()),
                            "row_count": len(group),
                        }
                        for column in (
                            "lineage_ref",
                            "source_lineage",
                            "computation_hash",
                            "feature_versions",
                        )
                        if column in group.columns
                    },
                }
            )

    skipped = [
        {
            "diagnostic": "conditional or multivariate redundancy",
            "reason": "No prespecified conditioning design; pairwise analysis is the justified descriptive scope.",
        },
        {
            "diagnostic": "cross-source temporal comparison",
            "reason": "Source availability clocks are unverified; cross-source PIT joins are unauthorized.",
        },
        {
            "diagnostic": "regime-dependent descriptive behavior",
            "reason": "No preregistered regime labels or definitions exist in the stored matrices; regimes are not inferred after observing the feature series.",
        },
        {
            "diagnostic": "zero-denominator and constant source-window reconstruction",
            "reason": "Stored matrices contain derived features, not the full source dependencies needed to distinguish zero denominators from invalid or missing source values.",
        },
        {
            "diagnostic": "warm-up versus source-missing attribution",
            "reason": "A feature NaN is retained but the matrix does not encode a per-value reason code separating warm-up from source missingness.",
        },
        {
            "diagnostic": "numerical precision sensitivity",
            "reason": "Original source precision and an independent source-level feature recomputation are unavailable in the stored feature matrix.",
        },
        {
            "diagnostic": "source dependency lineage re-derivation",
            "reason": "Lineage hashes are checked for presence, but original dependency rows are not included for re-hashing.",
        },
        {
            "diagnostic": "parameter sensitivity of the registered lookbacks",
            "reason": "The source dependency values required to recompute alternative windows are not in the feature matrices; changing registered formulas is outside this audit.",
        },
        {
            "diagnostic": "feature-level deterministic replay from source rows",
            "reason": "The source dependency rows are not part of this immutable feature-matrix bundle; only diagnostic replay from the stored feature values is performed.",
        },
        {
            "diagnostic": "predictive or causal evaluation",
            "reason": "Targets and predictive evaluation are outside the authorization and evidence scope.",
        },
    ]
    shared = {
        "phase": 69,
        "source_snapshot_id": verified["database_snapshot_id"],
        "source_manifest_sha256": verified["manifest_sha256"],
        "source_matrices": matrix_index,
        "analysis_code_hashes": {
            "diagnostics.py": hashlib.sha256(
                Path(__file__).with_name("diagnostics.py").read_bytes()
            ).hexdigest(),
            "research.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
        "scope": "Historical descriptive only; no targets, models, warehouse reads, or cross-source joins.",
    }
    return {
        "redundancy_analysis.json": {
            **shared,
            "analysis": "within-dataset and within-instrument Pearson/Spearman, variance, and coverage",
            "thresholds": {
                "minimum_pair_count": 30,
                "high_rank_overlap_abs_spearman": 0.98,
                "interpretation": "descriptive flag only; not mathematical or predictive equivalence",
            },
            "groups": redundancy_groups,
            "mathematical_relationships": exact_formula_duplicates,
            "pair_formula_review": formula_review,
            "skipped_diagnostics": skipped,
        },
        "temporal_stability.json": {
            **shared,
            "analysis": "time-ordered equal-row quarter summaries and first-half/second-half comparisons",
            "method": "Each instrument is sorted by observation_timestamp; windows contain equal row counts. No series are pooled.",
            "minimum_window_n": 20,
            "groups": temporal_groups,
            "limitations": [
                "Unequal calendar spacing can make equal-row windows cover different durations.",
                "Temporal description does not establish long-run stationarity or predictive stability.",
            ],
            "skipped_diagnostics": skipped,
        },
        "robustness_analysis.json": {
            **shared,
            "analysis": "finite coverage, actual-tail influence, timestamp regularity, and duplicate timestamps",
            "groups": robustness_groups,
            "replay": {
                "method": "All calculations are deterministic functions of verified CSV bytes and fixed parameters.",
                "source_hashes_verified": True,
            },
            "skipped_diagnostics": skipped,
        },
    }


def write_quality_research(
    matrix_directory: str | Path, output_directory: str | Path
) -> dict[str, dict[str, Any]]:
    output = build_quality_research(matrix_directory)
    directory = Path(output_directory)
    for name, payload in output.items():
        _write(directory / name, payload)
    return output
