"""Deterministic descriptive diagnostics for versioned feature matrices."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quant.eda.features.contracts import verify_data_use_authorization


DIAGNOSTIC_VERSION = 1
AVAILABILITY_STATUS = "HISTORICAL_DESCRIPTIVE_ONLY"
MINIMUM_PAIRED_ROWS = 30
REDUNDANCY_THRESHOLD = 0.98


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _feature_columns(
    matrix_info: dict[str, Any], file_info: dict[str, Any]
) -> list[str]:
    columns = matrix_info.get("feature_columns")
    if columns is None:
        columns = [column for column in file_info.get("columns", []) if "@" in column]
    if (
        not isinstance(columns, list)
        or not columns
        or any(not isinstance(c, str) for c in columns)
    ):
        raise ValueError("manifest must list feature_columns for each matrix")
    return columns


def _verify_matrix(
    root: Path, name: str, file_info: dict[str, Any], matrix_info: dict[str, Any]
):
    relative_path = Path(file_info["path"])
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError(
            f"matrix path must remain inside matrix directory: {relative_path}"
        )
    path = root / relative_path
    content = path.read_bytes()
    digest = _sha256(content)
    if digest != file_info.get("sha256"):
        raise ValueError(f"matrix SHA-256 mismatch for {name}")
    frame = pd.read_csv(path)
    if len(frame) != int(file_info["rows"]):
        raise ValueError(f"matrix row count mismatch for {name}")
    if "availability_status" not in frame:
        raise ValueError(f"matrix has no availability_status column: {name}")
    statuses = set(frame["availability_status"].dropna().astype(str).unique())
    if statuses != {AVAILABILITY_STATUS} or frame["availability_status"].isna().any():
        raise ValueError(f"matrix must be entirely {AVAILABILITY_STATUS}: {name}")
    if "available_at" not in frame or frame["available_at"].notna().any():
        raise ValueError(
            f"descriptive matrix must not contain available_at values: {name}"
        )
    if "instrument_id" not in frame:
        raise ValueError(f"matrix has no instrument_id/series grouping column: {name}")
    features = _feature_columns(matrix_info, file_info)
    missing = set(features).difference(frame.columns)
    if missing:
        raise ValueError(
            f"manifest feature columns are absent from {name}: {sorted(missing)}"
        )
    return frame, digest, features


def _verify_bundle_artifacts(root: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    repository_root = Path(__file__).resolve().parents[4]
    checks: dict[str, str] = {}

    def verify_reference(label: str, path_text: str, expected: str, base: Path) -> None:
        relative = Path(path_text)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"artifact reference escapes its root: {path_text}")
        path = base / relative
        digest = _sha256(path.read_bytes())
        if digest != expected:
            raise ValueError(f"artifact SHA-256 mismatch: {label}")
        checks[label] = digest

    if "feature_registry_path" in manifest:
        verify_reference(
            "bundle_feature_registry",
            manifest["feature_registry_path"],
            manifest["feature_registry_sha256"],
            root,
        )
    for field, label in (
        ("dataset_inventory", "dataset_inventory"),
        ("global_feature_registry", "global_feature_registry"),
        ("hypothesis_registry", "hypothesis_registry"),
        ("phase68_screening", "phase68_screening"),
    ):
        reference = manifest.get(field)
        if reference:
            verify_reference(
                label, reference["path"], reference["sha256"], repository_root
            )

    authorization = manifest.get("data_use_authorization")
    if authorization:
        verify_reference(
            "data_use_authorization",
            authorization["path"],
            authorization["sha256"],
            repository_root,
        )
        inventory_path = (
            repository_root / "research/features/data_use_authorization.json"
        )
        for dataset_id in authorization.get("dataset_scope_verified_for", []):
            verify_data_use_authorization(
                path=str(inventory_path),
                sha256=authorization["sha256"],
                dataset_id=dataset_id,
                purpose="feature_engineering",
            )

    implementation_hashes = manifest.get("implementation_hashes", {})
    for path_text, expected in implementation_hashes.items():
        verify_reference(
            f"implementation:{path_text}", path_text, expected, repository_root
        )

    inventory_reference = manifest.get("dataset_inventory")
    if inventory_reference:
        inventory = json.loads(
            (repository_root / inventory_reference["path"]).read_text(encoding="utf-8")
        )
        inventory_snapshot = inventory.get("snapshot", {}).get("snapshot")
        if inventory_snapshot != inventory_reference.get("database_snapshot_id"):
            raise ValueError(
                "dataset inventory snapshot ID differs from the manifest reference"
            )
        if inventory.get("snapshot", {}).get("db") != manifest.get("database"):
            raise ValueError("dataset inventory and matrix database names differ")
        counts = {
            item["dataset_id"].split(".")[-1]: item.get("row_count")
            for item in inventory.get("datasets", [])
        }
        for name, info in manifest.get("matrix_files", {}).items():
            if counts.get(name) != int(info["rows"]):
                raise ValueError(f"inventory row count mismatch for matrix {name}")
    if manifest.get("feature_registry_path") and manifest.get(
        "global_feature_registry"
    ):
        bundle_registry = json.loads(
            (root / manifest["feature_registry_path"]).read_text(encoding="utf-8")
        )
        global_registry = json.loads(
            (repository_root / manifest["global_feature_registry"]["path"]).read_text(
                encoding="utf-8"
            )
        )
        global_ids = {
            item["feature_id"] for item in global_registry.get("features", [])
        }
        absent = {item["feature_id"] for item in bundle_registry}.difference(global_ids)
        if absent:
            raise ValueError(
                f"canonical registry is missing batch features: {sorted(absent)}"
            )
    return {"status": "PASS", "verified_sha256": checks}


def _group_diagnostics(
    group: pd.DataFrame, feature_columns: list[str]
) -> dict[str, Any]:
    stats: dict[str, Any] = {}
    numeric: dict[str, pd.Series] = {}
    for column in feature_columns:
        values = (
            pd.to_numeric(group[column], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )
        numeric[column] = values
        stats[column] = {
            "finite_count": int(values.size),
            "coverage": float(values.size / len(group)) if len(group) else None,
            "unique_count": int(values.nunique()),
            "mean": float(values.mean()) if len(values) else None,
            "std": float(values.std(ddof=1)) if len(values) > 1 else None,
            "quantiles": (
                {
                    "q05": float(values.quantile(0.05)),
                    "q50": float(values.quantile(0.50)),
                    "q95": float(values.quantile(0.95)),
                }
                if len(values)
                else None
            ),
        }

    correlations = []
    for index, first in enumerate(feature_columns):
        for second in feature_columns[index + 1 :]:
            pair = pd.concat(
                [numeric[first], numeric[second]], axis=1, join="inner"
            ).dropna()
            rho = None
            if (
                len(pair) >= MINIMUM_PAIRED_ROWS
                and pair.iloc[:, 0].nunique() > 1
                and pair.iloc[:, 1].nunique() > 1
            ):
                rho = float(pair.iloc[:, 0].corr(pair.iloc[:, 1], method="spearman"))
            correlations.append(
                {
                    "feature_a": first,
                    "feature_b": second,
                    "paired_finite_n": int(len(pair)),
                    "spearman_rho": rho,
                    "high_redundancy_flag": bool(
                        rho is not None and abs(rho) >= REDUNDANCY_THRESHOLD
                    ),
                }
            )
    return {
        "feature_stats": stats,
        "within_instrument_feature_correlations": correlations,
    }


def build_matrix_diagnostics(matrix_directory: str | Path) -> dict[str, Any]:
    """Verify matrix inputs and compute bounded, within-series summaries.

    This function never reads source database tables, targets, or external data.
    It requires descriptive-only matrices and computes no predictive statistic.
    """
    root = Path(matrix_directory)
    manifest_path = root / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    file_entries = manifest.get("matrix_files")
    matrix_entries = manifest.get("matrices", {})
    if not isinstance(file_entries, dict) or not file_entries:
        raise ValueError("manifest has no matrix_files entries")

    verified = {}
    for name in sorted(file_entries):
        file_info = file_entries[name]
        matrix_info = matrix_entries.get(name, {})
        verified[name] = _verify_matrix(root, name, file_info, matrix_info)
    bundle_verification = _verify_bundle_artifacts(root, manifest)

    output: dict[str, Any] = {
        "diagnostic_version": DIAGNOSTIC_VERSION,
        "analysis_code_path": "src/quant/eda/features/matrix_diagnostics.py",
        "analysis_code_sha256": _sha256(Path(__file__).read_bytes()),
        "database_snapshot_id": manifest.get("database_snapshot_id"),
        "input_manifest_sha256": _sha256(manifest_bytes),
        "input_verification": {
            "status": "PASS",
            "summary": "Matrix file hashes, row counts, descriptive-only status, null available_at values, and feature columns verified.",
            "matrices": {
                name: {
                    "path": file_entries[name]["path"],
                    "sha256": digest,
                    "rows": int(len(frame)),
                    "availability_status": AVAILABILITY_STATUS,
                }
                for name, (frame, digest, _) in verified.items()
            },
        },
        "bundle_artifact_verification": bundle_verification,
        "research_scope": "Descriptive feature coverage, distributions, and within-instrument redundancy only; no targets, model fits, predictive tests, or cross-dataset joins.",
        "redundancy_rule": {
            "metric": "Spearman rank correlation",
            "minimum_paired_finite_rows": MINIMUM_PAIRED_ROWS,
            "flag_threshold_abs_rho": REDUNDANCY_THRESHOLD,
            "interpretation": "Descriptive redundancy flag only; no inferential or predictive meaning.",
        },
        "groups": {},
        "limitations": [
            "Feature rows are temporally dependent; summaries and correlations are not independent-sample inference.",
            "Inputs are HISTORICAL_DESCRIPTIVE_ONLY and have no verified historical availability timestamps.",
            "Macro statistics are computed separately by series; market and COT statistics are computed separately by instrument/commodity.",
            "No target association, alpha, model usefulness, or feature stability claim is tested.",
        ],
    }

    for name, (frame, digest, feature_columns) in verified.items():
        dataset = {
            "matrix_sha256": digest,
            "row_count": int(len(frame)),
            "features": feature_columns,
            "instruments": {},
        }
        for instrument, group in frame.groupby(
            "instrument_id", sort=True, dropna=False
        ):
            dataset["instruments"][str(instrument)] = {
                "row_count": int(len(group)),
                "availability_status": AVAILABILITY_STATUS,
                **_group_diagnostics(group, feature_columns),
            }
        output["groups"][name] = dataset
    return output


def write_matrix_diagnostics(
    matrix_directory: str | Path,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Write deterministic diagnostics JSON, including executable provenance."""
    root = Path(matrix_directory)
    result = build_matrix_diagnostics(root)
    destination = (
        Path(output_path)
        if output_path is not None
        else root / "statistical_diagnostics.json"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify and summarize historical descriptive feature matrices"
    )
    parser.add_argument("matrix_directory")
    parser.add_argument("--output")
    args = parser.parse_args()
    result = write_matrix_diagnostics(args.matrix_directory, args.output)
    print(
        json.dumps(
            {
                "input_manifest_sha256": result["input_manifest_sha256"],
                "analysis_code_sha256": result["analysis_code_sha256"],
                "matrix_rows": {
                    name: data["row_count"] for name, data in result["groups"].items()
                },
                "verification": result["input_verification"]["status"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
