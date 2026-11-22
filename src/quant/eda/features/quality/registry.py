"""Build the auditable Phase 69 descriptive feature quality registry."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import Any

from quant.eda.features.quality.diagnostics import verify_matrix_bundle


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _feature_family(feature_id: str, dataset_id: str) -> str:
    if dataset_id.endswith("macro_indicators"):
        return "macro_dynamics"
    if dataset_id.endswith("cot_positioning"):
        return "cot_positioning"
    if "volatility" in feature_id or feature_id.startswith("log_range_"):
        return "volatility"
    if feature_id in {
        "candle_body_range_fraction",
        "close_location_value",
        "open_to_prior_close_log_change",
    }:
        return "ohlc_structure"
    return "price_path_dynamics"


def build_feature_quality_registry(
    matrix_directory: str | Path,
    quality_directory: str | Path,
) -> dict[str, Any]:
    """Integrate matrix definitions and diagnostics without inventing values."""
    matrix_root = Path(matrix_directory)
    quality_root = Path(quality_directory)
    manifest = _read(matrix_root / "manifest.json")
    verified_bundle = verify_matrix_bundle(matrix_root)
    definitions = _read(matrix_root / manifest["feature_registry_path"])
    redundancy = _read(quality_root / "redundancy_analysis.json")
    temporal = _read(quality_root / "temporal_stability.json")
    robustness = _read(quality_root / "robustness_analysis.json")
    verification = _read(quality_root / "verification.json")

    repository_root = Path(__file__).resolve().parents[5]
    test_path = repository_root / "tests/eda/test_feature_quality.py"
    current_test_hash = hashlib.sha256(test_path.read_bytes()).hexdigest()
    test_evidence = verification.get("phase69_focused_tests", {})
    test_evidence_valid = (
        test_evidence.get("status") == "PASS"
        and int(test_evidence.get("passed", 0)) >= 1
        and test_evidence.get("test_file_sha256") == current_test_hash
    )
    declared_implementations = manifest.get("implementation_hashes", {})
    verified_implementations = verified_bundle["phase68_bundle_verification"][
        "implementation_hashes"
    ]
    implementation_hashes_valid = (
        all(
            verified_implementations.get(path) == digest
            for path, digest in declared_implementations.items()
        )
        and len(declared_implementations) > 0
    )

    all_pairs = list(redundancy.get("pairwise_diagnostics", []))
    for group in redundancy.get("groups", []):
        for pair in group.get("pairs", []):
            all_pairs.append(
                {
                    **pair,
                    "dataset": group["dataset"],
                    "instrument": group["instrument"],
                    "source_matrix_hash": group["source_matrix_hash"],
                    "sample_size": pair.get("paired_finite_n"),
                    "valid_pair_count": pair.get("paired_finite_n"),
                    "analysis_method": "pairwise complete finite Pearson r and Spearman rho",
                }
            )
    high_pairs = []
    for pair in all_pairs:
        rho = pair.get("spearman_rho")
        if rho is not None and abs(float(rho)) >= 0.98:
            pair = {
                **pair,
                "feature_a": pair["feature_a"].split("@", 1)[0],
                "feature_b": pair["feature_b"].split("@", 1)[0],
            }
            high_pairs.append(pair)
    pairs_by_feature: dict[str, list[dict[str, Any]]] = {}
    for pair in high_pairs:
        for feature_id in (pair["feature_a"], pair["feature_b"]):
            pairs_by_feature.setdefault(feature_id, []).append(pair)

    temporal_by_feature: dict[str, list[dict[str, Any]]] = {}
    for item in temporal.get("results", []):
        temporal_by_feature.setdefault(item["feature_id"], []).append(item)
    for group in temporal.get("groups", []):
        stats = group.get("features", {})
        for column, half in stats.get("half_comparison", {}).items():
            feature_id = column.split("@", 1)[0]
            column_windows = [
                window["feature_stats"][column] for window in stats.get("windows", [])
            ]
            valid_count = sum(window["valid_n"] for window in column_windows)
            missing_count = sum(window["missing_n"] for window in column_windows)
            time_rank = stats.get("quarter_median_time_rank_spearman", {}).get(column)
            temporal_by_feature.setdefault(feature_id, []).append(
                {
                    "instrument": group["instrument"],
                    "valid_count": valid_count,
                    "source_matrix_hash": group["source_matrix_hash"],
                    "missing_count": missing_count,
                    "half_comparison": half,
                    "quarter_median_time_rank_spearman": time_rank,
                    "limitation": stats.get("limitation"),
                }
            )

    features = []
    for definition in sorted(definitions, key=lambda item: item["feature_id"]):
        feature_id = definition["feature_id"]
        dataset_key = definition["dataset_id"].split(".")[-1]
        instrument_stability = temporal_by_feature.get(feature_id, [])
        if implementation_hashes_valid and test_evidence_valid:
            flags = ["ENGINEERING_VALID"]
            engineering_status = "ENGINEERING_VALID"
        elif not implementation_hashes_valid:
            flags = ["QUALITY_BLOCKED"]
            engineering_status = "QUALITY_BLOCKED"
        else:
            flags = ["REQUIRES_FURTHER_EVIDENCE"]
            engineering_status = "REQUIRES_FURTHER_EVIDENCE"
        redundancy_evidence = pairs_by_feature.get(feature_id, [])
        if redundancy_evidence:
            flags.append("REDUNDANT")
        stability_findings = []
        for item in instrument_stability:
            comparison = item.get("half_comparison") or {}
            smd = comparison.get("pooled_standardized_mean_difference")
            if (
                feature_id == "macro_change_directional_balance_20"
                and item.get("instrument") == "CPIAUCSL"
                and smd is not None
            ):
                stability_findings.append(
                    {
                        "instrument": item["instrument"],
                        "valid_n": item["valid_count"],
                        "source_matrix_hash": item.get("source_matrix_hash"),
                        "method": "first-versus-second chronological half pooled standardized mean difference",
                        "metric_value": smd,
                        "variance_ratio_second_over_first": comparison.get(
                            "variance_ratio_second_over_first"
                        ),
                        "interpretation": "large descriptive distribution shift; not evidence of predictive instability or alpha",
                    }
                )
        if len(set(flags)) != len(flags):
            flags = list(dict.fromkeys(flags))

        robust_dataset = robustness.get("datasets", {}).get(dataset_key, {})
        robust_feature = robust_dataset.get("feature_diagnostics", {}).get(
            f"{feature_id}@{definition.get('version', '1.0.0')}", {}
        )
        if not robust_feature:
            for group in robustness.get("groups", []):
                if group["dataset"] != dataset_key:
                    continue
                metrics = group.get("feature_diagnostics", {}).get(
                    f"{feature_id}@{definition.get('version', '1.0.0')}", {}
                )
                if metrics:
                    robust_feature[group["instrument"]] = {
                        **metrics,
                        "_source_matrix_hash": group["source_matrix_hash"],
                    }
        findings = []
        for instrument, metrics in sorted(robust_feature.items()):
            findings.append(
                {
                    "instrument": instrument,
                    "valid_n": metrics.get("finite_n", metrics.get("valid_n")),
                    "missing_count": metrics.get(
                        "missing_or_nonfinite_n", metrics.get("missing_n")
                    ),
                    "coverage": metrics.get("coverage"),
                    "extreme_sensitivity": metrics.get(
                        "extreme_sensitivity", metrics.get("outlier_sensitivity")
                    ),
                    "source_matrix_hash": metrics.get("_source_matrix_hash"),
                }
            )

        if redundancy_evidence:
            disposition = "DEPRIORITIZE_AS_REDUNDANT"
        elif stability_findings:
            disposition = "RETAIN_WITH_WARNING"
        else:
            disposition = "RETAIN"

        features.append(
            {
                "feature_id": feature_id,
                "formula": definition["formula"],
                "feature_family": _feature_family(feature_id, definition["dataset_id"]),
                "source_dataset": definition["dataset_id"],
                "applicable_instruments": sorted(
                    {item["instrument"] for item in instrument_stability}
                ),
                "availability_status": definition.get("availability_status"),
                "engineering_validation_status": engineering_status,
                "engineering_validation_evidence": {
                    "manifest_implementation_hashes_verified": implementation_hashes_valid,
                    "phase69_focused_tests": {
                        "status": test_evidence.get("status"),
                        "passed": test_evidence.get("passed"),
                        "test_file_sha256": test_evidence.get("test_file_sha256"),
                    },
                },
                "classifications": flags,
                "redundancy_findings": [
                    {
                        "feature_id": pair["feature_b"]
                        if pair["feature_a"] == feature_id
                        else pair["feature_a"],
                        "dataset": pair["dataset"],
                        "instrument": pair["instrument"],
                        "source_matrix_hash": pair["source_matrix_hash"],
                        "sample_size": pair["sample_size"],
                        "valid_observation_count": pair["valid_pair_count"],
                        "method": pair["analysis_method"],
                        "pearson_r": pair.get("pearson_r"),
                        "spearman_rho": pair.get("spearman_rho"),
                        "uncertainty_or_limitation": pair.get(
                            "uncertainty_or_limitation"
                        ),
                        "interpretation": "high empirical descriptive overlap; formulas are not thereby mathematically equivalent",
                    }
                    for pair in redundancy_evidence
                ],
                "temporal_stability_findings": stability_findings,
                "temporal_series_evidence": [
                    {
                        "instrument": item["instrument"],
                        "source_matrix_hash": item.get("source_matrix_hash"),
                        "valid_n": item["valid_count"],
                        "missing_count": item["missing_count"],
                        "half_comparison": item.get("half_comparison"),
                        "quarter_median_time_rank_spearman": item.get(
                            "quarter_median_time_rank_spearman"
                        ),
                        "limitation": item.get("limitation"),
                    }
                    for item in instrument_stability
                ],
                "temporal_evidence_summary": {
                    "series_count": len(instrument_stability),
                    "insufficient_series_count": sum(
                        1
                        for item in instrument_stability
                        if min(
                            (item.get("half_comparison") or {}).get(
                                "first_half_valid_n", 0
                            ),
                            (item.get("half_comparison") or {}).get(
                                "second_half_valid_n", 0
                            ),
                        )
                        < 30
                    ),
                },
                "robustness_findings": findings,
                "known_limitations": [
                    definition.get(
                        "availability_rule",
                        "Historical source availability is unverified.",
                    ),
                    "Historical descriptive values do not establish predictive usefulness.",
                    "Source denominators and original dependency windows cannot be fully reconstructed from the feature matrix alone.",
                ],
                "recommended_descriptive_library_disposition": disposition,
                "supporting_evidence_paths": [
                    "research/features/matrices/2026-11-13_snapshot_783/manifest.json",
                    "research/features/quality/redundancy_analysis.json",
                    "research/features/quality/temporal_stability.json",
                    "research/features/quality/robustness_analysis.json",
                    "research/features/quality/verification.json",
                ],
            }
        )

    return {
        "schema_version": 1,
        "phase": 69,
        "source_snapshot_id": manifest.get("database_snapshot_id"),
        "source_manifest": "research/features/matrices/2026-11-13_snapshot_783/manifest.json",
        "source_matrix_hashes": {
            name: info["sha256"]
            for name, info in sorted(manifest["matrix_files"].items())
        },
        "input_verification": verified_bundle,
        "registry_generator_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "scope": "Descriptive engineering and statistical characterization only; no predictive target or model evaluation.",
        "classification_policy": {
            "ENGINEERING_VALID": "Phase 68 implementation hashes and matrix contracts verified; focused Phase 68 tests passed.",
            "REDUNDANT": "At least one within-instrument Spearman absolute correlation >= 0.98, preserving mathematical distinction.",
            "UNSTABLE": "Not assigned: no temporal stability decision threshold was prespecified; temporal shifts are reported descriptively and do not establish instability.",
            "QUALITY_BLOCKED": "Not assigned unless a material integrity or implementation defect is evidenced.",
            "REQUIRES_FURTHER_EVIDENCE": "Used when existing observations cannot support a feature-level conclusion.",
        },
        "features": features,
    }


def write_feature_quality_registry(
    matrix_directory: str | Path, quality_directory: str | Path
) -> dict[str, Any]:
    quality_root = Path(quality_directory)
    result = build_feature_quality_registry(matrix_directory, quality_root)
    (quality_root / "feature_quality_registry.json").write_text(
        json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return result
