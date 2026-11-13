"""Focused tests for reproducible descriptive feature quality diagnostics."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from quant.eda.features.quality.diagnostics import (
    analyze_feature_pairs,
    analyze_temporal_windows,
    outlier_sensitivity,
    verify_matrix_bundle,
)
from quant.eda.features.quality.registry import build_feature_quality_registry
from quant.eda.features.quality.research import build_quality_research


def test_pairwise_missing_data_alignment_uses_common_finite_rows():
    frame = pd.DataFrame({"a": [1, 2, np.nan, 4], "b": [2, np.nan, 6, 8]})
    result = analyze_feature_pairs(frame, ["a", "b"], minimum_pairs=2)
    assert result["pairs"][0]["paired_finite_n"] == 2
    assert result["pairs"][0]["pearson_r"] == pytest.approx(1)
    assert "serial dependence" in result["pairs"][0]["uncertainty_or_limitation"]


def test_constant_feature_correlations_remain_undefined():
    result = analyze_feature_pairs(pd.DataFrame({"a": [3] * 40, "b": range(40)}), ["a", "b"])
    pair = result["pairs"][0]
    assert pair["pearson_r"] is None
    assert pair["spearman_rho"] is None
    assert pair["undefined_reason"] == "constant feature in aligned sample"
    assert result["features"]["a"]["constant"] is True


def test_short_pair_sample_is_explicitly_undefined():
    result = analyze_feature_pairs(pd.DataFrame({"a": [1, 2], "b": [2, 4]}), ["a", "b"])
    assert result["pairs"][0]["spearman_rho"] is None
    assert result["pairs"][0]["undefined_reason"] == "insufficient paired observations"


def test_short_temporal_window_reports_insufficient_evidence():
    frame = pd.DataFrame({"observation_timestamp": pd.date_range("2020-01-01", periods=3), "x": [1, 2, 3]})
    result = analyze_temporal_windows(frame, ["x"], windows=3, minimum_window_n=2)
    assert [window["feature_stats"]["x"]["evidence_status"] for window in result["windows"]] == [
        "INSUFFICIENT_SAMPLE"
    ] * 3


def test_irregular_timestamp_intervals_are_reported():
    frame = pd.DataFrame({"observation_timestamp": ["2020-01-01", "2020-01-02", "2020-01-10"], "x": [1, 2, 3]})
    result = analyze_temporal_windows(frame, ["x"], windows=1)
    assert result["irregular_intervals"] is True


def test_outlier_sensitivity_reports_actual_tail_without_mutating_input():
    values = pd.Series([1.0] * 99 + [100.0])
    before = values.copy()
    result = outlier_sensitivity(values)
    assert result["valid_n"] == 100
    assert result["tail_n"] == 1
    assert result["mean_shift_after_tail_exclusion"] < 0
    pd.testing.assert_series_equal(values, before)


def test_diagnostics_are_deterministic():
    frame = pd.DataFrame({"a": [1, 2, 3, 4], "b": [1, 4, 9, 16]})
    assert analyze_feature_pairs(frame, ["a", "b"], minimum_pairs=2) == analyze_feature_pairs(frame, ["a", "b"], minimum_pairs=2)
    assert outlier_sensitivity(frame["b"]) == outlier_sensitivity(frame["b"])


def test_bundle_manifest_verification_and_stable_feature_ids():
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / "research/features/matrices/2026-11-13_snapshot_783"
    verified = verify_matrix_bundle(root)
    assert verified["feature_count"] == 16
    assert "close_location_value" in verified["feature_ids"]
    assert verified["database_snapshot_id"] == "783:783:"


def test_bundle_hash_mismatch_fails_closed(tmp_path):
    source = __import__("pathlib").Path(__file__).resolve().parents[2] / "research/features/matrices/2026-11-13_snapshot_783"
    import shutil

    shutil.copytree(source, tmp_path / "bundle")
    manifest_path = tmp_path / "bundle/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["matrix_files"]["cot_positioning"]["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_matrix_bundle(tmp_path / "bundle")


def test_registry_generation_is_stable_and_matches_registered_feature_ids():
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    matrix = repo / "research/features/matrices/2026-11-13_snapshot_783"
    quality = repo / "research/features/quality"
    first = build_feature_quality_registry(matrix, quality)
    second = build_feature_quality_registry(matrix, quality)
    assert first == second
    assert len(first["features"]) == 16
    assert len({feature["feature_id"] for feature in first["features"]}) == 16
    assert all(feature["engineering_validation_status"] == "ENGINEERING_VALID" for feature in first["features"])
    assert all(feature["feature_family"] != feature["feature_id"] for feature in first["features"])


def test_full_research_outputs_are_reproducible_from_stored_matrices():
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    matrix = repo / "research/features/matrices/2026-11-13_snapshot_783"
    first = build_quality_research(matrix)
    second = build_quality_research(matrix)
    assert first == second
    assert set(first) == {"redundancy_analysis.json", "temporal_stability.json", "robustness_analysis.json"}


def test_bundle_implementation_hash_mismatch_fails_closed(tmp_path):
    from pathlib import Path
    import shutil

    source = Path(__file__).resolve().parents[2] / "research/features/matrices/2026-11-13_snapshot_783"
    shutil.copytree(source, tmp_path / "bundle")
    manifest_path = tmp_path / "bundle/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    first_implementation = next(iter(manifest["implementation_hashes"]))
    manifest["implementation_hashes"][first_implementation] = "0" * 64
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="artifact SHA-256 mismatch"):
        verify_matrix_bundle(tmp_path / "bundle")
