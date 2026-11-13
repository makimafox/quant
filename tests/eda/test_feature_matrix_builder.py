from pathlib import Path
import json

import pytest

from quant.eda.features.matrix_builder import build_feature_matrix


ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = ROOT / "research/features/matrices/2026-11-13_snapshot_783"
QUALITY = ROOT / "research/features/quality/feature_quality_registry.json"


def test_builder_filters_one_dataset_and_preserves_missing_values():
    result = build_feature_matrix(
        SNAPSHOT,
        dataset="market_prices",
        instruments="XAUUSD",
        feature_families="volatility",
        quality_registry=QUALITY,
    )

    assert set(result["dataset_id"]) == {"public.market_prices"}
    assert set(result["instrument_id"]) == {"XAUUSD"}
    assert result["observation_timestamp"].is_monotonic_increasing
    assert result.attrs["availability_status"] == "HISTORICAL_DESCRIPTIVE_ONLY"
    assert result.attrs["research_eligibility"]["PIT_VERIFIED"] is False
    assert any(result[column].isna().any() for column in result.attrs["feature_columns"])

    dated = build_feature_matrix(
        SNAPSHOT,
        dataset="market_prices",
        instruments="XAUUSD",
        features="parkinson_volatility_20",
        start_date="2020-01-01",
        end_date="2020-12-31",
        quality_registry=QUALITY,
    )
    assert dated["observation_timestamp"].between("2020-01-01", "2020-12-31").all()


def test_builder_applies_feature_and_curated_disposition_filters():
    result = build_feature_matrix(
        SNAPSHOT,
        dataset="market_prices",
        instruments=["XAUUSD", "^VIX"],
        features="parkinson_volatility_20",
        dispositions="DEPRIORITIZE_AS_REDUNDANT",
        quality_registry=QUALITY,
    )

    assert result.attrs["feature_columns"] == ["parkinson_volatility_20@1.0.0"]
    assert set(result["instrument_id"]) == {"XAUUSD", "^VIX"}
    expected = result.sort_values(["instrument_id", "observation_timestamp"], kind="mergesort")
    assert result.index.equals(expected.index)


def test_builder_rejects_cross_dataset_selection():
    with pytest.raises(ValueError, match="unsupported dataset"):
        build_feature_matrix(SNAPSHOT, dataset="market_prices+macro_indicators")


def test_builder_rejects_invalid_date_range():
    with pytest.raises(ValueError, match="start_date"):
        build_feature_matrix(
            SNAPSHOT,
            dataset="cot_positioning",
            start_date="2021-01-01",
            end_date="2020-01-01",
            quality_registry=QUALITY,
        )


def test_builder_rejects_quality_registry_from_another_snapshot(tmp_path):
    payload = json.loads(QUALITY.read_text())
    payload["source_snapshot_id"] = "other-snapshot"
    stale_registry = tmp_path / "quality.json"
    stale_registry.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="quality registry snapshot"):
        build_feature_matrix(
            SNAPSHOT,
            dataset="market_prices",
            dispositions="RETAIN",
            quality_registry=stale_registry,
        )


def test_builder_rejects_quality_registry_with_stale_matrix_hashes(tmp_path):
    payload = json.loads(QUALITY.read_text())
    payload["source_matrix_hashes"]["market_prices"] = "0" * 64
    stale_registry = tmp_path / "quality_stale_hash.json"
    stale_registry.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="quality registry matrix hashes"):
        build_feature_matrix(
            SNAPSHOT,
            dataset="market_prices",
            dispositions="RETAIN",
            quality_registry=stale_registry,
        )
