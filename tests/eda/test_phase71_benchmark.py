from pathlib import Path

import pytest
import pandas as pd

from quant.eda.features.benchmark.matrix import build_research_matrix
from quant.eda.features.benchmark import matrix as benchmark_matrix

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = ROOT / "research/features/matrices/2026-11-13_snapshot_783"
QUALITY = ROOT / "research/features/quality/feature_quality_registry.json"


def _matrix(**kwargs):
    return build_research_matrix(
        dataset="market_prices", snapshot_dir=SNAPSHOT, quality_registry=QUALITY,
        verify=False, **kwargs,
    )


def test_default_matrix_selects_retain_only_and_preserves_lineage_and_missingness():
    result = _matrix(instruments="XAUUSD", feature_families="volatility")

    assert set(result.attrs["selection_dispositions"]) == {"RETAIN"}
    assert "realized_volatility_20@1.0.0" in result.attrs["feature_columns"]
    assert "parkinson_volatility_20@1.0.0" not in result.attrs["feature_columns"]
    assert result["observation_timestamp"].is_monotonic_increasing
    assert result["source_snapshot_id"].nunique() == 1
    assert "source_lineage" in result and result["source_lineage"].notna().all()
    assert result["realized_volatility_20@1.0.0"].isna().any()
    assert result.attrs["availability_status"] == "HISTORICAL_DESCRIPTIVE_ONLY"
    assert result.attrs["predictive_evaluation_eligible"] is False
    assert result.attrs["target_generation_performed"] is False


def test_warning_feature_requires_explicit_acknowledgement():
    with pytest.raises(ValueError, match="acknowledge_warning"):
        _matrix(features="macro_change_acceleration", include_warning=True)

    result = build_research_matrix(
        dataset="macro_indicators", snapshot_dir=SNAPSHOT, quality_registry=QUALITY,
        verify=False, features="macro_change_acceleration", include_warning=True,
        acknowledge_warning=True,
    )
    assert result.attrs["feature_columns"] == ["macro_change_acceleration@1.0.0"]


def test_redundant_feature_is_available_only_when_explicitly_included():
    with pytest.raises(ValueError, match="no feature columns"):
        _matrix(features="garman_klass_volatility_20")
    result = _matrix(features="garman_klass_volatility_20", include_redundant=True)
    assert result.attrs["feature_columns"] == ["garman_klass_volatility_20@1.0.0"]


def test_matrix_rejects_cross_source_join_requests():
    with pytest.raises(ValueError, match="cross-source joins are unsupported"):
        build_research_matrix(dataset="market_prices+macro_indicators")


def test_matrix_rejects_rows_from_mixed_source_snapshots(monkeypatch):
    mixed = pd.DataFrame({
        "dataset_id": ["public.market_prices", "public.market_prices"],
        "source_snapshot_id": ["snapshot-a", "snapshot-b"],
    })
    mixed.attrs["database_snapshot_id"] = "snapshot-a"
    monkeypatch.setattr(benchmark_matrix, "_load_matrix", lambda **_: mixed)

    with pytest.raises(ValueError, match="mixed or unexpected source snapshots"):
        build_research_matrix(dataset="market_prices", verify=False)


def test_matrix_verifies_snapshot_manifest_and_hashes():
    result = build_research_matrix(
        dataset="cot_positioning", snapshot_dir=SNAPSHOT, quality_registry=QUALITY,
        instruments="GOLD", features="cot_net_position_share", verify=True,
    )
    assert result.attrs["verification"]["database_snapshot_id"] == "783:783:"
    assert result.attrs["verification"]["matrices"]["cot_positioning"]["sha256"]
