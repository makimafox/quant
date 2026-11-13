"""Synthetic software checks for the Phase 77 raw diagnostics only."""
import numpy as np
import pandas as pd
import pytest
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from quant.eda.features.temporal_diagnostics import first_difference, nonoverlap_indices
from quant.eda.features.temporal_diagnostics import next_export_basename
from research.quant.phase77 import analyze_raw_dependence as analysis
from research.quant.phase77.analyze_raw_dependence import (
    build_nonoverlap,
    exact_lag_acf,
    raw_transforms,
)


def test_exact_lag_acf_keeps_source_positions_when_values_are_missing():
    result = exact_lag_acf([1.0, 2.0, np.nan, 4.0, 5.0], 1)
    assert result["pairwise_n"] == 2
    assert result["estimate"] == 1.0


def test_raw_returns_do_not_bridge_an_invalid_source_row():
    bars = pd.DataFrame({
        "symbol": ["X", "X", "X", "X"],
        "trade_date": pd.date_range("2020-01-01", periods=4),
        "open": [10.0, 11.0, 12.0, 13.0],
        "high": [11.0, 12.0, 13.0, 14.0],
        "low": [9.0, 10.0, 11.0, 12.0],
        "close": [10.0, 11.0, 12.0, 13.0],
        "price_status": ["observed", "observed", "invalid_close", "observed"],
        "ohlc_valid": [True, True, False, True],
    })
    _, values = raw_transforms(bars)
    returns = values["log_return"]
    assert np.isnan(returns[0])
    assert np.isfinite(returns[1])
    assert np.isnan(returns[2])
    assert np.isnan(returns[3])


def test_required_history_offsets_select_disjoint_endpoint_windows():
    values = np.arange(70, dtype=float)
    result = build_nonoverlap(values, required_history=21)
    assert len(result) == 21
    endpoints = nonoverlap_indices(len(values), 21, offset=0)
    assert np.array_equal(endpoints, np.array([20, 41, 62]))
    assert result[0]["selected_endpoints"] == len(endpoints)
    assert result[0]["elapsed_source_row_spacing"] == 21


def test_constant_series_acf_is_explicitly_undefined():
    result = exact_lag_acf([2.0, 2.0, 2.0, 2.0], 1)
    assert result == {"estimate": None, "pairwise_n": 3}


def test_feature_changes_preserve_missing_adjacencies():
    changes = first_difference([1.0, 3.0, np.nan, 8.0, 11.0])
    assert np.isnan(changes[0])
    assert changes[1] == 2.0
    assert np.isnan(changes[2])
    assert np.isnan(changes[3])
    assert changes[4] == 3.0


def test_raw_return_and_range_transforms_match_hand_calculation():
    bars = pd.DataFrame({
        "symbol": ["X"] * 3,
        "trade_date": pd.date_range("2020-01-01", periods=3),
        "open": [10.0, 11.0, 12.0], "high": [12.0, 13.0, 14.0],
        "low": [8.0, 9.0, 10.0], "close": [10.0, 11.0, 12.0],
        "price_status": ["observed"] * 3, "ohlc_valid": [True] * 3,
    })
    _, values = raw_transforms(bars)
    assert np.isnan(values["log_return"][0])
    assert values["log_return"][1] == pytest.approx(np.log(1.1))
    assert values["log_high_low_range"][0] == pytest.approx(np.log(1.5))
    assert values["close_scaled_range"][0] == pytest.approx(0.4)


def test_verified_read_rejects_cohort_snapshot_mismatch(tmp_path, monkeypatch):
    class Scalar:
        def __init__(self, value): self.value = value
        def scalar_one(self): return self.value

    class Connection:
        def __init__(self): self.rollback_called = False
        def __enter__(self): return self
        def __exit__(self, *_): return False
        def exec_driver_sql(self, sql): assert "REPEATABLE READ READ ONLY" in sql
        def execute(self, statement):
            query = str(statement)
            if "transaction_read_only" in query: return Scalar("on")
            if "txid_current_snapshot" in query: return Scalar("wrong-snapshot")
            return Scalar(pd.Timestamp("2026-01-01", tz="UTC"))
        def rollback(self): self.rollback_called = True

    connection = Connection()
    class Engine:
        def connect(self): return connection

    manifest = {"snapshot_id": "registered-snapshot", "row_count": 1,
                "registered_source_fingerprint_sha256": "expected-fingerprint"}
    (tmp_path / "raw_cohort_manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(analysis, "OUT", tmp_path)
    monkeypatch.setattr(analysis, "get_engine", lambda: Engine())
    monkeypatch.setattr(analysis, "build_multi_dataset_feature_registry", lambda: {
        "fixture": SimpleNamespace(dataset_id="public.market_prices", source_columns=("symbol", "trade_date"))
    })
    monkeypatch.setattr(analysis.pd, "read_sql", lambda *_args, **_kwargs: pd.DataFrame({"symbol": ["X"], "trade_date": ["2020-01-01"]}))
    monkeypatch.setattr(analysis, "_frame_digest", lambda _frame: "expected-fingerprint")
    with pytest.raises(RuntimeError, match="Cohort mismatch"):
        analysis.verified_read()
    assert connection.rollback_called


def test_phase77_figure_manifest_hashes_sources_and_versioned_exports():
    root = Path(__file__).resolve().parents[2]
    manifest = json.loads((root / "reports/figures/phase77/figure_manifest.json").read_text())
    assert len(manifest["figures"]) == 7
    for figure in manifest["figures"]:
        basenames = set()
        for source in figure["source_artifacts"]:
            assert hashlib.sha256((root / source["path"]).read_bytes()).hexdigest() == source["sha256"]
        for output in figure["output_files"]:
            path = root / output["path"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == output["sha256"]
            assert path.name.startswith("2026-11-13_phase77_")
            basenames.add(path.stem)
        assert len(basenames) == 1
        assert {Path(output["path"]).suffix for output in figure["output_files"]} == {".png", ".svg", ".pdf"}
    overlap = next(item for item in manifest["figures"] if item["figure_id"] == "phase77_overlap_decomposition")
    assert overlap["figure_type"] == "PROTOCOL"
    assert next_export_basename(root / "reports/figures/phase77", "2026-11-13_phase77_raw_return_acf") != "2026-11-13_phase77_raw_return_acf"
