"""Synthetic-only Phase32 DXY protocol contract tests; never access PostgreSQL."""
from __future__ import annotations

from datetime import date
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant.eda.phase15_1_real_baseline import _engineer_real_features
from quant.eda.target_research import build_targets
from quant.models.volatility_baseline import variance_baseline_forecasts

ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = ROOT / "reports/figures/2026-11-09_15-36-00_phase32_dxy_offline_readiness"
SPEC = importlib.util.spec_from_file_location("phase32_fingerprint_verify", RUN_DIR / "fingerprint_verify.py")
FINGERPRINT = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(FINGERPRINT)
GUARD_SPEC = importlib.util.spec_from_file_location("phase32_protocol_guards", RUN_DIR / "protocol_contract_guards.py")
GUARDS = importlib.util.module_from_spec(GUARD_SPEC)
assert GUARD_SPEC and GUARD_SPEC.loader
GUARD_SPEC.loader.exec_module(GUARDS)


def _synthetic_ohlc(n: int = 100) -> pd.DataFrame:
    increments = 0.0005 + 0.003 * np.sin(np.arange(n) / 4.0)
    close = 100.0 * np.exp(np.cumsum(increments))
    return pd.DataFrame({
        "trade_date": pd.date_range("2020-01-01", periods=n, freq="B"),
        "open": close * 0.999,
        "high": close * 1.002,
        "low": close * 0.998,
        "close": close,
    })


def test_source_fingerprint_is_deterministic_and_binds_order_keys_and_close():
    rows = [
        {"trade_date": date(2024, 1, 2), "symbol": "DX-Y.NYB", "close": 100.125},
        {"trade_date": date(2024, 1, 4), "symbol": "DX-Y.NYB", "close": 99.875},
        {"trade_date": date(2024, 1, 6), "symbol": "DX-Y.NYB", "close": 100.25},
    ]
    one = FINGERPRINT.canonical_fingerprints(rows)
    two = FINGERPRINT.canonical_fingerprints(rows)
    assert one == two
    expected = dict(one)
    FINGERPRINT.assert_expected_fingerprints(two, expected)
    mutated = [dict(rows[0]), dict(rows[1], close=99.5), dict(rows[2])]
    with pytest.raises(ValueError, match="ordered_close_sha256"):
        FINGERPRINT.assert_expected_fingerprints(FINGERPRINT.canonical_fingerprints(mutated), expected)
    changed_key = [dict(rows[0]), dict(rows[1], trade_date=date(2024, 1, 3)), dict(rows[2])]
    with pytest.raises(ValueError, match="date_key_sha256"):
        FINGERPRINT.assert_expected_fingerprints(FINGERPRINT.canonical_fingerprints(changed_key), expected)
    with pytest.raises(ValueError, match="schema"):
        FINGERPRINT.assert_expected_schema([{"column_name": "close", "data_type": "float"}], [{"column_name": "close", "data_type": "double"}])
    with pytest.raises(ValueError, match="provider_symbol"):
        FINGERPRINT.assert_expected_labels([dict(rows[0], provider_symbol="DXY")], {"provider_symbol": "not_supplied"})


def test_source_fingerprint_rejects_shuffled_duplicate_wrong_symbol_and_bad_price():
    rows = [
        {"trade_date": date(2024, 1, 2), "symbol": "DX-Y.NYB", "close": 100.0},
        {"trade_date": date(2024, 1, 3), "symbol": "DX-Y.NYB", "close": 101.0},
    ]
    with pytest.raises(ValueError, match="strictly increasing"):
        FINGERPRINT.canonical_fingerprints(list(reversed(rows)))
    with pytest.raises(ValueError, match="duplicate"):
        FINGERPRINT.canonical_fingerprints([rows[0], dict(rows[0])])
    with pytest.raises(ValueError, match="symbol identity"):
        FINGERPRINT.canonical_fingerprints([dict(rows[0], symbol="DXY")])
    with pytest.raises(ValueError, match="finite and positive"):
        FINGERPRINT.canonical_fingerprints([dict(rows[0], close=float("inf"))])


def test_cumulative_variance_targets_use_only_subsequent_native_returns_and_preserve_tail():
    close = pd.Series([100.0, 102.0, 101.0, 104.0, 103.0, 106.0, 105.0, 107.0, 108.0, 110.0, 109.0, 111.0, 112.0, 113.0, 114.0, 115.0, 116.0, 117.0, 118.0, 119.0, 120.0, 121.0, 122.0, 123.0, 124.0, 125.0, 126.0, 127.0, 128.0, 129.0],
                       index=pd.date_range("2024-01-01", periods=30, freq="D").strftime("%Y-%m-%d"))
    targets = build_targets(close, horizons=(1, 5, 20))
    increments = np.diff(np.log(close.to_numpy()))
    for h in (1, 5, 20):
        np.testing.assert_allclose(targets.iloc[0][f"forward_realized_variance_h{h}"], np.square(increments[:h]).sum())
        assert targets[f"forward_realized_variance_h{h}"].iloc[-h:].isna().all()
        assert targets[f"label_end_h{h}"].iloc[0] == close.index[h]


def test_target_builder_rejects_shuffled_duplicate_and_invalid_prices():
    labels = pd.date_range("2024-01-01", periods=25, freq="D").strftime("%Y-%m-%d")
    values = np.linspace(100.0, 110.0, len(labels))
    with pytest.raises(ValueError, match="strictly chronological"):
        build_targets(pd.Series(values, index=labels[::-1]), horizons=(1,))
    duplicate = list(labels)
    duplicate[5] = duplicate[4]
    with pytest.raises(ValueError, match="strictly chronological"):
        build_targets(pd.Series(values, index=duplicate), horizons=(1,))
    for bad in (0.0, np.nan, np.inf, -1.0):
        x = values.copy()
        x[4] = bad
        with pytest.raises(ValueError, match="finite and positive"):
            build_targets(pd.Series(x, index=labels), horizons=(1,))


def test_four_prior_features_are_unchanged_when_future_closes_are_perturbed():
    source = _synthetic_ohlc()
    base, _, _ = _engineer_real_features(source)
    origin = 50
    changed = source.copy()
    changed.loc[origin + 1 :, "close"] *= np.linspace(1.01, 1.25, len(changed) - origin - 1)
    changed.loc[origin + 1 :, "open"] = changed.loc[origin + 1 :, "close"] * 0.999
    changed.loc[origin + 1 :, "high"] = changed.loc[origin + 1 :, "close"] * 1.002
    changed.loc[origin + 1 :, "low"] = changed.loc[origin + 1 :, "close"] * 0.998
    replay, _, _ = _engineer_real_features(changed)
    panel = ["squared_return_lag1", "realized_variance_5_lag1", "realized_variance_20_lag1", "volatility_of_variance_20_lag1"]
    np.testing.assert_allclose(base.loc[:origin, panel], replay.loc[:origin, panel], equal_nan=True)
    assert base.loc[origin, panel].notna().to_numpy().all()


def test_frozen_dxy_fold_contract_has_unique_four_ids_and_purges_target_overlap():
    fold = json.loads((RUN_DIR / "fold_contract.json").read_text())
    panel = json.loads((RUN_DIR / "feature_panel_contract.json").read_text())
    assert panel["unique_feature_id_count"] == 4
    ids = [x["feature_id"] for x in panel["features"]]
    assert len(ids) == len(set(ids)) == 4
    assert fold["feature_warmup"]["source_row_index_first_valid"] == 21
    assert {h: v["eligible_origins"] for h, v in fold["horizons"].items()} == {"1": 2492, "5": 2488, "20": 2473}
    for h_text, horizon in fold["horizons"].items():
        h = int(h_text)
        assert sum(f["validation"]["n"] for f in horizon["outer_folds"]) == {1:1246, 5:1244, 20:1237}[h]
        for outer in horizon["outer_folds"]:
            first_validation = outer["validation"]["source_row_indices"][0]
            last_train = outer["train"]["source_row_indices"][1]
            assert last_train + h < first_validation
            assert outer["purge"]["n"] == h
            for inner in outer["inner_folds"]:
                first_inner_validation = inner["validation"]["source_row_indices"][0]
                last_inner_train = inner["train"]["source_row_indices"][1]
                assert last_inner_train + h < first_inner_validation
                assert inner["purge"]["n"] == h


def test_existing_ewma_baseline_contract_is_positive_and_horizon_scaled():
    train = np.array([0.01, 0.02, 0.03])
    history = [np.array([0.01, 0.02, 0.04, 0.03])]
    one = variance_baseline_forecasts(train, history, horizon=1, ewma_decay=0.94)["ewma_daily_variance"][0]
    five = variance_baseline_forecasts(train, history, horizon=5, ewma_decay=0.94)["ewma_daily_variance"][0]
    assert np.isfinite(one) and one > 0
    assert five == pytest.approx(5 * one)


def test_protocol_guards_fail_closed_on_missing_features_bad_targets_and_forecasts():
    matrix = np.ones((3, 4), dtype=float)
    assert GUARDS.validate_feature_matrix(matrix, GUARDS.EXPECTED_FEATURE_IDS).shape == (3, 4)
    with pytest.raises(ValueError, match="imputation is prohibited"):
        GUARDS.validate_feature_matrix(np.array([[1.0, 2.0, np.nan, 4.0]]), GUARDS.EXPECTED_FEATURE_IDS)
    with pytest.raises(ValueError, match="frozen four-feature"):
        GUARDS.validate_feature_matrix(np.ones((2, 5)), (*GUARDS.EXPECTED_FEATURE_IDS, "extra"))
    assert GUARDS.validate_variance_targets([0.0, 1e-6]).shape == (2,)
    for bad in ([np.nan], [np.inf], [-1.0]):
        with pytest.raises(ValueError, match="nonnegative"):
            GUARDS.validate_variance_targets(bad)
    with pytest.raises(ValueError, match="strictly positive"):
        GUARDS.validate_positive_forecasts([0.0])


def test_phase32_fingerprint_verifier_is_read_only_and_never_queries_targets():
    text = (RUN_DIR / "fingerprint_verify.py").read_text()
    assert "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY" in text
    assert "public.market_prices" in text
    assert "target" not in text.split("ROWS_SQL =", 1)[1].split('"""', 1)[1].lower()
    assert "fit(" not in text and "qlike" not in text.lower()


def test_protocol_key_contract_rejects_duplicate_or_out_of_order_pairs():
    keys = [
        ("DX-Y.NYB", 1, 1, "2024-01-02", "2024-01-03"),
        ("DX-Y.NYB", 1, 1, "2024-01-03", "2024-01-04"),
        ("DX-Y.NYB", 1, 2, "2024-01-05", "2024-01-06"),
    ]
    GUARDS.validate_unique_ordered_keys(keys)
    with pytest.raises(ValueError, match="unique"):
        GUARDS.validate_unique_ordered_keys([keys[0], keys[0]])
    with pytest.raises(ValueError, match="frozen horizon/fold/origin/end order"):
        GUARDS.validate_unique_ordered_keys([keys[1], keys[0]])


def test_protocol_close_guard_rejects_zero_negative_nan_and_infinity():
    for bad in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="finite, positive"):
            GUARDS.validate_close_values([100.0, bad])
