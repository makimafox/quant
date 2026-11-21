"""Integration checks for the exploratory Stable-30 comparison run."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant.models.feature_importance import _assert_temporal_partition


ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "reports/figures/gold_incremental_value"


def _latest_completed_run() -> Path:
    candidates = sorted(RUNS.glob("*_stable30_incremental_value"))
    candidates = [path for path in candidates if (path / "manifest.json").is_file()]
    if not candidates:
        pytest.skip("no completed incremental-value run is present")
    return candidates[-1]


def test_temporal_partition_enforces_purging_and_strict_target_boundary():
    _assert_temporal_partition(np.array([10, 11, 12]), np.array([16, 17]), 3, 25)
    with pytest.raises(ValueError, match="target windows overlap"):
        _assert_temporal_partition(np.array([10, 11, 12]), np.array([15, 16]), 3, 25)
    with pytest.raises(ValueError, match="strict development boundary"):
        _assert_temporal_partition(np.array([10, 11]), np.array([20, 22]), 3, 25)


def test_completed_run_preserves_alignment_purging_and_artifact_hashes():
    run = _latest_completed_run()
    manifest = json.loads((run / "manifest.json").read_text())
    required = {
        "forecast_comparison_by_fold.csv", "paired_forecast_differences.csv",
        "feature_selection_stability.csv", "stable30_feature_overlap.csv",
        "trading_strategy_comparison.csv", "exposure_matched_benchmarks.csv",
        "market_beta_alpha.csv", "transaction_cost_sensitivity.csv",
        "h20_return_attribution.csv", "evaluation_alignment_audit.csv",
        "trading_by_volatility_regime.csv", "report.md",
    }
    assert required.issubset(manifest["output_sha256"])
    for relative, expected in manifest["output_sha256"].items():
        digest = hashlib.sha256((run / relative).read_bytes()).hexdigest()
        assert digest == expected, relative
    for formats in manifest["figure_files"].values():
        assert {Path(name).suffix for name in formats} == {".png", ".svg", ".pdf"}

    predictions = pd.read_csv(run / "outer_predictions.csv")
    assert (predictions.target_end_index < manifest["inspected_boundary_exclusive"]).all()
    for (horizon, fold, policy), part in predictions.groupby(["horizon", "fold", "sample_policy"]):
        if policy != "common_outer_timestamps":
            continue
        expected = None
        for _, model_part in part.groupby(["model", "feature_set"]):
            indices = tuple(sorted(model_part.original_timeline_index.astype(int)))
            expected = indices if expected is None else expected
            assert indices == expected

    for fold in manifest["folds"]:
        h = int(fold["horizon"])
        train = np.asarray(fold["outer_training_indices"], dtype=int)
        fit = np.asarray(fold["fit_indices"], dtype=int)
        tune = np.asarray(fold["tuning_indices"], dtype=int)
        valid = np.asarray(fold["evaluation_indices"], dtype=int)
        assert np.max(train + h) < np.min(valid)
        assert np.max(valid + h) < manifest["inspected_boundary_exclusive"]
        assert np.max(fit + h) < np.min(tune)
        assert np.max(tune + h) < np.min(valid)


def test_backtest_benchmarks_share_dates_and_h20_attribution_reconciles():
    run = _latest_completed_run()
    equity = pd.read_csv(run / "equity_curves.csv")
    costs = equity.loc[equity.cost_bps_per_side.eq(5.0)]
    for horizon, part in costs.groupby("horizon"):
        date_sets = [set(group.date.astype(str)) for _, group in part.groupby(["model", "feature_set", "strategy"])]
        assert date_sets and all(dates == date_sets[0] for dates in date_sets[1:])
    attribution = pd.read_csv(run / "h20_return_attribution.csv")
    assert np.allclose(attribution.attribution_residual, 0.0, atol=1e-8)


def test_frozen_selection_source_and_common_complete_case_comparisons_are_present():
    run = _latest_completed_run()
    manifest = json.loads((run / "manifest.json").read_text())
    source = ROOT / "reports/figures/gold_feature_importance/2026-11-19_stable30_autogluon_optimization/stable30_feature_lists.csv"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == manifest["stable30_feature_lists_sha256"]
    selected = pd.read_csv(source)
    assert selected.groupby(["horizon", "fold"]).feature.nunique().eq(30).all()
    predictions = pd.read_csv(run / "outer_predictions.csv")
    stable_complete = predictions.loc[
        predictions.model.eq("autogluon") & predictions.feature_set.eq("stable30")
        & predictions.sample_policy.eq("all117_complete_case")
    ]
    assert len(stable_complete) > 0
    metrics = pd.read_csv(run / "forecast_comparison_by_fold.csv")
    assert {"common_outer_timestamps", "native_complete_features", "all117_complete_case"}.issubset(
        set(metrics.sample_policy)
    )


def test_signal_mapping_and_beta_alpha_regression():
    from scripts.run_gold_incremental_value import _block_bootstrap_regression, _signal_from_forecast

    np.testing.assert_array_equal(
        _signal_from_forecast(np.log1p(np.array([0.01, 0.0, -0.02]))),
        np.array([1.0, 0.0, -1.0]),
    )
    rng = np.random.default_rng(731)
    gold = rng.normal(0.0, 0.01, 400)
    volatility = rng.normal(0.0, 0.002, 400)
    returns = 0.0002 + 0.8 * gold + 2.0 * volatility
    coefs, low, high = _block_bootstrap_regression(
        returns, gold, volatility, seed=91, replicates=100, block_size=20,
    )
    np.testing.assert_allclose(coefs, [0.0002, 0.8, 2.0], atol=1e-10)
    assert low[1] <= coefs[1] <= high[1]
    assert low[0] <= coefs[0] <= high[0]
