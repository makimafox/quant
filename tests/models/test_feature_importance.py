import numpy as np
import pandas as pd
import pytest

from quant.models.feature_importance import (
    _assert_temporal_partition,
    _autogluon_tuning_partition,
    _block_order,
    _correlation_clusters,
    _fit_ridge,
    _outer_folds,
    _permutation_importance,
    _permute_columns,
    _paired_error_evidence,
    _select_missingness_policy,
    _stable_feature_order,
    _target_from_close,
)


def test_target_preserves_canonical_origin_and_horizon():
    close = np.array([100.0, 101.0, 105.0, 103.0, 110.0])
    target = _target_from_close(close, 2)
    np.testing.assert_allclose(target[:3], np.log(close[2:] / close[:-2]))
    assert np.isnan(target[3:]).all()


def test_temporal_partition_enforces_strict_target_boundary():
    _assert_temporal_partition(np.array([0, 1, 2]), np.array([4, 5]), horizon=1, boundary=7)
    with pytest.raises(ValueError, match="overlap"):
        _assert_temporal_partition(np.array([0, 3]), np.array([4, 5]), horizon=1, boundary=7)
    with pytest.raises(ValueError, match="boundary"):
        _assert_temporal_partition(np.array([0, 1]), np.array([5, 6]), horizon=1, boundary=7)


def test_outer_fold_horizon_clipping_uses_original_indices():
    split = {"outer_walk_forward_splits": [{
        "fold": 1,
        "train_row_indices": list(range(0, 150)),
        "validation_row_indices": list(range(120, 180)),
    }]}
    folds = _outer_folds(split, horizon=5, boundary=180)
    name, train, validation = folds[0]
    assert name == "walk_forward_1"
    assert validation.min() == 120 and validation.max() == 174
    assert train.max() == 114
    assert np.all(validation + 5 < 180)


def test_ridge_imputation_statistics_are_fitted_from_training_only():
    train = pd.DataFrame({"signal": [0.0, 2.0, np.nan, 4.0], "constant": [1.0] * 4})
    validation = pd.DataFrame({"signal": [np.nan, 1e9], "constant": [1.0, 1.0]})
    _, state = _fit_ridge(train, np.array([0.0, 1.0, 2.0, 3.0]), validation)
    assert state["median"] == [2.0, 1.0]
    assert state["fit_rows"] == 4
    assert state["feature_order"] == ["signal", "constant"]


def test_block_permutation_is_reproducible_and_synchronized():
    frame = pd.DataFrame({"a": np.arange(43), "b": 100 + np.arange(43)})
    assert np.array_equal(_block_order(43, 20, 9), _block_order(43, 20, 9))
    changed = _permute_columns(frame, ["a", "b"], seed=9)
    np.testing.assert_array_equal(changed.b.to_numpy() - changed.a.to_numpy(), np.full(43, 100))
    assert sorted(changed.a.tolist()) == frame.a.tolist()


def test_paired_error_bootstrap_uses_original_timeline_column():
    actual = np.linspace(-0.03, 0.04, 45)
    frame = pd.DataFrame({
        "horizon": 1, "model": "ridge", "feature_set": "all_features",
        "fold": "walk_forward_1", "original_timeline_index": np.arange(100, 145),
        "actual_return": actual, "predicted_return": actual * 0.5,
    })
    result = _paired_error_evidence(frame)
    assert len(result) == 1
    assert result.loc[0, "paired_mse_improvement_vs_zero"] > 0


def test_inner_and_outer_partition_boundaries_preserve_horizon_purge():
    rows = np.arange(0, 400)
    from quant.models.feature_importance import _inner_folds

    inner = _inner_folds(rows, horizon=5)
    assert len(inner) == 2
    for _, fit, validation in inner:
        assert fit.max() + 5 < validation.min()
        assert fit.max() + 5 < 2064 and validation.max() + 5 < 2064


def test_autogluon_tuning_tail_is_disjoint_and_horizon_purged():
    rows = np.arange(400)
    fit, tuning = _autogluon_tuning_partition(rows, horizon=5, boundary=420)
    assert len(fit) >= 50 and len(tuning) >= 20
    assert not np.intersect1d(fit, tuning).size
    assert fit.max() + 5 < tuning.min()
    assert np.all(tuning + 5 < 420)


def test_correlation_clusters_use_training_rows_and_record_pair_support():
    rng = np.random.default_rng(17)
    base = rng.normal(size=80)
    training = pd.DataFrame({
        "a": base,
        "b": base + rng.normal(scale=0.01, size=80),
        "constant": np.ones(80),
        "noise": rng.normal(size=80),
    })
    groups = {"Gold": list(training.columns)}
    clustered, pairs = _correlation_clusters(training.iloc[:60], groups)
    ab = clustered.set_index("feature")
    assert ab.loc["a", "cluster_id"] == ab.loc["b", "cluster_id"]
    assert ab.loc["constant", "cluster_size"] == 1
    pair = pairs.loc[(pairs.feature_a.eq("a") & pairs.feature_b.eq("b"))].iloc[0]
    assert pair.valid_paired_observations == 60
    assert clustered.training_observations.max() == 60


def test_permutation_importance_is_reproducible():
    rng = np.random.default_rng(8)
    frame = pd.DataFrame({"signal": rng.normal(size=60), "noise": rng.normal(size=60)})
    actual = 0.7 * frame.signal.to_numpy() + rng.normal(scale=0.1, size=60)
    clusters = pd.DataFrame({"feature": ["signal", "noise"], "cluster_id": [1, 2]})
    predict = lambda values: 0.7 * values.signal.to_numpy()
    first = _permutation_importance("ridge", predict, frame, actual, list(frame.columns),
                                    clusters, horizon=1, fold="f1", seed=91)
    second = _permutation_importance("ridge", predict, frame, actual, list(frame.columns),
                                     clusters, horizon=1, fold="f1", seed=91)
    assert first[0] == second[0]
    assert first[1] == second[1]


def test_missingness_policy_uses_common_validation_timestamps():
    rng = np.random.default_rng(3)
    x = pd.DataFrame(rng.normal(size=(240, 3)), columns=["a", "b", "c"])
    x.loc[::7, "b"] = np.nan
    x.loc[::11, "c"] = np.nan
    target = x.a.fillna(0).to_numpy() * 0.1 + rng.normal(scale=0.01, size=240)
    inner = [("inner_1", np.arange(0, 120), np.arange(130, 190))]
    policy, scores = _select_missingness_policy(x, target, inner, list(x.columns))
    assert policy in {"complete_case", "train_only_median_imputation"}
    assert set(scores.policy) == {"complete_case", "train_only_median_imputation"}
    assert scores.n.nunique() == 1


def test_stable30_selector_returns_exactly_30_from_inner_evidence():
    records = []
    for fold, offset in (("inner_1", 0.0), ("inner_2", 0.01)):
        for rank in range(1, 118):
            records.append({
                "feature": f"feature_{rank:03d}",
                "positive_importance": rank <= 12,
                "delta_rmse": 0.02 / rank + offset,
                "rank": rank,
            })
    summary = _stable_feature_order(pd.DataFrame(records))
    selected = summary.loc[summary.selected_stable30]
    assert len(selected) == 30
    assert selected.feature.nunique() == 30
    assert selected.selected_as_positive_in_all_inner_folds.sum() == 12
    assert summary.iloc[0].feature == "feature_001"


def test_inner_selection_fits_each_candidate_subset(monkeypatch):
    import quant.models.feature_importance as module

    rng = np.random.default_rng(42)
    from quant.features.gold import GOLD_CORE_FEATURES
    columns = list(GOLD_CORE_FEATURES[:7])
    features = pd.DataFrame(rng.normal(size=(400, len(columns))), columns=columns)
    target = features[columns[0]].to_numpy() + rng.normal(scale=0.1, size=400)
    original = module._fit_ridge
    seen_subsets = []

    def checked_fit(train, y, predict, **kwargs):
        assert list(train.columns) == list(predict.columns)
        if len(train.columns) < len(columns):
            seen_subsets.append(list(train.columns))
        return original(train, y, predict, **kwargs)

    monkeypatch.setattr(module, "_fit_ridge", checked_fit)
    module._inner_selection(features, target, np.arange(400), {}, columns, 1, 420, seed=42)
    assert seen_subsets
