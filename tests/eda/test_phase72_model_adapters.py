"""SOFTWARE_TEST_ONLY fixtures for Phase 72 adapter and preprocessing behavior."""
import numpy as np
import pandas as pd
import pytest

from quant.eda.features.benchmark.models import (
    EWMAVolatilityAdapter,
    LogisticAdapter,
    PersistenceAdapter,
    RidgeAdapter,
    TrainingMeanAdapter,
    build_model_adapter,
)
from quant.eda.features.benchmark.preprocessing import TrainOnlyPreprocessor


def test_training_mean_and_persistence_use_training_or_explicit_lag_values():
    X = pd.DataFrame({"lagged_target": [2.0, 4.0, 8.0]})
    mean = TrainingMeanAdapter().fit(X, [1.0, 3.0, 5.0], target_type="continuous")
    assert np.allclose(mean.predict(pd.DataFrame({"lagged_target": [11.0, 12.0]})), [3.0, 3.0])

    persistence = PersistenceAdapter().fit(X, [1.0, 3.0, 5.0], target_type="continuous")
    assert np.array_equal(persistence.predict(pd.DataFrame({"lagged_target": [9.0, 10.0]})), [9.0, 10.0])
    assert persistence.get_config()["lagged_target_column"] == "lagged_target"


def test_persistence_rejects_missing_lag_feature_and_schema_mismatch():
    with pytest.raises(ValueError, match="requires its configured lagged-target"):
        PersistenceAdapter().fit(pd.DataFrame({"x": [1.0]}), [1.0], target_type="continuous")
    model = RidgeAdapter().fit(pd.DataFrame({"x": [0.0, 1.0]}), [0.0, 1.0], target_type="continuous")
    with pytest.raises(ValueError, match="schema"):
        model.predict(pd.DataFrame({"other": [1.0]}))


def test_ridge_and_logistic_adapters_are_target_compatible():
    X = pd.DataFrame({"x": [-2.0, -1.0, 1.0, 2.0]})
    ridge = RidgeAdapter(alpha=0.01, random_seed=7).fit(X, [-4.0, -2.0, 2.0, 4.0], target_type="continuous")
    assert np.allclose(ridge.predict(X), [-4.0, -2.0, 2.0, 4.0], atol=0.1)
    assert ridge.get_config()["random_seed"] == 7

    logistic = LogisticAdapter(max_iter=500).fit(X, [0, 0, 1, 1], target_type="classification")
    assert np.array_equal(logistic.predict(X), [0, 0, 1, 1])
    probabilities = logistic.predict_proba(X)
    assert probabilities.shape == (4, 2)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert logistic.get_classes() == [0, 1]
    assert logistic.get_config()["class_labels"] == logistic.get_classes()
    with pytest.raises(ValueError, match="incompatible"):
        LogisticAdapter().fit(X, [0, 1, 0, 1], target_type="continuous")


def test_ewma_accepts_only_nonnegative_volatility_targets():
    X = pd.DataFrame({"feature": [1.0, 2.0, 3.0]})
    model = EWMAVolatilityAdapter(alpha=0.5).fit(
        X, [1.0, 2.0, 4.0], target_type="continuous_nonnegative"
    )
    assert np.allclose(model.predict(X.iloc[:1]), [2.75])
    with pytest.raises(ValueError, match="incompatible"):
        EWMAVolatilityAdapter().fit(X, [1.0, 2.0, 3.0], target_type="continuous")
    with pytest.raises(ValueError, match="nonnegative"):
        EWMAVolatilityAdapter().fit(X, [-1.0, 2.0, 3.0], target_type="continuous_nonnegative")


def test_preprocessor_fits_imputation_and_scaling_on_train_only():
    train = pd.DataFrame({"a": [1.0, 3.0], "b": [np.nan, 5.0]})
    evaluation = pd.DataFrame({"a": [1000.0], "b": [np.nan]})
    preprocessor = TrainOnlyPreprocessor()
    transformed_train = preprocessor.fit_transform(train)
    frozen_config = preprocessor.get_config()
    transformed_eval = preprocessor.transform(evaluation)

    assert np.allclose(transformed_train, [[-1.0, 0.0], [1.0, 0.0]])
    assert np.allclose(transformed_eval, [[998.0, 0.0]])
    assert frozen_config["training_means"] == [2.0, 5.0]
    assert frozen_config["training_imputation_values"] == [2.0, 5.0]
    assert frozen_config["fit_scope"] == "training_rows_only"


def test_preprocessor_fails_closed_on_invalid_or_unseen_schema():
    preprocessor = TrainOnlyPreprocessor()
    with pytest.raises(RuntimeError, match="fit_transform"):
        preprocessor.transform(pd.DataFrame({"x": [1.0]}))
    with pytest.raises(ValueError, match="entirely missing"):
        preprocessor.fit_transform(pd.DataFrame({"x": [np.nan, np.nan]}))
    preprocessor.fit_transform(pd.DataFrame({"x": [1.0, 2.0]}))
    with pytest.raises(ValueError, match="schema"):
        preprocessor.transform(pd.DataFrame({"y": [1.0]}))
    with pytest.raises(ValueError, match="infinite"):
        TrainOnlyPreprocessor().fit_transform(pd.DataFrame({"x": [1.0, np.inf]}))


def test_adapter_factory_is_allow_listed_and_config_is_serializable():
    model = build_model_adapter("ridge", alpha=2.0, random_seed=11)
    assert model.get_config()["adapter_id"] == "ridge"
    assert model.get_config()["alpha"] == 2.0
    with pytest.raises(ValueError, match="unsupported model adapter"):
        build_model_adapter("external_download_model")
