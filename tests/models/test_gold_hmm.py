import numpy as np
import pytest

from quant.models.gold_hmm import HMMReturnForecaster


def test_hmm_forecast_uses_each_window_without_future_samples():
    rng = np.random.default_rng(9)
    train = rng.normal(size=(30, 4, 2))
    targets = .02 * train[:, -1, 0]
    model = HMMReturnForecaster(n_states=2, n_iter=4).fit(train, targets)
    evaluation = rng.normal(size=(3, 4, 2))
    prediction = model.predict(evaluation)
    assert prediction.shape == (3,)
    np.testing.assert_allclose(model.state_probabilities(evaluation).sum(axis=1), 1)
    np.testing.assert_allclose(prediction[:1], model.predict(evaluation[:1]))
    altered = evaluation.copy(); altered[1:] += 100
    np.testing.assert_allclose(prediction[0], model.predict(altered)[0])
    assert np.isfinite(prediction).all()


def test_hmm_rejects_missing_or_misaligned_inputs():
    model = HMMReturnForecaster()
    with pytest.raises(ValueError, match='fitted'):
        model.predict(np.zeros((1, 3, 2)))
    with pytest.raises(ValueError, match='aligned'):
        model.fit(np.zeros((2, 3, 2)), np.zeros(1))
    with pytest.raises(ValueError, match='finite'):
        model.fit(np.full((2, 3, 2), np.nan), np.zeros(2))
