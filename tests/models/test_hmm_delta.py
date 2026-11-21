import numpy as np
import pytest

from quant.models.hmm_delta import regime_delta_forecast


def test_evaluation_label_matures_before_regime_update():
    train_x = np.array([[1.], [2.]])
    train_y = np.array([.1, -.1])
    train_p = np.array([[.8, .2], [.2, .8]])
    eval_x = np.array([[1.], [2.], [3.], [4.]])
    eval_p = np.array([[.8, .2], [.2, .8], [.5, .5], [.1, .9]])
    ids = np.arange(10, 14)
    args = (train_x, train_y, train_p, eval_x)
    a, start_a, _ = regime_delta_forecast(*args, np.zeros(4), eval_p, ids, 2, learning_rate=.1, l2=0)
    b, start_b, _ = regime_delta_forecast(*args, np.array([5., 0., 0., 0.]), eval_p, ids, 2, learning_rate=.1, l2=0)
    np.testing.assert_allclose(start_a, start_b)
    np.testing.assert_allclose(a[:2], b[:2])
    assert a[2] != b[2]


def test_one_state_reduces_to_normalized_linear_delta():
    x = np.array([[2.]])
    y = np.array([1.])
    p = np.ones((1, 1))
    pred, weights, _ = regime_delta_forecast(x, y, p, x, y, p, np.array([5]), 1, learning_rate=.1, l2=0)
    expected = .1 * np.array([1., 2.]) / (1 + 1 + 4)
    np.testing.assert_allclose(weights[0], expected)
    np.testing.assert_allclose(pred, [np.array([1., 2.]) @ expected])


def test_rejects_invalid_state_probabilities():
    with pytest.raises(ValueError, match='probabilities'):
        regime_delta_forecast(np.ones((1, 1)), np.ones(1), np.array([[.2, .2]]),
                              np.ones((1, 1)), np.ones(1), np.array([[.5, .5]]),
                              np.array([1]), 1, learning_rate=.1, l2=0)
