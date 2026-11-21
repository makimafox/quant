import numpy as np
import optuna

from quant.models.gold_optuna import rls_forecast, suggest


def test_rls_prediction_updates_only_after_target_maturity():
    train = np.array([[[1.]], [[2.]], [[3.]]])
    train_y = np.array([.1, .2, .1])
    evaluation = np.array([[[4.]], [[5.]], [[6.]], [[7.]]])
    ids = np.array([10, 11, 12, 13])
    a = rls_forecast(train, train_y, evaluation, np.zeros(4), ids, 2, 1.)
    b = rls_forecast(train, train_y, evaluation, np.array([10., 0., 0., 0.]), ids, 2, 1.)
    np.testing.assert_allclose(a[:2], b[:2])
    assert a[2] != b[2]


def test_search_spaces_do_not_tune_unused_neural_learning_rates():
    for name in ('kernel_deltanet2', 'linear_deltanet2'):
        params = {'hidden_dim': 16}
        if name == 'kernel_deltanet2':
            params.update(rff_features=64, bandwidth=1.)
        trial = optuna.trial.FixedTrial(params)
        proposed = suggest(trial, name)
        assert 'learning_rate' not in proposed
        assert proposed['key_dim'] == 8
