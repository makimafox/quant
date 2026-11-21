import numpy as np

from quant.models.tune_gold_delta import features_for, online_forecast, LINEAR_GRID, KERNEL_GRID, NEURAL_GRID


def test_search_grids_are_distinct_and_fixed():
    assert len(LINEAR_GRID) == 8
    assert len(KERNEL_GRID) == 36
    assert len(NEURAL_GRID) == 4
    assert {c['l2'] for c in KERNEL_GRID} == {0., .001}


def test_online_validation_does_not_consume_unmatured_labels():
    train_x = np.array([[1., .1], [1., .2]])
    train_y = np.array([.1, -.1])
    val_x = np.array([[1., .3], [1., .4], [1., .5], [1., .6]])
    ids = np.arange(10,14)
    config = {'learning_rate':.1, 'l2':.001}
    for normalized in (True, False):
        a, _ = online_forecast(train_x, train_y, val_x, np.zeros(4), ids, 2, config, normalized=normalized)
        b, _ = online_forecast(train_x, train_y, val_x, np.array([9.,0.,0.,0.]), ids, 2, config, normalized=normalized)
        np.testing.assert_allclose(a[:2], b[:2])
        assert a[2] != b[2]


def test_random_kernel_mapping_is_fixed_and_reproducible():
    windows = np.arange(3 * 8 * 117, dtype=float).reshape(3,8,117) / 1000
    config = {'features':64, 'bandwidth':2., 'learning_rate':.1, 'l2':0.}
    full, state = features_for('kernel_delta', windows, config)
    part, part_state = features_for('kernel_delta', windows[:1], config)
    np.testing.assert_allclose(full[:1], part)
    np.testing.assert_array_equal(state['projection'], part_state['projection'])
    assert full.shape == (3, 65)
