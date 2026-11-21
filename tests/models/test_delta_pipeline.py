import numpy as np
import pandas as pd
import pytest

from quant.models.delta_pipeline import compare_models


def test_delayed_labels_cannot_change_earlier_predictions():
    x = pd.DataFrame({"x": np.arange(14, dtype=float)})
    y = np.linspace(-0.1, 0.1, 14)
    time = np.arange(14)
    train, evaluation = np.arange(6), np.arange(9, 14)
    original = compare_models(x, y, time, train, evaluation, horizon=2)
    changed_y = y.copy()
    changed_y[9] += 5
    changed = compare_models(x, changed_y, time, train, evaluation, horizon=2)
    for model in ("ridge", "online_rls", "kernel_delta"):
        np.testing.assert_allclose(original[model][:2], changed[model][:2])
    assert original.kernel_delta.iloc[2] != changed.kernel_delta.iloc[2]
    assert original.online_rls.iloc[2] != changed.online_rls.iloc[2]
    np.testing.assert_allclose(original.ridge, changed.ridge)


def test_rejects_overlapping_training_labels():
    with pytest.raises(ValueError, match="strictly before"):
        compare_models(pd.DataFrame({"x": range(8)}), np.ones(8), np.arange(8),
                       np.arange(5), np.arange(6, 8), horizon=2)
