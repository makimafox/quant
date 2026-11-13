"""Synthetic software checks for Phase 82 price target helpers."""
import numpy as np
import pytest

from research.quant.phase82.price_targets import forward_log_return_targets, reconstruct_price


def test_forward_log_return_target_uses_t_and_t_plus_h():
    closes = np.array([100.0, 101.0, 99.0, 110.0, 120.0, 125.0])
    targets, origins = forward_log_return_targets(closes, 1)
    np.testing.assert_array_equal(origins, [0, 1, 2, 3, 4])
    np.testing.assert_allclose(targets, np.log(closes[1:] / closes[:-1]))


def test_target_supports_all_registered_horizons():
    closes = np.exp(np.arange(30, dtype=float) / 10.0)
    for horizon in (1, 5, 20):
        targets, origins = forward_log_return_targets(closes, horizon)
        assert len(targets) == len(closes) - horizon
        np.testing.assert_allclose(targets, horizon / 10.0)
        np.testing.assert_array_equal(origins, np.arange(len(closes) - horizon))


def test_price_reconstruction_inverts_forward_log_return():
    origin = np.array([100.0, 2500.0])
    future = np.array([103.0, 2425.0])
    predicted = np.log(future / origin)
    np.testing.assert_allclose(reconstruct_price(origin, predicted), future)


@pytest.mark.parametrize("bad", [[0.0, 1.0], [np.nan, 2.0], [1.0, np.inf]])
def test_target_rejects_nonpositive_or_nonfinite_closes(bad):
    with pytest.raises(ValueError):
        forward_log_return_targets(np.asarray(bad), 1)


def test_target_rejects_unsupported_horizon():
    with pytest.raises(ValueError):
        forward_log_return_targets(np.array([1.0, 2.0]), 3)


def test_reconstruction_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        reconstruct_price(np.array([100.0]), np.array([0.01, 0.02]))


def test_target_requires_horizon_plus_one_closes():
    with pytest.raises(ValueError, match=r"horizon \+ 1"):
        forward_log_return_targets(np.array([100.0] * 5), 5)


def test_empirical_target_construction_is_blocked_by_default_contract():
    with pytest.raises(PermissionError, match="restricted to synthetic"):
        forward_log_return_targets(
            np.array([100.0, 101.0]), 1, data_classification="AUTHORIZED_INTERNAL_WAREHOUSE"
        )
