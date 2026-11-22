"""Regime-weighted online linear delta regression."""

from __future__ import annotations

import numpy as np


def regime_delta_forecast(
    train_x,
    train_y,
    train_prob,
    eval_x,
    eval_y,
    eval_prob,
    eval_ids,
    horizon,
    *,
    learning_rate,
    l2,
):
    """Fit regime-weighted predictors; use evaluation labels only after maturity.

    The probability-weighted prediction error updates each regime's linear
    weight vector by its filtered state probability. Evaluation probabilities
    are saved at prediction time and used when the corresponding label matures.
    """
    x, y, prob = (
        np.asarray(train_x, float),
        np.asarray(train_y, float),
        np.asarray(train_prob, float),
    )
    ex, ey, ep = (
        np.asarray(eval_x, float),
        np.asarray(eval_y, float),
        np.asarray(eval_prob, float),
    )
    ids = np.asarray(eval_ids)
    if (
        x.ndim != 2
        or ex.ndim != 2
        or x.shape[1] != ex.shape[1]
        or y.shape != (len(x),)
        or ey.shape != (len(ex),)
        or prob.ndim != 2
        or ep.shape != (len(ex), prob.shape[1])
        or prob.shape[0] != len(x)
        or ids.shape != (len(ex),)
        or np.any(np.diff(ids) <= 0)
        or not all(np.isfinite(a).all() for a in (x, y, prob, ex, ey, ep))
        or np.any(prob < 0)
        or np.any(ep < 0)
        or not np.allclose(prob.sum(axis=1), 1)
        or not np.allclose(ep.sum(axis=1), 1)
        or not np.isfinite(learning_rate)
        or learning_rate <= 0
        or not np.isfinite(l2)
        or l2 < 0
        or learning_rate * l2 > 1
        or isinstance(horizon, bool)
        or not isinstance(horizon, int)
        or horizon < 1
    ):
        raise ValueError(
            "invalid aligned features, targets, probabilities, indices, or update settings"
        )
    x = np.column_stack((np.ones(len(x)), x))
    ex = np.column_stack((np.ones(len(ex)), ex))
    weights = np.zeros((prob.shape[1], x.shape[1]))

    def update(v, target, p):
        forecast = p @ (weights @ v)
        weights[:, 1:] *= 1.0 - learning_rate * l2
        weights[:] += (
            learning_rate
            * (target - forecast)
            * p[:, None]
            * v[None, :]
            / (1.0 + v @ v)
        )

    for v, target, p in zip(x, y, prob):
        update(v, target, p)
    initial_weights = weights.copy()
    predictions = np.empty(len(ex))
    cursor = 0
    for i, current in enumerate(ids):
        while cursor < i and ids[cursor] + horizon <= current:
            update(ex[cursor], ey[cursor], ep[cursor])
            cursor += 1
        predictions[i] = ep[i] @ (weights @ ex[i])
    if not np.isfinite(predictions).all() or not np.isfinite(weights).all():
        raise ValueError("non-finite regime-delta forecasts or state")
    return predictions, initial_weights, weights
