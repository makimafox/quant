"""Prequential residual updates for snapshot-based Gold forecasts."""

from __future__ import annotations

import numpy as np


def adapt_residuals(
    ids,
    features,
    targets,
    base_predictions,
    horizon: int,
    *,
    policy: str,
    learning_rate: float = 0.1,
    validation_rmse: float | None = None,
    rmse_window_observations: int = 20,
    rmse_degradation_pct: float = 0.10,
    rmse_check_every_observations: int = 5,
    rmse_confirm_checks: int = 2,
    max_correction_rmse_multiple: float = 1.0,
):
    """Apply a causal LMS residual correction after labels mature.

    The trigger policy measures base-forecast RMSE against the fixed validation
    RMSE. Residual labels are queued and each is consumed at most once.
    """
    ids = np.asarray(ids)
    features = np.asarray(features, dtype=float)
    targets = np.asarray(targets, dtype=float)
    base = np.asarray(base_predictions, dtype=float)
    if (
        policy not in {"none", "every-matured", "rmse-trigger"}
        or horizon < 1
        or not 0 < learning_rate <= 1
        or features.ndim != 2
        or targets.shape != (len(ids),)
        or base.shape != (len(ids),)
        or len(features) != len(ids)
        or not np.issubdtype(ids.dtype, np.integer)
        or np.any(np.diff(ids) <= 0)
        or not all(np.isfinite(value).all() for value in (features, targets, base))
        or rmse_window_observations < 1
        or not np.isfinite(rmse_degradation_pct)
        or rmse_degradation_pct < 0
        or rmse_check_every_observations < 1
        or rmse_confirm_checks < 1
        or not np.isfinite(max_correction_rmse_multiple)
        or max_correction_rmse_multiple <= 0
        or (
            policy != "none"
            and (
                validation_rmse is None
                or not np.isfinite(validation_rmse)
                or validation_rmse <= 0
            )
        )
        or (
            policy == "rmse-trigger"
            and (validation_rmse is None or not np.isfinite(validation_rmse) or validation_rmse <= 0)
        )
    ):
        raise ValueError("invalid online residual update inputs or configuration")

    design = np.column_stack((np.ones(len(ids)), features))
    weights = np.zeros(design.shape[1], dtype=float)
    correction = np.zeros(len(ids), dtype=float)
    forecasts = np.empty(len(ids), dtype=float)
    update_counts = np.zeros(len(ids), dtype=int)
    events = []
    pending: list[int] = []
    recent_base_errors: list[float] = []
    confirmed_checks = 0
    consumed = 0
    cursor = 0

    def update(index: int) -> None:
        vector = design[index]
        error = targets[index] - base[index] - correction[index]
        weights[:] += learning_rate * error * vector / (1.0 + vector @ vector)

    for current in range(len(ids)):
        newly_matured = []
        while cursor < current and ids[cursor] + horizon <= ids[current]:
            newly_matured.append(cursor)
            cursor += 1

        if policy == "every-matured":
            for index in newly_matured:
                update(index)
                consumed += 1
                events.append(
                    {
                        "sample_id": int(ids[current]),
                        "matured_label_sample_id": int(ids[index]),
                        "matured_label_sample_ids": [int(ids[index])],
                        "matured_labels_used": 1,
                        "trigger": "every-matured-label",
                    }
                )
        elif policy == "rmse-trigger":
            pending.extend(newly_matured)
            recent_base_errors.extend(
                (targets[index] - base[index]) ** 2 for index in newly_matured
            )
            if len(recent_base_errors) > rmse_window_observations:
                del recent_base_errors[:-rmse_window_observations]
            if (
                len(recent_base_errors) >= rmse_window_observations
                and len(pending) >= rmse_window_observations
                and len(pending) % rmse_check_every_observations == 0
            ):
                rolling_rmse = float(np.sqrt(np.mean(recent_base_errors)))
                degradation = rolling_rmse / float(validation_rmse) - 1.0
                if degradation > rmse_degradation_pct:
                    confirmed_checks += 1
                else:
                    confirmed_checks = 0
                if confirmed_checks >= rmse_confirm_checks:
                    for index in pending:
                        update(index)
                    consumed += len(pending)
                    events.append(
                        {
                            "sample_id": int(ids[current]),
                            "matured_label_sample_id": None,
                            "matured_label_sample_ids": [
                                int(ids[index]) for index in pending
                            ],
                            "rolling_rmse": rolling_rmse,
                            "validation_rmse": float(validation_rmse),
                            "degradation_pct": degradation * 100.0,
                            "matured_labels_used": len(pending),
                            "trigger": "rmse-degradation-confirmed",
                        }
                    )
                    pending.clear()
                    recent_base_errors.clear()
                    confirmed_checks = 0

        raw_correction = float(weights @ design[current])
        if policy == "none":
            correction[current] = 0.0
        else:
            # Keep the online adapter inside a validation-derived trust region.
            # This prevents a residual fit from overwhelming the frozen model.
            correction_limit = float(validation_rmse) * max_correction_rmse_multiple
            correction[current] = float(
                np.clip(raw_correction, -correction_limit, correction_limit)
            )
        forecasts[current] = base[current] + correction[current]
        update_counts[current] = consumed

    if not np.isfinite(forecasts).all() or not np.isfinite(weights).all():
        raise ValueError("online residual learner produced non-finite values")
    return forecasts, correction, update_counts, events, weights.copy()
