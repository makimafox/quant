"""Pre-registered, development-only nested walk-forward evaluation protocol.

Splits use supplied label intervals, not a guessed row-count purge. These
engineering splits do not authenticate source clocks or create a holdout.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np
import pandas as pd


PROTOCOL_VERSION = "phase10-development-nested-walk-forward-v1.0.0"
FROZEN_DEVELOPMENT_CUTOFF = "2024-11-20T00:00:00Z"
HORIZON_MINIMUMS = {
    1: {"outer_train": 120, "outer_eval": 20, "inner_train": 60, "inner_eval": 10},
    5: {"outer_train": 160, "outer_eval": 25, "inner_train": 80, "inner_eval": 12},
    20: {"outer_train": 240, "outer_eval": 30, "inner_train": 120, "inner_eval": 15},
}


@dataclass(frozen=True)
class EvaluationFold:
    fold: int
    train_indices: tuple[int, ...]
    evaluation_indices: tuple[int, ...]
    purged_indices: tuple[int, ...]
    embargoed_indices: tuple[int, ...]


@dataclass(frozen=True)
class NestedEvaluation:
    horizon: int
    outer_folds: tuple[EvaluationFold, ...]
    inner_folds: tuple[tuple[EvaluationFold, ...], ...]


def protocol_preregistration(horizon: int, *, seed: int = 2718) -> dict[str, object]:
    """Return the immutable protocol declaration for one configured horizon."""
    if horizon not in HORIZON_MINIMUMS:
        raise ValueError("horizon must be one of 1, 5, or 20")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer")
    seed = int(seed)
    return {
        "protocol_version": PROTOCOL_VERSION,
        "classification": "DEVELOPMENT_ONLY_EXPLORATORY",
        "adaptive_status": "ADAPTIVE_EXPLORATORY: prior full-history feature screening has occurred",
        "development_window_rule": f"require decision_time < {FROZEN_DEVELOPMENT_CUTOFF} and label_end_time < {FROZEN_DEVELOPMENT_CUTOFF} before constructing any outer or inner split; this is the Phase 9 h=1 frozen boundary and excludes rows whose h=5/20 outcomes reach the inspected segment",
        "exclusive_development_label_cutoff": FROZEN_DEVELOPMENT_CUTOFF,
        "timestamp_semantics": "cleaned-source date-only observation labels are normalized to midnight UTC solely for chronological comparison with the frozen date boundary; they are not authenticated event, decision, or label-availability clocks, and no elapsed-time interpretation is made",
        "horizon": horizon,
        "outer_design": "expanding chronological walk-forward; 3 contiguous evaluation blocks",
        "inner_design": "expanding chronological walk-forward within each outer training window; 2 blocks",
        "minimum_sizes": dict(HORIZON_MINIMUMS[horizon]),
        "minimum_outer_startup_training_rows": HORIZON_MINIMUMS[horizon]["outer_train"] + HORIZON_MINIMUMS[horizon]["inner_train"] + 2 * HORIZON_MINIMUMS[horizon]["inner_eval"],
        "interval_convention": "closed [label_start_time, label_end_time]; any intersection is overlap",
        "purge_policy": "remove candidate training rows whose label interval intersects any evaluation label interval",
        "embargo_policy": "zero additional elapsed-time embargo after interval purge; expanding folds have no post-evaluation training rows",
        "minimum_size_failure": "raise ValueError; do not silently shrink folds or report scores",
        "targets": ["forward_log_return_h1", "forward_log_return_h5", "forward_log_return_h20"],
        "seed": seed,
        "sklearn_version": "1.9.1",
        "preprocessing": {
            "linear_models": "median imputation and standardization fit on each inner/outer training fold only; apply frozen transform to that fold's evaluation rows",
            "tree_models": "median imputation fit on each training fold only; no feature scaling",
            "tuning_scope": "all hyperparameter selection occurs only in inner chronological folds of the current outer training window; outer evaluation never selects settings",
        },
        "primary_metric": "RMSE",
        "secondary_metrics": ["MAE", "directional_accuracy"],
        "baselines": [
            "zero_return: constant 0 forecast",
            "historical_mean: mean target fitted on the current training fold only",
            "persistence: h-scaled last causally available one-period log return (h * last return)",
        ],
        "candidate_models": {
            "ridge": {"alpha_grid": [0.1, 1.0, 10.0], "feature_sets": ["all_permitted_features", "leave_one_feature_family_out_each"]},
            "elastic_net": {"alpha_grid": [0.0001, 0.001, 0.01], "l1_ratio_grid": [0.2, 0.8]},
            "random_forest_regressor": {"n_estimators": 100, "max_depth": 4, "min_samples_leaf": 10, "max_features": 0.7, "random_state_rule": "seed + outer_fold_index", "seed": seed, "n_jobs": 1},
            "hist_gradient_boosting_regressor": {"max_iter": 100, "max_leaf_nodes": 7, "min_samples_leaf": 20, "l2_regularization": 1.0, "learning_rate": 0.05, "random_state_rule": "seed + outer_fold_index", "seed": seed},
        },
        "trial_registry": ["zero_return", "historical_mean", "h_scaled_persistence", "ridge_inner_grid", "ridge_leave_one_feature_family_out", "elastic_net_inner_grid", "random_forest_fixed", "hist_gradient_boosting_fixed"],
        "inference_limitations": "overlapping serial outcomes invalidate naive iid standard errors; nested selection does not replace prospective evaluation",
    }


def _times(values: Sequence[object], name: str) -> pd.DatetimeIndex:
    try:
        parsed = [pd.Timestamp(value) for value in values]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain valid timestamps") from exc
    if any(value.tzinfo is None for value in parsed):
        raise ValueError(f"{name} must contain timezone-aware timestamps")
    result = pd.DatetimeIndex(pd.to_datetime(parsed, utc=True, errors="raise"))
    if result.isna().any():
        raise ValueError(f"{name} must not contain missing timestamps")
    return result


def _make_fold(
    fold_number: int,
    candidates: Sequence[int],
    evaluation: Sequence[int],
    starts: pd.DatetimeIndex,
    ends: pd.DatetimeIndex,
) -> EvaluationFold:
    eval_ids = tuple(int(i) for i in evaluation)
    candidate_ids = np.asarray(candidates, dtype=int)
    if eval_ids:
        eval_array = np.asarray(eval_ids, dtype=int)
        eval_starts = starts.asi8[eval_array]
        eval_ends = ends.asi8[eval_array]
        order = np.argsort(eval_starts, kind="stable")
        sorted_starts = eval_starts[order]
        prefix_max_ends = np.maximum.accumulate(eval_ends[order])

        # A closed interval [s, e] overlaps an evaluation interval iff some
        # evaluation start <= e has an end >= s. Prefix maxima make that query
        # logarithmic per candidate instead of scanning every evaluation row.
        candidate_starts = starts.asi8[candidate_ids]
        candidate_ends = ends.asi8[candidate_ids]
        positions = np.searchsorted(sorted_starts, candidate_ends, side="right") - 1
        intersects = positions >= 0
        valid = np.flatnonzero(intersects)
        intersects[valid] = prefix_max_ends[positions[valid]] >= candidate_starts[valid]
    else:
        intersects = np.zeros(len(candidate_ids), dtype=bool)
    overlap = candidate_ids[intersects].tolist()
    eligible = candidate_ids[~intersects].tolist()
    # No extra time embargo: the complete outcome interval is the embargo boundary.
    return EvaluationFold(fold_number, tuple(eligible), eval_ids, tuple(overlap), ())


def _walk_folds(
    indices: Sequence[int], starts: pd.DatetimeIndex, ends: pd.DatetimeIndex,
    *, n_splits: int, min_train: int, min_eval: int, label: str,
) -> tuple[EvaluationFold, ...]:
    ids = np.asarray(indices, dtype=int)
    # Find the earliest evaluation boundary with enough *post-purge* training
    # rows. The number of rows advanced is determined from interval timestamps.
    start_position = None
    for position in range(min_train, len(ids) - n_splits * min_eval + 1):
        candidates = ids[:position]
        probe = _make_fold(0, candidates, (int(ids[position]),), starts, ends)
        if len(probe.train_indices) >= min_train:
            start_position = position
            break
    if start_position is None or len(ids) - start_position < n_splits * min_eval:
        raise ValueError(f"insufficient sample for {label}: need {min_train} post-purge training and {n_splits * min_eval} evaluation rows, got {len(ids)}")
    blocks = np.array_split(ids[start_position:], n_splits)
    folds = []
    for number, block in enumerate(blocks, 1):
        if len(block) < min_eval:
            raise ValueError(f"{label} fold {number} has fewer than {min_eval} evaluation rows")
        first_decision = block[0]
        candidates = ids[ids < first_decision]
        fold = _make_fold(number, candidates, block, starts, ends)
        if len(fold.train_indices) < min_train:
            raise ValueError(f"{label} fold {number} has {len(fold.train_indices)} training rows after interval purge; need {min_train}")
        folds.append(fold)
    return tuple(folds)


def create_nested_evaluation(
    decision_times: Sequence[object],
    label_start_times: Sequence[object],
    label_end_times: Sequence[object],
    *,
    horizon: int,
    n_outer: int = 3,
    n_inner: int = 2,
    minimums: dict[str, int] | None = None,
    development_cutoff: object,
) -> NestedEvaluation:
    """Build chronological nested folds, purging actual closed label intervals.

    Input rows must already be ordered by unique decision time. Evaluation
    outcomes may overlap one another; no training outcome may intersect any
    outcome in its corresponding evaluation block. ``development_cutoff`` is
    required and must equal the frozen Phase 9 h=1 boundary; rows with decision
    or label end at/after that timestamp are removed before fold creation.
    """
    if horizon not in HORIZON_MINIMUMS:
        raise ValueError("horizon must be one of 1, 5, or 20")
    decisions = _times(decision_times, "decision_times")
    starts, ends = _times(label_start_times, "label_start_times"), _times(label_end_times, "label_end_times")
    n_all = len(decisions)
    if n_all != len(starts) or n_all != len(ends):
        raise ValueError("decision and label timestamp arrays must have equal lengths")
    if n_all < 2 or not decisions.is_monotonic_increasing or decisions.has_duplicates:
        raise ValueError("decision_times must be strictly increasing and unique")
    if (starts > ends).any() or (starts < decisions).any():
        raise ValueError("each label interval must be ordered and start at or after its decision time")
    if isinstance(n_outer, bool) or n_outer < 1 or isinstance(n_inner, bool) or n_inner < 1:
        raise ValueError("n_outer and n_inner must be positive integers")
    cutoff = _times([development_cutoff], "development_cutoff")[0]
    if cutoff != pd.Timestamp(FROZEN_DEVELOPMENT_CUTOFF):
        raise ValueError(f"development_cutoff must equal the frozen Phase 9 boundary {FROZEN_DEVELOPMENT_CUTOFF}")
    # Apply the same exclusive label-time boundary at every horizon before
    # fold construction. This prevents long-horizon labels from reaching the
    # previously inspected diagnostic segment even when their origins predate it.
    allowed = np.flatnonzero((decisions < cutoff) & (ends < cutoff))
    if len(allowed) < 2:
        raise ValueError("frozen development window contains fewer than two eligible rows")
    sizes = dict(minimums or HORIZON_MINIMUMS[horizon])
    required = {"outer_train", "outer_eval", "inner_train", "inner_eval"}
    if set(sizes) != required or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in sizes.values()):
        raise ValueError("minimums must define positive integer outer_train, outer_eval, inner_train, inner_eval")
    # Ensure the earliest outer training window is large enough to contain the
    # preregistered inner tuning windows as well as the outer minimum.
    nested_warmup = sizes["outer_train"] + sizes["inner_train"] + n_inner * sizes["inner_eval"]
    outer = _walk_folds(allowed, starts, ends, n_splits=n_outer, min_train=nested_warmup, min_eval=sizes["outer_eval"], label="outer")
    inner = tuple(
        _walk_folds(fold.train_indices, starts, ends, n_splits=n_inner, min_train=sizes["inner_train"], min_eval=sizes["inner_eval"], label=f"outer {fold.fold} inner")
        for fold in outer
    )
    return NestedEvaluation(horizon, outer, inner)


def fold_as_dict(fold: EvaluationFold) -> dict[str, object]:
    """Stable JSON-friendly representation for run artifacts."""
    return asdict(fold)
