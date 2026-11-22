"""Bounded, source-gated feature evolution protocol for Phase 19.2."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from quant.eda.phase15_3_fair_cutoff import HORIZONS
from quant.eda.phase19_offline_training import (
    source_use_gate,
    _json,
    _manifest,
)
from quant.models.evaluation import FROZEN_DEVELOPMENT_CUTOFF
from quant.models.offline_volatility_training import (
    ALPHAS,
    ELASTIC_L1_RATIOS,
    candidate_grid,
    qlike,
    _pipeline,
)


MAX_GENERATIONS = 3
MAX_CANDIDATES_PER_GENERATION = 3
OUTER_FOLDS = 3
INNER_FOLDS = 2
FAMILYWISE_TESTS = (
    MAX_GENERATIONS * MAX_CANDIDATES_PER_GENERATION * len(HORIZONS) * 2 * 2
)
EPSILON = 1e-12
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 19201
PARENT_FEATURES = (
    "log_gap",
    "log_body",
    "log_range",
    "squared_return",
    "realized_variance_5",
)
_CORRELATION_NEAR_CONSTANT_RTOL = 8 * np.finfo(float).eps


def _pairwise_pearson(x_values: np.ndarray, y_values: np.ndarray) -> dict[str, object]:
    """Compute a scale-safe Pearson correlation on jointly finite pairs.

    Values are independently scaled before centering, which avoids overflow in
    means, sums of squares, and covariance. A series whose centered scale is at
    floating-point precision relative to its original scale is treated as
    numerically constant rather than assigned a spurious correlation.
    """
    x = np.asarray(x_values, dtype=float)
    y = np.asarray(y_values, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape:
        raise ValueError(
            "pairwise Pearson inputs must be aligned one-dimensional arrays"
        )
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    n = len(x)
    if n == 0:
        return {"pearson_r": None, "status": "NO_OVERLAP", "n_valid": 0}
    if n < 3:
        return {"pearson_r": None, "status": "INSUFFICIENT_N", "n_valid": n}

    def centered_scaled(values: np.ndarray) -> tuple[np.ndarray | None, bool]:
        scale = float(np.max(np.abs(values)))
        if scale == 0.0:
            return None, True
        scaled = values / scale
        centered = scaled - float(np.mean(scaled))
        centered_scale = float(np.sqrt(np.mean(centered * centered)))
        if not np.isfinite(centered_scale):
            return None, False
        if centered_scale <= _CORRELATION_NEAR_CONSTANT_RTOL:
            return None, True
        return centered / centered_scale, False

    x_centered, x_constant = centered_scaled(x)
    y_centered, y_constant = centered_scaled(y)
    if x_constant or y_constant:
        suffix = "BOTH" if x_constant and y_constant else ("X" if x_constant else "Y")
        return {
            "pearson_r": None,
            "status": f"CONSTANT_OR_NEAR_CONSTANT_{suffix}",
            "n_valid": n,
        }
    if x_centered is None or y_centered is None:
        return {"pearson_r": None, "status": "NUMERICAL_FAILURE", "n_valid": n}
    correlation = float(np.mean(x_centered * y_centered))
    if not np.isfinite(correlation):
        return {"pearson_r": None, "status": "NUMERICAL_FAILURE", "n_valid": n}
    return {
        "pearson_r": float(np.clip(correlation, -1.0, 1.0)),
        "status": "VALID",
        "n_valid": n,
    }


def train_only_correlation_gate(
    parent_features: np.ndarray,
    candidate_feature: np.ndarray,
    inner_folds: list[tuple[list[int], list[int]]],
) -> dict[str, object]:
    """Measure candidate redundancy using only each inner fold's train rows."""
    x = np.asarray(parent_features, dtype=float)
    candidate = np.asarray(candidate_feature, dtype=float)
    if x.ndim != 2 or candidate.shape != (len(x),):
        raise ValueError(
            "correlation gate inputs must be aligned parent matrix and candidate vector"
        )
    if not inner_folds:
        raise ValueError("correlation gate requires at least one inner fold")

    correlations: list[float] = []
    status_counts: dict[str, int] = {}
    max_attribution = None
    total_pairs = 0
    for fold_index, (train_indices, _eval_indices) in enumerate(inner_folds):
        train = np.asarray(train_indices, dtype=int)
        if (
            not len(train)
            or np.any(train < 0)
            or np.any(train >= len(candidate))
            or len(np.unique(train)) != len(train)
        ):
            raise ValueError(
                "correlation gate train indices must be nonempty, unique and in bounds"
            )
        for parent_index in range(x.shape[1]):
            total_pairs += 1
            result = _pairwise_pearson(x[train, parent_index], candidate[train])
            pair_status = str(result["status"])
            status_counts[pair_status] = status_counts.get(pair_status, 0) + 1
            if pair_status != "VALID":
                continue
            abs_r = abs(float(result["pearson_r"]))
            correlations.append(abs_r)
            # Strict greater-than retains the first fold/panel feature on ties.
            if max_attribution is None or abs_r > max_attribution["abs_pearson_r"]:
                max_attribution = {
                    "inner_fold": fold_index + 1,
                    "parent_feature_index": parent_index,
                    "abs_pearson_r": abs_r,
                    "n_valid": int(result["n_valid"]),
                }

    maximum = max(correlations) if correlations else None
    if maximum is None:
        gate_status = "NOT_COMPARABLE"
    elif maximum < 0.95:
        gate_status = "COMPARABLE"
    else:
        gate_status = "REDUNDANT"
    valid_pairs = len(correlations)
    return {
        "correlation_gate_status": gate_status,
        "max_abs_train_correlation": maximum,
        "correlation_pairs_checked": valid_pairs,
        "constant_or_insufficient_correlation_pairs": total_pairs - valid_pairs,
        "correlation_pair_status_counts": status_counts,
        # Fraction of parent/fold pair checks with a finite, defined Pearson r.
        "correlation_pair_coverage": valid_pairs / total_pairs if total_pairs else 0.0,
        "max_correlation_attribution": max_attribution,
        "correlation_pairs_total": total_pairs,
    }


def candidate_catalog() -> list[dict[str, object]]:
    """Return all fixed candidate definitions in generation order."""
    return [
        {
            "generation": 1,
            "feature_id": "downside_gap_sq",
            "formula": "max(-g_t,0)^2",
            "parents": ["log_gap"],
            "lookback": 0,
            "hypothesis": "A negative overnight gap may add variance information beyond signed gap and total daily range.",
            "failure_modes": [
                "high redundancy with squared return or gap",
                "date label may not match the completed-bar information time",
            ],
        },
        {
            "generation": 1,
            "feature_id": "downside_gap_range",
            "formula": "max(-g_t,0)*q_t",
            "parents": ["log_gap", "log_range"],
            "lookback": 0,
            "hypothesis": "A downside gap followed by a wide daily range may signal unresolved price discovery and higher forward variance.",
            "failure_modes": [
                "interaction may be redundant with component features",
                "gap and range source semantics are unauthenticated",
            ],
        },
        {
            "generation": 1,
            "feature_id": "downside_body_range",
            "formula": "max(-b_t,0)*q_t",
            "parents": ["log_body", "log_range"],
            "lookback": 0,
            "hypothesis": "A bearish close-to-open body on a wide-range day may proxy asymmetric intraday repricing.",
            "failure_modes": [
                "daily OHLC does not identify intraday path",
                "interaction may be redundant with body/range",
            ],
        },
        {
            "generation": 2,
            "feature_id": "downside_gap_sq_mean5",
            "formula": "mean(downside_gap_sq[t-4:t])",
            "parents": ["downside_gap_sq"],
            "lookback": 4,
            "hypothesis": "A short cluster of downside gaps may be more informative than one isolated gap.",
            "failure_modes": [
                "overlap with trailing realized variance",
                "short-window estimates are noisy",
            ],
        },
        {
            "generation": 2,
            "feature_id": "downside_gap_range_mean5",
            "formula": "mean(downside_gap_range[t-4:t])",
            "parents": ["downside_gap_range"],
            "lookback": 4,
            "hypothesis": "Repeated downside-gap/wide-range observations may indicate persistent repricing risk.",
            "failure_modes": [
                "high overlap with trailing range volatility",
                "bar timing remains unauthenticated",
            ],
        },
        {
            "generation": 2,
            "feature_id": "downside_body_range_mean5",
            "formula": "mean(downside_body_range[t-4:t])",
            "parents": ["downside_body_range"],
            "lookback": 4,
            "hypothesis": "Repeated bearish wide-range bars may capture short-run downside asymmetry.",
            "failure_modes": [
                "potential overlap with downside-share and realized-variance research",
                "small samples after warmup",
            ],
        },
        {
            "generation": 3,
            "feature_id": "downside_gap_sq_share5",
            "formula": "sum(downside_gap_sq[t-4:t])/(sum(r^2[t-4:t])+epsilon)",
            "parents": ["downside_gap_sq", "squared_return"],
            "lookback": 4,
            "hypothesis": "The share of recent close-to-close variance associated with downside gaps may distinguish gap-led risk from total volatility.",
            "failure_modes": [
                "ratio instability at small denominators",
                "partial overlap with prior downside-share study",
            ],
        },
        {
            "generation": 3,
            "feature_id": "downside_gap_range_share5",
            "formula": "sum(downside_gap_range[t-4:t])/(sum(q^2[t-4:t])+epsilon)",
            "parents": ["downside_gap_range", "log_range"],
            "lookback": 4,
            "hypothesis": "Normalize gap/range interaction by recent total range energy to measure composition rather than scale.",
            "failure_modes": [
                "ratio instability",
                "redundancy with existing range estimators",
            ],
        },
        {
            "generation": 3,
            "feature_id": "downside_body_range_share5",
            "formula": "sum(downside_body_range[t-4:t])/(sum(q^2[t-4:t])+epsilon)",
            "parents": ["downside_body_range", "log_range"],
            "lookback": 4,
            "hypothesis": "Normalize bearish-body/range interaction by recent range energy to isolate directional composition.",
            "failure_modes": [
                "ratio instability",
                "daily bars do not reveal intraday ordering",
            ],
        },
    ]


def build_candidate_features(gold: pd.DataFrame) -> pd.DataFrame:
    """Build the nine predeclared causal features from already permitted OHLC rows."""
    required = {"trade_date", "open", "high", "low", "close"}
    if not required.issubset(gold.columns):
        raise ValueError(
            f"candidate feature inputs missing: {sorted(required - set(gold.columns))}"
        )
    frame = gold.copy()
    dates = pd.to_datetime(frame.trade_date, errors="raise")
    if (
        dates.isna().any()
        or dates.duplicated().any()
        or not dates.is_monotonic_increasing
    ):
        raise ValueError("candidate inputs require unique chronological dates")
    o, h, low, c = (
        pd.to_numeric(frame[col], errors="raise").astype(float)
        for col in ("open", "high", "low", "close")
    )
    values = np.column_stack([o, h, low, c])
    if (
        not np.isfinite(values).all()
        or (values <= 0).any()
        or (h < np.maximum(o, c)).any()
        or (low > np.minimum(o, c)).any()
    ):
        raise ValueError("candidate inputs require finite coherent positive OHLC")
    gap = np.log(o / c.shift(1))
    body = np.log(c / o)
    log_range = np.log(h / low)
    gap_sq = (-gap).clip(lower=0).pow(2)
    gap_range = (-gap).clip(lower=0) * log_range
    body_range = (-body).clip(lower=0) * log_range
    base = pd.DataFrame(
        {
            "downside_gap_sq": gap_sq,
            "downside_gap_range": gap_range,
            "downside_body_range": body_range,
        }
    )
    out = base.copy()
    for column in base:
        out[f"{column}_mean5"] = base[column].rolling(5, min_periods=5).mean()
    squared_return = np.square(np.log(c / c.shift(1)))
    range_energy = np.square(log_range)
    gap_sq5 = gap_sq.rolling(5, min_periods=5).sum()
    gap_range5 = gap_range.rolling(5, min_periods=5).sum()
    body_range5 = body_range.rolling(5, min_periods=5).sum()
    rv5 = squared_return.rolling(5, min_periods=5).sum()
    range5 = range_energy.rolling(5, min_periods=5).sum()
    out["downside_gap_sq_share5"] = gap_sq5 / (rv5 + EPSILON)
    out["downside_gap_range_share5"] = gap_range5 / (range5 + EPSILON)
    out["downside_body_range_share5"] = body_range5 / (range5 + EPSILON)
    out.insert(0, "trade_date", dates.dt.strftime("%Y-%m-%d"))
    return out[
        ["trade_date", *[str(item["feature_id"]) for item in candidate_catalog()]]
    ]


def choose_generation_candidate(
    inner_results: list[dict[str, object]], *, generation: int
) -> dict[str, object]:
    """Select only from the given outer-training inner-fold summaries.

    A candidate must clear training-only coverage/redundancy and paired-loss
    rules against both parent and EWMA; outer evaluation scores are not accepted.
    """
    unique_features = {item.get("feature_id") for item in inner_results}
    if (
        generation not in (1, 2, 3)
        or len(unique_features) > MAX_CANDIDATES_PER_GENERATION
    ):
        raise ValueError("generation/candidate budget exceeded")
    eligible = []
    for item in inner_results:
        if item.get("generation") != generation:
            raise ValueError("inner result generation mismatch")
        # Gate-rejected and unclassified candidates are not fitted or scored.
        if item.get("correlation_gate_status") != "COMPARABLE":
            continue
        folds = item.get("fold_deltas", [])
        if len(folds) != INNER_FOLDS:
            raise ValueError(
                "candidate selection requires exactly two inner-fold deltas"
            )
        familywise = item.get("familywise_upper", {})
        correlation_max = item.get("max_abs_train_correlation")
        good = (
            correlation_max is not None
            and item.get("coverage", 0) >= 0.95
            and correlation_max < 0.95
            and item.get("mean_delta_parent", 0) < 0
            and item.get("mean_delta_ewma", 0) < 0
            and familywise.get("parent", 0) < 0
            and familywise.get("ewma", 0) < 0
            and sum(x.get("parent", 0) < 0 and x.get("ewma", 0) < 0 for x in folds) >= 2
        )
        if good:
            eligible.append(item)
    if not eligible:
        return {
            "generation": generation,
            "decision": "STOP_NO_FEATURE_SELECTED",
            "selected": None,
        }
    winner = min(
        eligible,
        key=lambda x: (
            x["mean_delta_parent"] + x["mean_delta_ewma"],
            str(x["feature_id"]),
        ),
    )
    return {
        "generation": generation,
        "decision": "ADVANCE",
        "selected": winner["feature_id"],
        "model_family": winner.get("model_family"),
        "selected_result": winner,
    }


def evaluate_candidate_inner(
    parent_features: np.ndarray,
    candidate_feature: np.ndarray,
    target: np.ndarray,
    ewma_forecast: np.ndarray,
    inner_folds: list[tuple[list[int], list[int]]],
    *,
    generation: int,
    feature_id: str,
    model_family: str,
    horizon: int,
    bootstrap_replicates: int = BOOTSTRAP_REPLICATES,
) -> dict[str, object]:
    """Evaluate one candidate only on an outer-training partition's inner folds."""
    x = np.asarray(parent_features, float)
    candidate = np.asarray(candidate_feature, float)
    y = np.asarray(target, float)
    ewma = np.asarray(ewma_forecast, float)
    if (
        x.ndim != 2
        or candidate.shape != (len(x),)
        or y.shape != (len(x),)
        or ewma.shape != (len(x),)
        or not np.isfinite(y).all()
        or (y < 0).any()
        or not np.isfinite(ewma).all()
        or (ewma <= 0).any()
        or np.isinf(x).any()
        or np.isinf(candidate).any()
    ):
        raise ValueError(
            "candidate inputs must be aligned finite targets, positive EWMA and non-infinite features"
        )
    if model_family not in ("ridge", "elasticnet") or len(inner_folds) != INNER_FOLDS:
        raise ValueError(
            "candidate evaluation requires a registered family and two inner folds"
        )
    correlation_gate = train_only_correlation_gate(x, candidate, inner_folds)
    if correlation_gate["correlation_gate_status"] != "COMPARABLE":
        eval_indices = np.concatenate(
            [np.asarray(eval_idx, dtype=int) for _, eval_idx in inner_folds]
        )
        return {
            "generation": generation,
            "feature_id": feature_id,
            "model_family": model_family,
            "coverage": float(np.mean(np.isfinite(candidate[eval_indices])))
            if len(eval_indices)
            else 0.0,
            **correlation_gate,
            "evaluation_status": "SKIPPED_CORRELATION_GATE",
            "scoring_scope": "training-only correlation pre-screen; no model fit",
        }
    configs = [row for row in candidate_grid() if row[0] == model_family]
    matrices = {"parent": x, "candidate": np.column_stack([x, candidate])}
    predictions: dict[str, dict[tuple[float, float | None], list[np.ndarray]]] = {
        "parent": {},
        "candidate": {},
    }
    scores: dict[str, list[dict[str, object]]] = {"parent": [], "candidate": []}
    for variant, matrix in matrices.items():
        for family, alpha, ratio in configs:
            per_fold = []
            pred_by_fold = []
            for train_idx, eval_idx in inner_folds:
                train, evaluate = np.asarray(train_idx, int), np.asarray(eval_idx, int)
                if (
                    not len(train)
                    or not len(evaluate)
                    or np.intersect1d(train, evaluate).size
                    or np.any(train < 0)
                    or np.any(evaluate < 0)
                    or np.any(train >= len(y))
                    or np.any(evaluate >= len(y))
                ):
                    raise ValueError(
                        "inner fold indices must be aligned, disjoint and in bounds"
                    )
                model = _pipeline(family, alpha, ratio)
                model.fit(matrix[train], np.log(np.maximum(y[train], EPSILON)))
                forecast = np.exp(
                    np.clip(model.predict(matrix[evaluate]), np.log(EPSILON), 10.0)
                )
                loss = qlike(y[evaluate], forecast)
                per_fold.append(float(loss.mean()))
                pred_by_fold.append(forecast)
            scores[variant].append(
                {
                    "family": family,
                    "alpha": alpha,
                    "l1_ratio": ratio,
                    "mean_qlike": float(
                        np.average(
                            per_fold, weights=[len(pair[1]) for pair in inner_folds]
                        )
                    ),
                    "fold_qlike": per_fold,
                }
            )
            predictions[variant][(alpha, ratio)] = pred_by_fold
    chosen = {
        variant: min(
            scores[variant],
            key=lambda row: (row["mean_qlike"], row["alpha"], row["l1_ratio"] or 0.0),
        )
        for variant in matrices
    }
    fold_deltas = []
    deltas_parent, deltas_ewma = [], []
    observed = []
    for fold_i, (train_idx, eval_idx) in enumerate(inner_folds):
        train, evaluate = np.asarray(train_idx, int), np.asarray(eval_idx, int)
        parent_alpha = (chosen["parent"]["alpha"], chosen["parent"]["l1_ratio"])
        candidate_alpha = (
            chosen["candidate"]["alpha"],
            chosen["candidate"]["l1_ratio"],
        )
        p = predictions["parent"][parent_alpha][fold_i]
        c = predictions["candidate"][candidate_alpha][fold_i]
        actual = y[evaluate]
        p_loss, c_loss, e_loss = (
            qlike(actual, p),
            qlike(actual, c),
            qlike(actual, ewma[evaluate]),
        )
        dp, de = c_loss - p_loss, c_loss - e_loss
        deltas_parent.append(dp)
        deltas_ewma.append(de)
        fold_deltas.append({"parent": float(dp.mean()), "ewma": float(de.mean())})
        observed.extend(np.isfinite(candidate[evaluate]).tolist())
    rng_seed = (
        BOOTSTRAP_SEED
        + generation * 1000
        + sum(map(ord, feature_id))
        + horizon * 10
        + (1 if model_family == "ridge" else 2)
    )
    rng = np.random.default_rng(rng_seed)
    familywise_upper = {}
    tail = 0.05 / FAMILYWISE_TESTS / 2
    for ref_name, arrays in (("parent", deltas_parent), ("ewma", deltas_ewma)):
        block_candidates = set()
        for values in arrays:
            n = len(values)
            cube = int(np.ceil(n ** (1 / 3)))
            block_candidates.update(
                (horizon, cube, max(horizon, cube), min(n, 2 * horizon))
            )
        block_candidates = sorted(
            {max(1, min(block, min(map(len, arrays)))) for block in block_candidates}
        )
        upper_bounds = []
        weights = np.asarray([len(a) for a in arrays], float)
        for block in block_candidates:
            resamples = []
            for values in arrays:
                n = len(values)
                local_block = max(1, min(block, n))
                nblocks = int(np.ceil(n / local_block))
                starts = rng.integers(0, n, size=(bootstrap_replicates, nblocks))
                indices = (starts[..., None] + np.arange(local_block)) % n
                indices = indices.reshape(bootstrap_replicates, -1)[:, :n]
                resamples.append(values[indices].mean(axis=1))
            pooled = np.average(np.vstack(resamples), axis=0, weights=weights)
            upper_bounds.append((block, float(np.quantile(pooled, 1 - tail))))
        familywise_upper[ref_name] = max(upper_bounds, key=lambda item: item[0])[1]
    return {
        "generation": generation,
        "feature_id": feature_id,
        "model_family": model_family,
        "coverage": float(np.mean(observed)),
        **correlation_gate,
        "mean_delta_parent": float(
            np.average(
                [a.mean() for a in deltas_parent],
                weights=[len(a) for a in deltas_parent],
            )
        ),
        "mean_delta_ewma": float(
            np.average(
                [a.mean() for a in deltas_ewma], weights=[len(a) for a in deltas_ewma]
            )
        ),
        "familywise_upper": familywise_upper,
        "fold_deltas": fold_deltas,
        "selected_alpha": {variant: chosen[variant] for variant in matrices},
        "configurations": {variant: scores[variant] for variant in matrices},
        "scoring_scope": "outer-training inner folds only",
    }


def evolve_within_outer_training(
    parent_features: np.ndarray,
    target: np.ndarray,
    ewma_forecast: np.ndarray,
    candidate_values: dict[str, np.ndarray],
    inner_folds: list[tuple[list[int], list[int]]],
    *,
    horizon: int,
    bootstrap_replicates: int = BOOTSTRAP_REPLICATES,
) -> dict[str, object]:
    """Advance through fixed generations using arrays sliced to one outer train partition."""
    definitions = candidate_catalog()
    matrix = np.asarray(parent_features, float)
    selected_ids: list[str] = []
    ledger: list[dict[str, object]] = []
    last_selection = None
    for generation in range(1, MAX_GENERATIONS + 1):
        specs = [row for row in definitions if row["generation"] == generation]
        results = []
        for spec in specs:
            feature_id = str(spec["feature_id"])
            if feature_id not in candidate_values:
                ledger.append(
                    {
                        "generation": generation,
                        "feature_id": feature_id,
                        "status": "FAILED_MISSING_FEATURE_VECTOR",
                    }
                )
                continue
            for family in ("ridge", "elasticnet"):
                result = evaluate_candidate_inner(
                    matrix,
                    candidate_values[feature_id],
                    target,
                    ewma_forecast,
                    inner_folds,
                    generation=generation,
                    feature_id=feature_id,
                    model_family=family,
                    horizon=horizon,
                    bootstrap_replicates=bootstrap_replicates,
                )
                results.append(result)
        selection = choose_generation_candidate(results, generation=generation)
        ledger.append(
            {
                "generation": generation,
                "decision": selection["decision"],
                "selected": selection["selected"],
                "evaluated": [
                    {
                        "feature_id": row["feature_id"],
                        "model_family": row["model_family"],
                        "mean_delta_parent": row["mean_delta_parent"],
                        "mean_delta_ewma": row["mean_delta_ewma"],
                        "familywise_upper": row["familywise_upper"],
                    }
                    for row in results
                ],
            }
        )
        if selection["decision"] != "ADVANCE":
            break
        last_selection = selection["selected_result"]
        selected_id = str(selection["selected"])
        matrix = np.column_stack(
            [matrix, np.asarray(candidate_values[selected_id], float)]
        )
        selected_ids.append(selected_id)
    return {
        "selected_feature_ids": selected_ids,
        "final_training_matrix": matrix,
        "model_family": last_selection.get("model_family") if last_selection else None,
        "selected_model_configuration": last_selection.get("selected_alpha", {}).get(
            "candidate"
        )
        if last_selection
        else None,
        "generation_ledger": ledger,
        "decision": "NO_FEATURE_SELECTED"
        if not selected_ids
        else "SELECTED_INNER_TRAINING_CANDIDATE",
        "selection_scope": "outer training partition inner folds only",
    }


def fit_selected_outer_model(
    training_matrix: np.ndarray,
    target: np.ndarray,
    evaluation_matrix: np.ndarray,
    model_family: str,
    configuration: dict[str, object],
) -> np.ndarray:
    """Fit the chosen inner procedure on outer training and score outer validation once."""
    matrix, y, evaluate = (
        np.asarray(training_matrix, float),
        np.asarray(target, float),
        np.asarray(evaluation_matrix, float),
    )
    if (
        matrix.ndim != 2
        or y.shape != (len(matrix),)
        or evaluate.ndim != 2
        or evaluate.shape[1] != matrix.shape[1]
    ):
        raise ValueError(
            "outer train/evaluation matrices and target must have compatible dimensions"
        )
    if (
        not len(matrix)
        or not len(evaluate)
        or not np.isfinite(y).all()
        or (y < 0).any()
    ):
        raise ValueError(
            "outer training data must be nonempty with finite nonnegative targets"
        )
    if model_family not in ("ridge", "elasticnet") or not configuration:
        raise ValueError(
            "outer fit requires a registered selected family/configuration"
        )
    model = _pipeline(
        model_family, float(configuration["alpha"]), configuration.get("l1_ratio")
    )
    model.fit(matrix, np.log(np.maximum(y, EPSILON)))
    return np.exp(np.clip(model.predict(evaluate), np.log(EPSILON), 10.0))


def match_prediction_keys(
    candidate: pd.DataFrame, parent: pd.DataFrame, ewma: pd.DataFrame
) -> pd.DataFrame:
    """Return exact common forecast keys and reject duplicates or target mismatches."""
    keys = ["horizon", "fold", "origin", "target_end"]
    for name, frame in (("candidate", candidate), ("parent", parent), ("ewma", ewma)):
        if not set(keys + ["actual", "forecast"]).issubset(frame.columns):
            raise ValueError(f"{name} predictions missing required comparison columns")
        if frame.duplicated(keys).any():
            raise ValueError(f"{name} prediction keys must be unique")
    c = candidate.rename(
        columns={"actual": "actual_candidate", "forecast": "candidate_forecast"}
    )
    p = parent.rename(
        columns={"actual": "actual_parent", "forecast": "parent_forecast"}
    )
    e = ewma.rename(columns={"actual": "actual_ewma", "forecast": "ewma_forecast"})
    matched = c.merge(p, on=keys, how="inner", validate="one_to_one").merge(
        e, on=keys, how="inner", validate="one_to_one"
    )
    if (
        matched.empty
        or not np.allclose(
            matched.actual_candidate, matched.actual_parent, rtol=0, atol=0
        )
        or not np.allclose(
            matched.actual_candidate, matched.actual_ewma, rtol=0, atol=0
        )
    ):
        raise ValueError("matched forecast targets must be present and exactly equal")
    return matched


def freeze_protocol(gate: dict[str, object]) -> dict[str, object]:
    candidates = candidate_catalog()
    return {
        "status": "FROZEN_BEFORE_SCORING",
        "phase": "19.2",
        "source_gate": gate,
        "source_boundary": "existing warehouse only; no local or external market input; gate runs before loader",
        "features": {
            "parents": list(PARENT_FEATURES),
            "candidate_definitions": candidates,
            "information_cutoff": "completed daily OHLC bar t, assumed after close; all dependency rows <=t",
            "warmup": "rolling candidates retain missing until full 5-observation window",
        },
        "target": "RV[t,h]=sum(r[t+j]^2,j=1..h), h=1/5/20; start t+1; native rows",
        "cutoff": FROZEN_DEVELOPMENT_CUTOFF,
        "evaluation": "nested expanding chronological; 3 outer folds, 2 inner folds; closed label intervals, purge overlaps; zero extra embargo",
        "families_and_grid": {
            "ridge_alpha": list(ALPHAS),
            "elasticnet_alpha": list(ALPHAS),
            "elasticnet_l1_ratio": list(ELASTIC_L1_RATIOS),
        },
        "generation_budget": {
            "maximum_generations": MAX_GENERATIONS,
            "maximum_candidate_definitions_per_generation": MAX_CANDIDATES_PER_GENERATION,
            "registered_candidates": 9,
            "maximum_familywise_tests": FAMILYWISE_TESTS,
        },
        "generation_rule": "Within each outer training partition, evaluate registered candidates only on its inner folds. Advance only after a candidate has >=95% inner coverage, max abs train-only correlation <0.95 to parent features, negative paired QLIKE mean and familywise upper interval vs both EWMA and parent, and both comparisons improve in >=2/2 inner folds. Otherwise stop at that generation. Select winner by lowest sum of mean deltas, then feature_id. Never use outer validation to choose or mutate generations.",
        "outer_rule": "After inner-only selection, fit the frozen parent/candidate procedure on outer training and score outer validation once; no outer feedback to evolution.",
        "primary_metric": "QLIKE, lower better; candidate-minus-EWMA and candidate-minus-parent",
        "multiplicity": "Bonferroni familywise 95% across 3 generations x 3 candidates x 3 horizons x 2 model families x 2 reference comparisons = 108; unavailable tests count as non-wins",
        "inference": "paired circular moving-block bootstrap within fold; per-fold candidates h, ceil(n^(1/3)), max(h,ceil(...)), min(n,2h); report longest-block familywise interval; seed 19201; 10,000 replicates",
        "feature_stability": "report selection frequency among outer training partitions; feature/model improvement requires no one-fold-only effect",
        "stop": [
            "source gate fails",
            "alignment/source validation fails",
            "no candidate clears inner-fold gates",
            "three generations exhausted",
        ],
        "prior_negative_results": [
            "Phase 11 G1 selected no feature and explicitly stopped further generations",
            "Phase 15.3 EWMA had lowest pooled QLIKE across h=1/5/20",
            "Phase 19.1 did not fit empirical rows due unresolved source permission",
        ],
    }


def synthetic_verification() -> dict[str, object]:
    """Verify feature formulas, causality, selection gates and key matching only."""
    n = 80
    closes = 100 * np.exp(np.cumsum(np.sin(np.arange(n) / 5) * 0.001))
    opens = closes * np.exp(np.cos(np.arange(n) / 7) * 0.001)
    dates = pd.bdate_range("2020-01-01", periods=n)
    gold = pd.DataFrame(
        {
            "trade_date": dates,
            "open": opens,
            "high": np.maximum(opens, closes) * 1.002,
            "low": np.minimum(opens, closes) * 0.998,
            "close": closes,
        }
    )
    features = build_candidate_features(gold)
    mutated = gold.copy()
    mutated.loc[50:, ["open", "high", "low", "close"]] *= 1.2
    future_features = build_candidate_features(mutated)
    pd.testing.assert_frame_equal(features.iloc[:50], future_features.iloc[:50])
    blocked = choose_generation_candidate([], generation=1)
    assert blocked["decision"] == "STOP_NO_FEATURE_SELECTED"
    candidate = pd.DataFrame(
        {
            "horizon": [1, 1],
            "fold": [1, 1],
            "origin": ["a", "b"],
            "target_end": ["b", "c"],
            "actual": [0.01, 0.02],
            "forecast": [0.01, 0.02],
        }
    )
    parent = candidate.assign(forecast=[0.02, 0.03])
    ewma = candidate.assign(forecast=[0.03, 0.04])
    matched = match_prediction_keys(candidate, parent, ewma)
    assert len(matched) == 2
    selected = choose_generation_candidate(
        [
            {
                "generation": 1,
                "feature_id": "fixture",
                "coverage": 1.0,
                "correlation_gate_status": "COMPARABLE",
                "max_abs_train_correlation": 0.2,
                "mean_delta_parent": -0.01,
                "mean_delta_ewma": -0.02,
                "familywise_upper": {"parent": -0.001, "ewma": -0.002},
                "fold_deltas": [
                    {"parent": -0.01, "ewma": -0.02},
                    {"parent": -0.02, "ewma": -0.01},
                ],
            }
        ],
        generation=1,
    )
    assert selected["decision"] == "ADVANCE"
    return {
        "fixture_label": "SYNTHETIC_TEST",
        "candidate_definitions_checked": len(candidate_catalog()),
        "feature_rows_checked": n,
        "future_perturbation_prefix_invariant": True,
        "matched_key_rows_checked": len(matched),
        "selection_gate_checks": [
            "inner-only no-selection stop",
            "inner-only advancement threshold",
            "exact-key target matching",
        ],
        "market_metrics_reported": False,
    }


def _new_run_dir() -> Path:
    stamp = datetime.now(ZoneInfo("Asia/Bangkok")).strftime("%Y-%m-%d_%H-%M-%S")
    root = Path("reports/figures") / f"{stamp}_phase19_2_evolution"
    suffix = 1
    while root.exists():
        root = Path("reports/figures") / f"{stamp}_{suffix:02d}_phase19_2_evolution"
        suffix += 1
    root.mkdir(parents=True)
    return root


def run(*, run_dir: Path | None = None) -> dict[str, object]:
    root = run_dir or _new_run_dir()
    if run_dir is not None:
        root.mkdir(parents=True, exist_ok=False)
    gate = source_use_gate()
    protocol = freeze_protocol(gate)
    _json(root / "protocol.json", protocol)
    _json(root / "source_gate.json", gate)
    ledger = [
        {
            "generation": item["generation"],
            "feature_id": item["feature_id"],
            "status": "NOT_RUN_SOURCE_GATE",
            "reason": "empirical scoring prohibited until source-use permission is documented",
        }
        for item in candidate_catalog()
    ]
    _json(
        root / "feature_catalog.json",
        {
            "parent_features": list(PARENT_FEATURES),
            "candidate_definitions": candidate_catalog(),
        },
    )
    _json(root / "candidate_generation_ledger.json", ledger)
    verification = synthetic_verification()
    _json(root / "synthetic_software_verification.json", verification)
    summary = {
        "status": "EMPIRICAL_TUNING_BLOCKED_SOURCE_USE",
        "generations_scored": 0,
        "candidate_definitions_scored": 0,
        "warehouse_observations_loaded": False,
        "empirical_predictions_written": False,
        "empirical_metrics_written": False,
        "fixture_label": "SYNTHETIC_TEST",
        "synthetic_market_metrics_reported": False,
        "stop_reason": "no hash-verified scoped ML train/test authorization record for TradingView-labeled XAUUSD",
    }
    _json(root / "run_summary.json", summary)
    _manifest(root)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        action="store_true",
        help="freeze and execute the source-gated Phase 19.2 workflow",
    )
    args = parser.parse_args()
    if not args.run:
        parser.error("use --run to create the frozen source-gated run")
    print(json.dumps(run(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
