"""Bounded Phase 19.4 conditional-information diagnostics.

This module contains array-only analysis. Its caller must provide a prepared
dataset constructed from the protocol's validated PostgreSQL snapshot. It does
not connect to the warehouse or persist observations.
"""

from __future__ import annotations

import hashlib
import argparse
import json
from dataclasses import dataclass
from pathlib import Path
import subprocess
from typing import Any, Sequence

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from quant.eda.phase15_3_fair_cutoff import qlike_row_losses
from quant.eda.phase19_2_feature_evolution import (
    EPSILON,
    PARENT_FEATURES as PARENT_FEATURES,
    candidate_catalog,
)
from quant.models.evaluation import EvaluationFold
from quant.models.offline_volatility_training import _pipeline


HORIZONS = (1, 5, 20)
CANDIDATES = tuple(
    str(row["feature_id"]) for row in candidate_catalog() if row["generation"] == 1
)
RIDGE_ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)
BOOTSTRAP_REPLICATES = 5_000
BOOTSTRAP_SEED = 19404
FORECAST_HYPOTHESES = len(CANDIDATES) * len(HORIZONS)
RUN_DIR = Path("reports/figures/2026-11-08_14-10-51_xauusd_phase19_4_redundancy_audit")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_sha(payload: Any) -> str:
    return _sha(
        json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str
        ).encode("utf-8")
    )


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def plot_paired_summary(rows: Sequence[dict[str, Any]], path: Path) -> None:
    """Plot each horizon on its own labeled axis so one scale cannot hide others."""
    import matplotlib
    import matplotlib.pyplot as plt

    matplotlib.use("Agg")

    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
    positions = np.arange(len(CANDIDATES))
    for ax, horizon in zip(axes, HORIZONS):
        by_candidate = {
            row["candidate_id"]: row for row in rows if row["horizon"] == horizon
        }
        ax.axhline(0, color="black", linewidth=1, linestyle="--")
        for position, candidate in enumerate(CANDIDATES):
            row = by_candidate[candidate]
            interval = row.get("familywise_interval_95_bonferroni_9")
            mean = row.get("mean_delta_qlike_augmented_minus_parent")
            if interval is None or mean is None:
                ax.text(
                    position,
                    0.05,
                    "not estimable",
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    rotation=30,
                )
            else:
                ax.vlines(
                    position, interval[0], interval[1], color="#2c6f91", linewidth=1.5
                )
                ax.scatter([position], [mean], color="#2c6f91", zorder=3)
        ax.set_ylabel("Paired QLIKE Δ")
        ax.set_title(f"h={horizon}")
        ax.grid(axis="y", alpha=0.2)
    axes[-1].set_xticks(positions, CANDIDATES, rotation=15, ha="right")
    axes[0].text(
        0.01,
        0.98,
        "UNVERIFIED_EXPLORATORY_REAL · not validated · not for trading",
        transform=axes[0].transAxes,
        va="top",
        fontsize=8,
    )
    fig.suptitle("Phase 19.4 conditional diagnostic — adaptive development only")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


@dataclass
class StandardizedRidgeResidualizer:
    """Fit candidate-on-parent Ridge using training-only X and y transforms."""

    imputer: SimpleImputer
    x_scaler: StandardScaler
    y_scaler: StandardScaler
    model: Ridge
    fit_rows: int

    @classmethod
    def fit(
        cls, parents: np.ndarray, response: np.ndarray, *, alpha: float = 1.0
    ) -> tuple["StandardizedRidgeResidualizer", np.ndarray]:
        x = np.asarray(parents, dtype=float)
        y = np.asarray(response, dtype=float)
        if x.ndim != 2 or y.shape != (len(x),) or not len(y):
            raise ValueError("residualizer inputs must be aligned nonempty rows")
        if np.isinf(x).any() or np.isinf(y).any():
            raise ValueError("residualizer inputs cannot contain infinities")
        keep = np.isfinite(y)
        if keep.sum() < 3:
            raise ValueError("residualizer needs at least three observed response rows")
        x_fit, y_fit = x[keep], y[keep]
        y_scale = float(np.std(y_fit, ddof=0))
        if not np.isfinite(y_scale) or y_scale <= 0:
            raise ValueError("residualizer response has zero or invalid training scale")
        imputer = SimpleImputer(strategy="median")
        x_imputed = imputer.fit_transform(x_fit)
        x_scaler = StandardScaler().fit(x_imputed)
        y_scaler = StandardScaler().fit(y_fit.reshape(-1, 1))
        y_standardized = y_scaler.transform(y_fit.reshape(-1, 1)).ravel()
        model = Ridge(alpha=float(alpha), fit_intercept=True)
        model.fit(x_scaler.transform(x_imputed), y_standardized)
        residualizer = cls(imputer, x_scaler, y_scaler, model, int(keep.sum()))
        residuals = np.full(len(y), np.nan, dtype=float)
        residuals[keep] = y_standardized - model.predict(x_scaler.transform(x_imputed))
        return residualizer, residuals

    def transform(self, parents: np.ndarray, response: np.ndarray) -> np.ndarray:
        """Apply frozen fit transforms; missing candidate responses stay missing."""
        x = np.asarray(parents, dtype=float)
        y = np.asarray(response, dtype=float)
        if x.ndim != 2 or y.shape != (len(x),):
            raise ValueError("residualizer transform inputs must align")
        if np.isinf(x).any() or np.isinf(y).any():
            raise ValueError("residualizer transform inputs cannot contain infinities")
        result = np.full(len(y), np.nan, dtype=float)
        keep = np.isfinite(y)
        if keep.any():
            y_standardized = self.y_scaler.transform(y[keep].reshape(-1, 1)).ravel()
            x_imputed = self.imputer.transform(x[keep])
            prediction = self.model.predict(self.x_scaler.transform(x_imputed))
            result[keep] = y_standardized - prediction
        return result


def inner_folds_local(
    inner_folds: Sequence[EvaluationFold], outer_train: np.ndarray
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Map absolute eligible-row fold indices to an outer-train-local array."""
    outer = np.asarray(outer_train, dtype=int)
    positions = {int(index): position for position, index in enumerate(outer)}
    result = []
    for fold in inner_folds:
        try:
            train = np.asarray(
                [positions[int(i)] for i in fold.train_indices], dtype=int
            )
            evaluate = np.asarray(
                [positions[int(i)] for i in fold.evaluation_indices], dtype=int
            )
        except KeyError as exc:
            raise ValueError(
                "inner fold indices must be subsets of the outer training rows"
            ) from exc
        if (
            not len(train)
            or not len(evaluate)
            or np.intersect1d(train, evaluate).size
            or np.any(train >= len(outer))
            or np.any(evaluate >= len(outer))
        ):
            raise ValueError(
                "inner fold local indices must be nonempty, disjoint and in bounds"
            )
        result.append((train, evaluate))
    return result


def _association(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    a, b = np.asarray(x, float), np.asarray(y, float)
    keep = np.isfinite(a) & np.isfinite(b)
    a, b = a[keep], b[keep]
    record: dict[str, Any] = {
        "n": int(len(a)),
        "pearson_r": None,
        "spearman_rho": None,
        "status": "OK",
    }
    if len(a) < 3:
        record["status"] = "INSUFFICIENT_FINITE_PAIRS"
    elif np.std(a) == 0 or np.std(b) == 0:
        record["status"] = "DEGENERATE_ZERO_VARIANCE"
    else:
        record["pearson_r"] = float(pearsonr(a, b).statistic)
        record["spearman_rho"] = float(spearmanr(a, b).statistic)
    return record


def conditional_inner_associations(
    parents: np.ndarray,
    candidates: np.ndarray,
    target: np.ndarray,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    horizon: int,
) -> list[dict[str, Any]]:
    """Cross-fit candidate and log-target residuals; summarize validation association only."""
    x, c, y = (
        np.asarray(parents, float),
        np.asarray(candidates, float),
        np.asarray(target, float),
    )
    if x.ndim != 2 or y.shape != (len(x),) or c.shape != (len(x),):
        raise ValueError("association arrays must align")
    if (
        not np.isfinite(y).all()
        or (y < 0).any()
        or np.isinf(x).any()
        or np.isinf(c).any()
    ):
        raise ValueError("association arrays contain invalid values")
    # The comparison is unavailable unless both frozen inner folds can fit a
    # nonconstant candidate residualizer. Do not report just the surviving fold.
    invalid_reason = None
    for train, evaluate in folds:
        train = np.asarray(train, dtype=int)
        evaluate = np.asarray(evaluate, dtype=int)
        try:
            residualizer, _ = StandardizedRidgeResidualizer.fit(
                x[train], c[train], alpha=1.0
            )
            transformed = residualizer.transform(x[evaluate], c[evaluate])
            if not np.isfinite(transformed).any():
                raise ValueError("no candidate-observed validation rows")
        except ValueError as exc:
            invalid_reason = str(exc)
            break
    if invalid_reason is not None:
        return [
            {
                "horizon": int(horizon),
                "inner_fold": inner_number,
                "n_train": 0,
                "n_validation": 0,
                "association": {
                    "n": 0,
                    "pearson_r": None,
                    "spearman_rho": None,
                    "status": f"COMPARISON_UNAVAILABLE: {invalid_reason}",
                },
            }
            for inner_number in range(1, len(folds) + 1)
        ]
    log_target = np.log(np.maximum(y, EPSILON))
    rows = []
    for inner_number, (train, evaluate) in enumerate(folds, start=1):
        train = np.asarray(train, dtype=int)
        evaluate = np.asarray(evaluate, dtype=int)
        if (
            not len(train)
            or not len(evaluate)
            or np.intersect1d(train, evaluate).size
            or np.any(train < 0)
            or np.any(evaluate < 0)
            or np.any(train >= len(y))
            or np.any(evaluate >= len(y))
        ):
            raise ValueError("association folds must be disjoint aligned indices")
        train_keep = np.isfinite(c[train]) & np.isfinite(log_target[train])
        train_rows = train[train_keep]
        if len(train_rows) < 3:
            rows.append(
                {
                    "horizon": int(horizon),
                    "inner_fold": inner_number,
                    "n_train": int(len(train_rows)),
                    "n_validation": 0,
                    "association": {
                        "n": 0,
                        "pearson_r": None,
                        "spearman_rho": None,
                        "status": "INSUFFICIENT_TRAIN_ROWS",
                    },
                }
            )
            continue
        try:
            candidate_residualizer, _ = StandardizedRidgeResidualizer.fit(
                x[train_rows], c[train_rows], alpha=1.0
            )
            target_residualizer, _ = StandardizedRidgeResidualizer.fit(
                x[train_rows], log_target[train_rows], alpha=1.0
            )
        except ValueError as exc:
            rows.append(
                {
                    "horizon": int(horizon),
                    "inner_fold": inner_number,
                    "n_train": int(len(train_rows)),
                    "n_validation": 0,
                    "association": {
                        "n": 0,
                        "pearson_r": None,
                        "spearman_rho": None,
                        "status": f"RESIDUALIZER_UNAVAILABLE: {exc}",
                    },
                }
            )
            continue
        candidate_residual = candidate_residualizer.transform(x[evaluate], c[evaluate])
        target_residual = target_residualizer.transform(
            x[evaluate], log_target[evaluate]
        )
        rows.append(
            {
                "horizon": int(horizon),
                "inner_fold": inner_number,
                "n_train": int(len(train_rows)),
                "n_validation": int(len(evaluate)),
                "association": _association(candidate_residual, target_residual),
            }
        )
    return rows


def _fit_ridge_predictions(
    x_train: np.ndarray, y_train: np.ndarray, x_evaluate: np.ndarray, alpha: float
) -> np.ndarray:
    if (
        not len(x_train)
        or not len(x_evaluate)
        or not np.isfinite(y_train).all()
        or (y_train < 0).any()
        or np.isinf(x_train).any()
        or np.isinf(x_evaluate).any()
    ):
        raise ValueError(
            "Ridge fit requires finite nonnegative labels and valid feature matrices"
        )
    model = _pipeline("ridge", float(alpha), None)
    model.fit(x_train, np.log(np.maximum(y_train, EPSILON)))
    return np.exp(np.clip(model.predict(x_evaluate), np.log(EPSILON), 10.0))


def _tune_inner_variant(
    blocks: Sequence[dict[str, np.ndarray]],
    *,
    augmented: bool,
) -> dict[str, Any]:
    trials = []
    for alpha in RIDGE_ALPHAS:
        losses, weights = [], []
        for block in blocks:
            if augmented:
                xtr, xev = block["augmented_train"], block["augmented_eval"]
            else:
                xtr, xev = block["parent_train"], block["parent_eval"]
            prediction = _fit_ridge_predictions(xtr, block["target_train"], xev, alpha)
            losses.extend(qlike_row_losses(block["target_eval"], prediction).tolist())
            weights.append(len(block["target_eval"]))
        trials.append(
            {
                "alpha": float(alpha),
                "pooled_inner_qlike": float(np.mean(losses)) if losses else None,
                "evaluation_rows": int(sum(weights)),
            }
        )
    chosen = min(trials, key=lambda row: (row["pooled_inner_qlike"], row["alpha"]))
    return {"selected": chosen, "trials": trials}


def _prepare_inner_blocks(
    parents: np.ndarray,
    candidate: np.ndarray,
    target: np.ndarray,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
) -> list[dict[str, np.ndarray]]:
    """Fit each residualizer on inner-train rows and freeze common sample masks."""
    x, c, y = (
        np.asarray(parents, float),
        np.asarray(candidate, float),
        np.asarray(target, float),
    )
    if x.ndim != 2 or c.shape != (len(x),) or y.shape != (len(x),):
        raise ValueError("inner fold arrays must align")
    if len(folds) != 2:
        raise ValueError("the frozen protocol requires exactly two inner folds")
    blocks = []
    for fold_number, (train, evaluate) in enumerate(folds, start=1):
        train, evaluate = np.asarray(train, int), np.asarray(evaluate, int)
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
                "inner fold indices must be nonempty, disjoint and in bounds"
            )
        residualizer, train_residual = StandardizedRidgeResidualizer.fit(
            x[train], c[train], alpha=1.0
        )
        eval_residual = residualizer.transform(x[evaluate], c[evaluate])
        common_train = np.isfinite(train_residual) & np.isfinite(y[train])
        common_eval = np.isfinite(eval_residual) & np.isfinite(y[evaluate])
        if not common_train.any() or not common_eval.any():
            raise ValueError(
                f"inner fold {fold_number} has no matched candidate-observed rows"
            )
        xtr, xev = x[train][common_train], x[evaluate][common_eval]
        ztr, zev = train_residual[common_train], eval_residual[common_eval]
        blocks.append(
            {
                "parent_train": xtr,
                "parent_eval": xev,
                "augmented_train": np.column_stack([xtr, ztr]),
                "augmented_eval": np.column_stack([xev, zev]),
                "target_train": y[train][common_train],
                "target_eval": y[evaluate][common_eval],
            }
        )
    return blocks


def _circular_indices(
    n: int, block: int, replicates: int, rng: np.random.Generator
) -> np.ndarray:
    if n < 1:
        raise ValueError("bootstrap fold must contain rows")
    local_block = min(max(1, int(block)), n)
    n_blocks = int(np.ceil(n / local_block))
    starts = rng.integers(0, n, size=(replicates, n_blocks))
    indices = (starts[..., None] + np.arange(local_block)) % n
    return indices.reshape(replicates, -1)[:, :n]


def paired_block_bootstrap(
    fold_deltas: Sequence[np.ndarray],
    horizon: int,
    *,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Return the frozen 9-test Bonferroni interval and centered bootstrap p-value."""
    arrays = [np.asarray(values, dtype=float) for values in fold_deltas]
    if (
        len(arrays) < 2
        or len(arrays) > 3
        or any(a.ndim != 1 or not len(a) or not np.isfinite(a).all() for a in arrays)
    ):
        raise ValueError(
            "bootstrap needs two or three nonempty finite outer-fold delta vectors"
        )
    if horizon not in HORIZONS or replicates < 1:
        raise ValueError("unsupported horizon or replicate count")
    fold_blocks = []
    for values in arrays:
        n = len(values)
        cube = int(np.ceil(n ** (1 / 3)))
        fold_blocks.append(
            sorted(
                {
                    max(1, min(int(b), n))
                    for b in (horizon, cube, max(horizon, cube), min(n, 2 * horizon))
                }
            )
        )
    union = sorted({block for blocks in fold_blocks for block in blocks})
    weights = np.asarray([len(values) for values in arrays], float)
    observed = float(np.average([a.mean() for a in arrays], weights=weights))
    distributions: dict[int, np.ndarray] = {}
    seed_offset = 0
    for block in union:
        fold_means = []
        for fold_i, values in enumerate(arrays):
            rng = np.random.default_rng(
                seed + 97 * horizon + 1009 * fold_i + 7919 * block + seed_offset
            )
            indices = _circular_indices(len(values), block, replicates, rng)
            fold_means.append(values[indices].mean(axis=1))
        distributions[block] = np.average(
            np.vstack(fold_means), axis=0, weights=weights
        )
        seed_offset += 1
    longest = max(union)
    draws = distributions[longest]
    tail = 0.05 / (2 * FORECAST_HYPOTHESES)
    interval = [float(np.quantile(draws, tail)), float(np.quantile(draws, 1 - tail))]
    p_value = float(
        (1 + np.count_nonzero(np.abs(draws - observed) >= abs(observed)))
        / (replicates + 1)
    )
    block_summary = {
        str(block): {
            "familywise_interval": [
                float(np.quantile(values, tail)),
                float(np.quantile(values, 1 - tail)),
            ],
            "pooled_mean": float(values.mean()),
        }
        for block, values in distributions.items()
    }
    return {
        "replicates": int(replicates),
        "seed": int(seed),
        "block_candidates_by_fold": fold_blocks,
        "block_union": union,
        "registered_longest_block": int(longest),
        "observed_mean_delta": observed,
        "familywise_interval_95_bonferroni_9": interval,
        "centered_bootstrap_p": p_value,
        "block_summaries": block_summary,
    }


def holm_adjust(p_values: dict[str, float | None]) -> dict[str, float | None]:
    """Holm-adjust the fixed nine-hypothesis family; unavailable tests count as p=1."""
    keys = list(p_values)
    if len(keys) != FORECAST_HYPOTHESES:
        raise ValueError(
            "Holm family must contain exactly 9 candidate-by-horizon tests"
        )
    ordered = sorted(
        keys,
        key=lambda key: (1.0 if p_values[key] is None else float(p_values[key]), key),
    )
    adjusted: dict[str, float | None] = {key: None for key in keys}
    running = 0.0
    for rank, key in enumerate(ordered):
        raw = 1.0 if p_values[key] is None else float(p_values[key])
        running = max(running, min(1.0, (len(keys) - rank) * raw))
        adjusted[key] = float(running)
    return adjusted


def _tail_summary(deltas: np.ndarray) -> dict[str, Any]:
    x = np.asarray(deltas, float)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("tail summary requires a nonempty finite paired-loss vector")
    positive = np.sort(x[x > 0])[::-1]
    denominator = float(positive.sum())

    def contribution(fraction: float) -> float | None:
        if denominator <= 0:
            return None
        count = max(1, int(np.ceil(fraction * len(x))))
        return float(positive[:count].sum() / denominator)

    return {
        "n": int(len(x)),
        "mean": float(np.mean(x)),
        "median": float(np.median(x)),
        "p95": float(np.quantile(x, 0.95)),
        "p99": float(np.quantile(x, 0.99)),
        "positive_delta_sum": denominator,
        "top_positive_1pct_contribution": contribution(0.01),
        "top_positive_5pct_contribution": contribution(0.05),
    }


def _fold_metric_rows(
    prepared: dict[str, Any],
    *,
    candidate_id: str,
    horizon: int,
    outer_index: int,
    alpha_parent: float,
    alpha_augmented: float,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    ids = np.asarray(prepared["eligible"][horizon], int)
    target = np.asarray(prepared["target"][horizon], float)[ids]
    parents = np.asarray(prepared["x"], float)[ids]
    candidate = np.asarray(prepared["candidate_values"][candidate_id], float)[ids]
    nested = prepared["nested"][horizon]
    outer = nested.outer_folds[outer_index]
    train, evaluate = (
        np.asarray(outer.train_indices, int),
        np.asarray(outer.evaluation_indices, int),
    )
    try:
        residualizer, train_residual = StandardizedRidgeResidualizer.fit(
            parents[train], candidate[train], alpha=1.0
        )
    except ValueError:
        return [], np.asarray([], float)
    eval_residual = residualizer.transform(parents[evaluate], candidate[evaluate])
    train_keep = np.isfinite(train_residual) & np.isfinite(target[train])
    eval_keep = np.isfinite(eval_residual) & np.isfinite(target[evaluate])
    if not train_keep.any() or not eval_keep.any():
        return [], np.asarray([], float)
    y_train = target[train][train_keep]
    y_eval = target[evaluate][eval_keep]
    parent_train = parents[train][train_keep]
    parent_eval = parents[evaluate][eval_keep]
    candidate_train = train_residual[train_keep]
    candidate_eval = eval_residual[eval_keep]
    parent_prediction = _fit_ridge_predictions(
        parent_train, y_train, parent_eval, alpha_parent
    )
    augmented_prediction = _fit_ridge_predictions(
        np.column_stack([parent_train, candidate_train]),
        y_train,
        np.column_stack([parent_eval, candidate_eval]),
        alpha_augmented,
    )
    delta = qlike_row_losses(y_eval, augmented_prediction) - qlike_row_losses(
        y_eval, parent_prediction
    )
    row_indices = ids[evaluate][eval_keep]
    dates = prepared["dates"]
    rows = [
        {
            "candidate_id": candidate_id,
            "horizon": int(horizon),
            "outer_fold": int(outer.fold),
            "origin_index": int(origin),
            "origin": str(dates[origin].date()),
            "target_end_index": int(origin + horizon),
            "target_end": str(dates[origin + horizon].date()),
            "actual": float(actual),
            "parent_forecast": float(pf),
            "augmented_forecast": float(af),
            "delta_qlike_augmented_minus_parent": float(dl),
        }
        for origin, actual, pf, af, dl in zip(
            row_indices, y_eval, parent_prediction, augmented_prediction, delta
        )
    ]
    return rows, delta


def run_conditional_stage(
    prepared: dict[str, Any],
    *,
    trigger_passed: bool,
    bootstrap_replicates: int = BOOTSTRAP_REPLICATES,
) -> dict[str, Any]:
    """Run the fixed 3-question conditional study on an already prepared snapshot.

    Call only after the Chief reviews the completed Stage 1/2 artifacts and
    confirms the predeclared Stage 2 trigger. No database access occurs here.
    """
    if not trigger_passed:
        raise ValueError(
            "Phase 19.4 conditional stage requires the frozen Stage 2 trigger"
        )
    if bootstrap_replicates < 1:
        raise ValueError("bootstrap_replicates must be positive")
    association_records: list[dict[str, Any]] = []
    comparison_records: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    p_values: dict[str, float | None] = {}
    for candidate_id in CANDIDATES:
        for horizon in HORIZONS:
            hypothesis = f"{candidate_id}:h{horizon}"
            ids = np.asarray(prepared["eligible"][horizon], int)
            y = np.asarray(prepared["target"][horizon], float)[ids]
            x = np.asarray(prepared["x"], float)[ids]
            candidate = np.asarray(prepared["candidate_values"][candidate_id], float)[
                ids
            ]
            nested = prepared["nested"][horizon]
            fold_deltas: list[np.ndarray] = []
            fold_rows: list[list[dict[str, Any]]] = []
            tuning: list[dict[str, Any]] = []
            outer_fold_statuses: list[dict[str, Any]] = []
            for outer_index, outer in enumerate(nested.outer_folds):
                train = np.asarray(outer.train_indices, int)
                inner = inner_folds_local(nested.inner_folds[outer_index], train)
                try:
                    inner_blocks = _prepare_inner_blocks(
                        x[train], candidate[train], y[train], inner
                    )
                except ValueError as exc:
                    outer_fold_statuses.append(
                        {
                            "outer_fold": int(outer.fold),
                            "status": "INVALID_INNER_RESIDUALIZER",
                            "reason": str(exc),
                            "paired_rows": 0,
                        }
                    )
                    association_records.extend(
                        {
                            "candidate_id": candidate_id,
                            "outer_fold": int(outer.fold),
                            "horizon": int(horizon),
                            "inner_fold": inner_number,
                            "n_train": 0,
                            "n_validation": 0,
                            "association": {
                                "n": 0,
                                "pearson_r": None,
                                "spearman_rho": None,
                                "status": f"COMPARISON_UNAVAILABLE: {exc}",
                            },
                        }
                        for inner_number in range(1, len(inner) + 1)
                    )
                    continue
                associations = conditional_inner_associations(
                    x[train], candidate[train], y[train], inner, horizon=horizon
                )
                for assoc in associations:
                    association_records.append(
                        {
                            "candidate_id": candidate_id,
                            "outer_fold": int(outer.fold),
                            **assoc,
                        }
                    )
                parent_tuning = _tune_inner_variant(inner_blocks, augmented=False)
                augmented_tuning = _tune_inner_variant(inner_blocks, augmented=True)
                tuning.append(
                    {
                        "outer_fold": int(outer.fold),
                        "parent": parent_tuning,
                        "augmented": augmented_tuning,
                    }
                )
                rows, delta = _fold_metric_rows(
                    prepared,
                    candidate_id=candidate_id,
                    horizon=horizon,
                    outer_index=outer_index,
                    alpha_parent=float(parent_tuning["selected"]["alpha"]),
                    alpha_augmented=float(augmented_tuning["selected"]["alpha"]),
                )
                if len(rows):
                    fold_rows.append(rows)
                    fold_deltas.append(delta)
                    outer_fold_statuses.append(
                        {
                            "outer_fold": int(outer.fold),
                            "status": "VALID",
                            "paired_rows": len(rows),
                        }
                    )
                else:
                    outer_fold_statuses.append(
                        {
                            "outer_fold": int(outer.fold),
                            "status": "INVALID_OUTER_RESIDUALIZER_OR_SAMPLE",
                            "paired_rows": 0,
                        }
                    )
            if len(fold_deltas) >= 2:
                status = "OK" if len(fold_deltas) == 3 else "PARTIAL_VALID_OUTER_FOLDS"
                boot = paired_block_bootstrap(
                    fold_deltas,
                    horizon,
                    replicates=bootstrap_replicates,
                    seed=BOOTSTRAP_SEED + sum(map(ord, candidate_id)) + horizon,
                )
                all_delta = np.concatenate(fold_deltas)
                row = {
                    "hypothesis": hypothesis,
                    "candidate_id": candidate_id,
                    "horizon": int(horizon),
                    "status": status,
                    "outer_rows": int(len(all_delta)),
                    "bootstrap": boot,
                    "tail_summary": _tail_summary(all_delta),
                    "valid_outer_folds": len(fold_deltas),
                    "outer_fold_statuses": outer_fold_statuses,
                    "inner_tuning": tuning,
                }
                p_values[hypothesis] = float(boot["centered_bootstrap_p"])
                for rows in fold_rows:
                    prediction_rows.extend(rows)
            else:
                status = "INSUFFICIENT_VALID_OUTER_FOLDS"
                row = {
                    "hypothesis": hypothesis,
                    "candidate_id": candidate_id,
                    "horizon": int(horizon),
                    "status": status,
                    "paired_n": 0,
                    "outer_rows": 0,
                    "centered_bootstrap_p": None,
                    "familywise_interval_95_bonferroni_9": None,
                    "valid_outer_folds": len(fold_deltas),
                    "outer_fold_statuses": outer_fold_statuses,
                    "reason": "fewer than two valid common outer-fold comparisons",
                    "inner_tuning": tuning,
                }
                p_values[hypothesis] = None
            comparison_records.append(row)
    adjusted = holm_adjust(p_values)
    for row in comparison_records:
        row["holm_adjusted_p"] = adjusted[row["hypothesis"]]
    return {
        "status": "CONDITIONAL_DIAGNOSTICS_COMPLETE",
        "classification": "UNVERIFIED_EXPLORATORY_REAL",
        "interpretation": "adaptive development diagnostics; not validation, promotion, or trading evidence",
        "hypothesis_count": FORECAST_HYPOTHESES,
        "forecast_tests_run": sum(
            row["status"] in ("OK", "PARTIAL_VALID_OUTER_FOLDS")
            for row in comparison_records
        ),
        "associations": association_records,
        "paired_loss_summary": comparison_records,
        "matched_predictions": prediction_rows,
        "controls": {
            "future_data_perturbation": "covered by synthetic-only tests; not an empirical result",
            "shuffled_label": "covered by synthetic-only tests; not an empirical result",
        },
        "raw_warehouse_rows_persisted": False,
    }


def run_postgres_stage3() -> dict[str, Any]:
    """Read one validated PostgreSQL snapshot, run twice in memory, persist aggregates."""
    from quant.eda.phase19_3_real_evolution import (
        load_postgres_snapshot,
        prepare,
        validate_snapshot,
    )

    root = RUN_DIR
    protocol_paths = {
        "protocol.json": root / "protocol.json",
        "protocol_amendment.json": root / "protocol_amendment.json",
        "protocol_stage3_clarification.json": root
        / "protocol_stage3_clarification.json",
    }
    expected = {
        "protocol.json": "5f26fe9849782fedbcef81e664183ff00d5a38acde56129dc39ad8e7d33ad765",
        "protocol_amendment.json": "48de244f19dfb75949280cf83f2292a9d2498f2eb8a93a5fc56f05a8b73a776d",
        "protocol_stage3_clarification.json": "8f6b0d0ffb254397195dffa22caf657e7c78ace24d114f4106db34b185d5c88e",
    }
    observed = {name: _sha(path.read_bytes()) for name, path in protocol_paths.items()}
    if observed != expected:
        raise ValueError(f"frozen Phase 19.4 protocol fingerprints changed: {observed}")
    for name, path in protocol_paths.items():
        sidecar = path.with_name(path.stem + ".sha256")
        if (
            sidecar.exists()
            and sidecar.read_text(encoding="utf-8").split()[0] != observed[name]
        ):
            raise ValueError(f"protocol checksum sidecar mismatch for {name}")
    trigger = json.loads((root / "stage3_trigger.json").read_text(encoding="utf-8"))
    if trigger.get("triggered") is not True:
        raise ValueError("Stage 3 has not passed its frozen Stage 2 trigger")
    if trigger.get("forecast_tests_run") is not False:
        raise ValueError("Stage 3 appears to have already been scored")

    snapshot = json.loads(
        (
            root / "../2026-11-08_13-32-04_xauusd_phase19_3_real/data_snapshot.json"
        ).read_text(encoding="utf-8")
    )
    protocol = json.loads(protocol_paths["protocol.json"].read_text(encoding="utf-8"))
    if snapshot["sha256_canonical_rows"] != protocol["source"]["canonical_rows_sha256"]:
        raise ValueError(
            "Phase 19.4 source snapshot fingerprint does not match frozen protocol"
        )
    raw = load_postgres_snapshot()
    frame = validate_snapshot(raw, snapshot)
    prepared = prepare(frame)
    loaded_rows = len(frame)
    source_hash = snapshot["sha256_canonical_rows"]
    # Do not retain or persist raw OHLC after causal transforms and folds exist.
    del raw, frame
    for large_raw_key in ("frame", "close", "daily_var"):
        prepared.pop(large_raw_key, None)

    first = run_conditional_stage(prepared, trigger_passed=True)
    second = run_conditional_stage(prepared, trigger_passed=True)
    reproducible_parts = {
        "associations": first["associations"],
        "paired_loss_summary": first["paired_loss_summary"],
        "matched_predictions_in_memory": first["matched_predictions"],
    }
    repeated_parts = {
        "associations": second["associations"],
        "paired_loss_summary": second["paired_loss_summary"],
        "matched_predictions_in_memory": second["matched_predictions"],
    }
    hashes = {
        name: {
            "first_sha256": _canonical_sha(value),
            "repeat_sha256": _canonical_sha(repeated_parts[name]),
            "identical": _canonical_sha(value) == _canonical_sha(repeated_parts[name]),
        }
        for name, value in reproducible_parts.items()
    }
    if not all(item["identical"] for item in hashes.values()):
        raise RuntimeError("same-snapshot conditional rerun was not deterministic")

    aggregate_rows = []
    for record in first["paired_loss_summary"]:
        bootstrap = record.get("bootstrap")
        tail = record.get("tail_summary")
        aggregate_rows.append(
            {
                "hypothesis": record["hypothesis"],
                "candidate_id": record["candidate_id"],
                "horizon": record["horizon"],
                "status": record["status"],
                "paired_n": tail["n"] if tail else 0,
                "valid_outer_folds": record.get("valid_outer_folds", 0),
                "mean_delta_qlike_augmented_minus_parent": tail["mean"]
                if tail
                else None,
                "median_delta": tail["median"] if tail else None,
                "p95_delta": tail["p95"] if tail else None,
                "p99_delta": tail["p99"] if tail else None,
                "top_positive_1pct_contribution": tail["top_positive_1pct_contribution"]
                if tail
                else None,
                "top_positive_5pct_contribution": tail["top_positive_5pct_contribution"]
                if tail
                else None,
                "familywise_interval_95_bonferroni_9": bootstrap[
                    "familywise_interval_95_bonferroni_9"
                ]
                if bootstrap
                else None,
                "centered_bootstrap_p": bootstrap["centered_bootstrap_p"]
                if bootstrap
                else None,
                "holm_adjusted_p": record.get("holm_adjusted_p"),
                "outer_fold_statuses": record.get("outer_fold_statuses", []),
            }
        )
    tests_payload = {
        "phase": "19.4",
        "status": first["status"],
        "classification": first["classification"],
        "source_snapshot_sha256": source_hash,
        "forecast_hypothesis_count": first["hypothesis_count"],
        "forecast_tests_run": first["forecast_tests_run"],
        "association_method": "cross-fitted inner validation residual Pearson/Spearman; descriptive only; no association p-values",
        "associations": first["associations"],
        "paired_tests": first["paired_loss_summary"],
        "controls": first["controls"],
        "raw_warehouse_rows_persisted": False,
        "matched_row_forecasts_persisted": False,
    }
    _write_json(root / "conditional_tests.json", tests_payload)
    _write_json(
        root / "paired_loss_summary.json",
        {
            "multiplicity_family": [
                f"{candidate}:h{h}" for candidate in CANDIDATES for h in HORIZONS
            ],
            "multiplicity_method": "paired block-bootstrap Bonferroni 95% intervals and centered-bootstrap p-values with Holm adjustment across 9 tests",
            "tests": aggregate_rows,
            "raw_warehouse_rows_persisted": False,
            "matched_row_forecasts_persisted": False,
        },
    )
    _write_json(
        root / "conditional_reproducibility.json",
        {
            "same_in_memory_snapshot_reused": True,
            "database_queried_once": True,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "artifacts": hashes,
            "repeat_run_identical": all(item["identical"] for item in hashes.values()),
            "matched_prediction_rows_hashed_but_not_persisted": True,
        },
    )
    import matplotlib

    matplotlib.use("Agg")

    plot_paired_summary(aggregate_rows, root / "plots" / "conditional_qlike_delta.png")

    summary = {
        "phase": "19.4",
        "status": "STAGE_3_COMPLETE",
        "decision_scope": "adaptive conditional diagnostics; no feature promotion",
        "classification": "UNVERIFIED_EXPLORATORY_REAL",
        "claims": "NOT VALIDATED / NOT FOR TRADING; historical PIT unverified",
        "rows_loaded": loaded_rows,
        "source_snapshot_sha256": source_hash,
        "raw_warehouse_rows_persisted": False,
        "forecast_hypotheses": FORECAST_HYPOTHESES,
        "inferential_tests_estimable": first["forecast_tests_run"],
        "paired_prediction_rows_hashed_not_written": len(first["matched_predictions"]),
        "conditional_stage_trigger": {
            "triggered": bool(trigger.get("triggered")),
            "reason": trigger.get("reason"),
        },
        "reproducibility_verified": all(item["identical"] for item in hashes.values()),
    }
    _write_json(root / "phase19_4_conditional_summary.json", summary)

    code_path = Path(__file__)
    test_path = Path("tests/eda/test_phase19_4_conditional.py")
    implementation = {
        "protocol_sha256": observed["protocol.json"],
        "protocol_amendment_sha256": observed["protocol_amendment.json"],
        "stage3_clarification_sha256": observed["protocol_stage3_clarification.json"],
        "implementation_sha256": _sha(code_path.read_bytes()),
        "synthetic_test_sha256": _sha(test_path.read_bytes()),
        "source_snapshot_sha256": source_hash,
        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "raw_warehouse_rows_persisted": False,
    }
    _write_json(root / "conditional_implementation.json", implementation)
    artifacts = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            payload = path.read_bytes()
            artifacts[path.relative_to(root).as_posix()] = {
                "sha256": _sha(payload),
                "size_bytes": len(payload),
            }
    manifest = {
        "phase": "19.4",
        "protocol_version": "1.0.2",
        "git_head": implementation["git_head"],
        "protocol_sha256": observed["protocol.json"],
        "protocol_amendment_sha256": observed["protocol_amendment.json"],
        "stage3_clarification_sha256": observed["protocol_stage3_clarification.json"],
        "implementation_sha256": implementation["implementation_sha256"],
        "source_snapshot_sha256": source_hash,
        "raw_observations_persisted": False,
        "artifacts": artifacts,
    }
    _write_json(root / "manifest.json", manifest)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the frozen, read-only Phase 19.4 Stage 3 study"
    )
    parser.add_argument(
        "--run-stage3",
        action="store_true",
        help="load the validated PostgreSQL snapshot and run Stage 3",
    )
    args = parser.parse_args()
    if not args.run_stage3:
        parser.error("pass --run-stage3 to execute the predeclared Stage 3 study")
    print(json.dumps(run_postgres_stage3(), indent=2, sort_keys=True))
