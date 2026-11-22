"""Run bounded Phase 11 evolutionary feature research on development folds only.

Real-data outputs stay UNVERIFIED_EXPLORATORY_REAL. Observation labels are
chronology proxies only; this runner never opens the protected forward flow.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
from typing import Any, Sequence
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from quant.eda.feature_evolution import FeatureEvolution, materialize_candidates
from quant.eda.phase10_run import (
    HORIZONS,
    PERMITTED_FEATURES as PERMITTED_FEATURES,
    _folds,
    _input_classification,
    _prepare,
)
from quant.models.evaluation import FROZEN_DEVELOPMENT_CUTOFF

WARNING = "UNVERIFIED_EXPLORATORY_REAL / NOT VALIDATED / NOT FOR TRADING"
BASELINE_NAMES = ("zero_return", "historical_mean", "persistence", "parent_ridge")
MAX_CANDIDATES = 20
BOOTSTRAP_REPLICATES = 1000


def _bytes_json(value: Any) -> bytes:
    return (
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False, default=str) + "\n"
    ).encode()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_bytes_json(value))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float | int]:
    errors = actual - predicted
    return {
        "n": int(len(actual)),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "mae": float(np.mean(np.abs(errors))),
        "directional_accuracy": float(np.mean(np.sign(actual) == np.sign(predicted))),
    }


def _ic_diagnostic(feature: np.ndarray, target: np.ndarray) -> dict[str, Any]:
    valid = np.isfinite(feature) & np.isfinite(target)
    x, y = np.asarray(feature[valid], float), np.asarray(target[valid], float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return {
            "n": int(len(x)),
            "pearson_ic": None,
            "rank_ic": None,
            "interpretation": "descriptive only; insufficient or constant sample",
        }
    pearson = float(np.corrcoef(x, y)[0, 1])
    rank_ic = float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])
    return {
        "n": int(len(x)),
        "pearson_ic": pearson if np.isfinite(pearson) else None,
        "rank_ic": rank_ic if np.isfinite(rank_ic) else None,
        "interpretation": "descriptive development-fold statistic; no inferential claim",
    }


def _ridge_pipeline(alpha: float):
    return make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=float(alpha))
    )


def _select_alpha(
    x: np.ndarray, y: np.ndarray, folds: Sequence[Any]
) -> tuple[float, list[float]]:
    candidates = (0.1, 1.0, 10.0)
    fold_scores: list[float] = []
    for alpha in candidates:
        errors = []
        for fold in folds:
            train = np.asarray(fold.train_indices, dtype=int)
            valid = np.asarray(fold.evaluation_indices, dtype=int)
            estimator = _ridge_pipeline(alpha)
            estimator.fit(x[train], y[train])
            errors.extend((y[valid] - estimator.predict(x[valid])) ** 2)
        fold_scores.append(float(np.sqrt(np.mean(errors))))
    return candidates[int(np.argmin(fold_scores))], fold_scores


def _bootstrap_improvement(
    actual: np.ndarray,
    candidate: np.ndarray,
    reference: np.ndarray,
    segments: Sequence[np.ndarray],
    *,
    block_length: int,
    seed: int,
    replicates: int = BOOTSTRAP_REPLICATES,
) -> dict[str, Any]:
    """Paired circular moving-block interval for RMSE(reference)-RMSE(candidate)."""
    if (
        not len(actual)
        or len(actual) != len(candidate)
        or len(actual) != len(reference)
    ):
        return {
            "status": "UNAVAILABLE",
            "lower_95": None,
            "upper_95": None,
            "two_sided_p": 1.0,
            "replicates": 0,
        }
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates, dtype=float)
    usable_segments = [np.asarray(group, dtype=int) for group in segments if len(group)]
    for replicate in range(replicates):
        selected: list[int] = []
        for group in usable_segments:
            n = len(group)
            chosen: list[int] = []
            while len(chosen) < n:
                start = int(rng.integers(0, n))
                chosen.extend(group[(start + np.arange(block_length)) % n].tolist())
            selected.extend(chosen[:n])
        ids = np.asarray(selected, dtype=int)
        improvement = np.sqrt(np.mean((actual[ids] - reference[ids]) ** 2)) - np.sqrt(
            np.mean((actual[ids] - candidate[ids]) ** 2)
        )
        draws[replicate] = improvement
    lower, upper = np.quantile(draws, [0.025, 0.975])
    p = min(1.0, 2.0 * min(float(np.mean(draws <= 0)), float(np.mean(draws >= 0))))
    return {
        "status": "COMPLETED",
        "lower_95": float(lower),
        "upper_95": float(upper),
        "two_sided_p": float(max(1.0 / (replicates + 1), p)),
        "replicates": int(replicates),
        "block_length": int(block_length),
        "seed": int(seed),
        "method": "paired circular moving-block bootstrap, sampled within outer fold boundaries; exploratory",
        "positive_values_favor_candidate": True,
    }


def _holm(p_values: Sequence[float]) -> list[float]:
    if any(not np.isfinite(p) or p < 0 or p > 1 for p in p_values):
        raise ValueError("p-values must be finite and in [0, 1]")
    m = len(p_values)
    order = np.argsort(np.asarray(p_values, dtype=float), kind="stable")
    adjusted = np.ones(m, dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (m - rank) * float(p_values[index]))
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def _pooled(
    fold_outputs: Sequence[dict[str, Any]], key: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    actual_parts, prediction_parts, reference_parts, segments = [], [], [], []
    offset = 0
    for output in fold_outputs:
        actual = np.asarray(output["actual"], dtype=float)
        prediction = np.asarray(output[key], dtype=float)
        reference = np.asarray(output["parent_ridge"], dtype=float)
        actual_parts.append(actual)
        prediction_parts.append(prediction)
        reference_parts.append(reference)
        segments.append(np.arange(offset, offset + len(actual), dtype=int))
        offset += len(actual)
    return (
        np.concatenate(actual_parts),
        np.concatenate(prediction_parts),
        np.concatenate(reference_parts),
        segments,
    )


def _correlation_prune(
    candidate: pd.Series, base: pd.DataFrame, train_ids: np.ndarray
) -> dict[str, Any]:
    correlations: dict[str, float | None] = {}
    values = pd.to_numeric(candidate, errors="coerce").to_numpy(float)
    for name in base.columns:
        other = base[name].to_numpy(float)
        valid = np.isfinite(values[train_ids]) & np.isfinite(other[train_ids])
        if (
            valid.sum() < 3
            or np.ptp(values[train_ids][valid]) == 0
            or np.ptp(other[train_ids][valid]) == 0
        ):
            correlations[str(name)] = None
            continue
        correlations[str(name)] = float(
            np.corrcoef(values[train_ids][valid], other[train_ids][valid])[0, 1]
        )
    finite = {name: value for name, value in correlations.items() if value is not None}
    max_name, max_value = (
        max(finite.items(), key=lambda item: abs(item[1])) if finite else (None, None)
    )
    return {
        "correlations": correlations,
        "max_abs_correlation_feature": max_name,
        "max_abs_correlation": abs(max_value) if max_value is not None else None,
        "redundant": bool(max_value is not None and abs(max_value) >= 0.95),
    }


def _evaluate_parent(
    base: pd.DataFrame, y: np.ndarray, evaluation: Any, *, horizon: int, seed: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    x = base.to_numpy(dtype=float)
    outputs: list[dict[str, Any]] = []
    for outer_i, fold in enumerate(evaluation.outer_folds):
        train = np.asarray(fold.train_indices, dtype=int)
        valid = np.asarray(fold.evaluation_indices, dtype=int)
        alpha, inner_rmse = _select_alpha(x, y, evaluation.inner_folds[outer_i])
        estimator = _ridge_pipeline(alpha)
        estimator.fit(x[train], y[train])
        parent_prediction = estimator.predict(x[valid])
        train_mean = np.full(len(valid), float(np.mean(y[train])))
        persistence = horizon * x[valid, list(base.columns).index("log_return_1")]
        outputs.append(
            {
                "fold": int(fold.fold),
                "train_indices": train,
                "evaluation_indices": valid,
                "actual": y[valid],
                "parent_ridge": parent_prediction,
                "zero_return": np.zeros(len(valid)),
                "historical_mean": train_mean,
                "persistence": persistence,
                "alpha": float(alpha),
                "inner_rmse_by_alpha": inner_rmse,
            }
        )
    pooled = {}
    for name in (*BASELINE_NAMES,):
        preds = np.concatenate([np.asarray(row[name]) for row in outputs])
        actual = np.concatenate([np.asarray(row["actual"]) for row in outputs])
        pooled[name] = _metrics(actual, preds)
    return outputs, pooled


def _evaluate_candidate(
    base: pd.DataFrame,
    candidate: pd.Series,
    y: np.ndarray,
    evaluation: Any,
    *,
    horizon: int,
    seed: int,
    bootstrap_replicates: int,
) -> dict[str, Any]:
    parent_outputs, parent_pooled = _evaluate_parent(
        base, y, evaluation, horizon=horizon, seed=seed
    )
    matrix = pd.concat([base, candidate.rename(str(candidate.name))], axis=1).to_numpy(
        dtype=float
    )
    candidate_values = candidate.to_numpy(float)
    if not np.isfinite(candidate_values).all():
        return {
            "status": "REJECTED_INSUFFICIENT_EVALUATION_COVERAGE",
            "p_value": 1.0,
            "parent_baselines": parent_pooled,
            "fold_metrics": [],
        }
    redundancy = []
    for fold in evaluation.outer_folds:
        train = np.asarray(fold.train_indices, dtype=int)
        redundancy.append(_correlation_prune(candidate, base, train))
    if any(row["redundant"] for row in redundancy):
        return {
            "status": "REJECTED_TRAIN_FOLD_REDUNDANCY",
            "p_value": 1.0,
            "redundancy_by_fold": redundancy,
            "parent_baselines": parent_pooled,
            "fold_metrics": [],
        }
    candidate_outputs = []
    for outer_i, fold in enumerate(evaluation.outer_folds):
        train = np.asarray(fold.train_indices, dtype=int)
        valid = np.asarray(fold.evaluation_indices, dtype=int)
        alpha, inner_rmse = _select_alpha(matrix, y, evaluation.inner_folds[outer_i])
        estimator = _ridge_pipeline(alpha)
        estimator.fit(matrix[train], y[train])
        prediction = estimator.predict(matrix[valid])
        parent = parent_outputs[outer_i]
        candidate_outputs.append(
            {
                "fold": int(fold.fold),
                "train_indices": train,
                "evaluation_indices": valid,
                "actual": y[valid],
                "candidate": prediction,
                "parent_ridge": parent["parent_ridge"],
                "zero_return": parent["zero_return"],
                "historical_mean": parent["historical_mean"],
                "persistence": parent["persistence"],
                "feature_values": candidate.to_numpy(float)[valid],
                "alpha": float(alpha),
                "inner_rmse_by_alpha": inner_rmse,
            }
        )
    actual = np.concatenate([row["actual"] for row in candidate_outputs])
    predictions = {
        name: np.concatenate([row[name] for row in candidate_outputs])
        for name in ("candidate", *BASELINE_NAMES)
    }
    pooled_metrics = {
        name: _metrics(actual, value) for name, value in predictions.items()
    }
    strongest_baseline = min(
        (name for name in BASELINE_NAMES if name != "parent_ridge"),
        key=lambda name: pooled_metrics[name]["rmse"],
    )
    block = max(horizon, int(math.ceil(len(actual) ** (1 / 3))))
    comparisons: dict[str, Any] = {}
    for comparator_i, name in enumerate(BASELINE_NAMES):
        comparisons[name] = _bootstrap_improvement(
            actual,
            predictions["candidate"],
            predictions[name],
            [
                np.arange(
                    sum(len(x["actual"]) for x in candidate_outputs[:i]),
                    sum(len(x["actual"]) for x in candidate_outputs[: i + 1]),
                    dtype=int,
                )
                for i in range(len(candidate_outputs))
            ],
            block_length=block,
            seed=seed + 4000 + comparator_i,
            replicates=bootstrap_replicates,
        )
    primary_p = max(float(comparisons[name]["two_sided_p"]) for name in BASELINE_NAMES)
    gates = {
        "at_least_1pct_better_than_strongest_frozen_comparator": (
            pooled_metrics["candidate"]["rmse"]
            <= 0.99 * min(pooled_metrics[name]["rmse"] for name in BASELINE_NAMES)
        ),
        "at_least_1pct_better_than_parent_ridge": (
            pooled_metrics["candidate"]["rmse"]
            <= 0.99 * pooled_metrics["parent_ridge"]["rmse"]
        ),
        "positive_loss_improvement_in_at_least_2_of_3_folds": sum(
            float(
                np.mean(
                    (np.asarray(row["actual"]) - np.asarray(row["parent_ridge"])) ** 2
                )
                - np.mean(
                    (np.asarray(row["actual"]) - np.asarray(row["candidate"])) ** 2
                )
            )
            > 0
            for row in candidate_outputs
        )
        >= 2,
        "paired_block_interval_excludes_zero_vs_parent_and_best_baseline": (
            comparisons["parent_ridge"]["lower_95"] is not None
            and comparisons["parent_ridge"]["lower_95"] > 0
            and comparisons[strongest_baseline]["lower_95"] is not None
            and comparisons[strongest_baseline]["lower_95"] > 0
        ),
    }
    return {
        "status": "SCORED",
        "candidate_metrics": pooled_metrics["candidate"],
        "parent_baselines": parent_pooled,
        "pooled_metrics": pooled_metrics,
        "strongest_simple_baseline": strongest_baseline,
        "comparisons": comparisons,
        "raw_p_value": primary_p,
        "holm_family_pending": True,
        "fold_metrics": [
            {
                "fold": row["fold"],
                "n": int(len(row["actual"])),
                "candidate": _metrics(row["actual"], row["candidate"]),
                "parent_ridge": _metrics(row["actual"], row["parent_ridge"]),
                "selected_alpha": row["alpha"],
                "feature_coverage": float(np.isfinite(row["feature_values"]).mean()),
                "feature_ic": _ic_diagnostic(row["feature_values"], row["actual"]),
            }
            for row in candidate_outputs
        ],
        "redundancy_by_fold": redundancy,
        "candidate_gates": gates,
        "block_length": block,
    }


def _regime_refit(
    base: pd.DataFrame,
    y: np.ndarray,
    evaluation: Any,
    parent_outputs: Sequence[dict[str, Any]],
    *,
    horizon: int,
    seed: int,
    bootstrap_replicates: int,
) -> list[dict[str, Any]]:
    ratio = base["volatility_regime_ratio_20_60"].to_numpy(float)
    x = base.to_numpy(dtype=float)
    results: list[dict[str, Any]] = []
    for state in ("high_volatility", "other"):
        actual_parts, candidate_parts, parent_parts, segments = [], [], [], []
        fold_rows = []
        offset = 0
        reasons = []
        for outer_i, fold in enumerate(evaluation.outer_folds):
            train = np.asarray(fold.train_indices, dtype=int)
            valid = np.asarray(fold.evaluation_indices, dtype=int)
            train_ratio = ratio[train]
            finite_train = np.isfinite(train_ratio)
            if finite_train.sum() < 4:
                reasons.append("insufficient_finite_training_regime_values")
                continue
            threshold = float(np.quantile(train_ratio[finite_train], 0.75))
            train_state = np.isfinite(train_ratio) & (
                (train_ratio >= threshold)
                if state == "high_volatility"
                else (train_ratio < threshold)
            )
            valid_state = np.isfinite(ratio[valid]) & (
                (ratio[valid] >= threshold)
                if state == "high_volatility"
                else (ratio[valid] < threshold)
            )
            state_train = train[train_state]
            state_valid = valid[valid_state]
            if len(state_train) < 100 or len(state_valid) < 50:
                reasons.append("minimum_regime_sample_not_met")
                continue
            alpha = float(parent_outputs[outer_i]["alpha"])
            estimator = _ridge_pipeline(alpha)
            estimator.fit(x[state_train], y[state_train])
            state_prediction = estimator.predict(x[state_valid])
            parent_prediction = parent_outputs[outer_i]["parent_ridge"][valid_state]
            actual = y[state_valid]
            actual_parts.append(actual)
            candidate_parts.append(state_prediction)
            parent_parts.append(parent_prediction)
            segments.append(np.arange(offset, offset + len(actual), dtype=int))
            offset += len(actual)
            fold_rows.append(
                {
                    "fold": int(fold.fold),
                    "training_threshold_q75": threshold,
                    "training_state_rows": int(len(state_train)),
                    "evaluation_state_rows": int(len(state_valid)),
                    "state_ridge": _metrics(actual, state_prediction),
                    "parent_ridge": _metrics(actual, parent_prediction),
                    "alpha_frozen_from_parent": alpha,
                }
            )
        if not actual_parts:
            results.append(
                {
                    "horizon": horizon,
                    "state": state,
                    "status": "INCONCLUSIVE",
                    "reason": sorted(set(reasons)),
                    "raw_p_value": 1.0,
                    "fold_metrics": fold_rows,
                }
            )
            continue
        if reasons:
            results.append(
                {
                    "horizon": horizon,
                    "state": state,
                    "status": "INCONCLUSIVE",
                    "reason": sorted(set(reasons)),
                    "raw_p_value": 1.0,
                    "available_fold_metrics": fold_rows,
                    "available_rows": int(
                        sum(row["evaluation_state_rows"] for row in fold_rows)
                    ),
                }
            )
            continue
        actual = np.concatenate(actual_parts)
        candidate = np.concatenate(candidate_parts)
        parent = np.concatenate(parent_parts)
        block = max(horizon, int(math.ceil(len(actual) ** (1 / 3))))
        comparison = _bootstrap_improvement(
            actual,
            candidate,
            parent,
            segments,
            block_length=block,
            seed=seed + 8000 + (0 if state == "high_volatility" else 100),
            replicates=bootstrap_replicates,
        )
        results.append(
            {
                "horizon": horizon,
                "state": state,
                "status": "SCORED",
                "reason": [],
                "n": int(len(actual)),
                "state_ridge": _metrics(actual, candidate),
                "parent_ridge": _metrics(actual, parent),
                "incremental_rmse_improvement": float(
                    _metrics(actual, parent)["rmse"]
                    - _metrics(actual, candidate)["rmse"]
                ),
                "positive_improvement_folds": sum(
                    row["state_ridge"]["rmse"] < row["parent_ridge"]["rmse"]
                    for row in fold_rows
                ),
                "comparison": comparison,
                "raw_p_value": comparison["two_sided_p"],
                "fold_metrics": fold_rows,
                "classification": "ADAPTIVE_EXPLORATORY_DEVELOPMENT_ONLY",
            }
        )
    return results


def _allocate_run_dir(root: Path, now: datetime | None = None) -> Path:
    moment = (now or datetime.now(timezone.utc)).astimezone(ZoneInfo("Asia/Bangkok"))
    base = root / moment.strftime("%Y-%m-%d_%H-%M-%S_xauusd_phase11_exploratory")
    candidate, suffix = base, 1
    while candidate.exists():
        candidate = (
            root
            / f"{moment.strftime('%Y-%m-%d_%H-%M-%S')}_{suffix:02d}_xauusd_phase11_exploratory"
        )
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def _g1_candidates(engine: FeatureEvolution) -> list[str]:
    rationale = {
        "normalized_momentum": "Normalize directional return by trailing realized volatility; source: Phase11 H1 and docs/01_EDA_AND_STATISTICS.md W1-W3.",
        "robust_shock": "Compare the current return with prior-window median/MAD to reduce scale sensitivity without winsorizing labels; source: Compendium pp.13-18.",
    }
    attempts = [
        engine.mutate_normalized_momentum(
            generation=1,
            momentum_horizon=5,
            volatility_window=20,
            rationale=rationale["normalized_momentum"],
        ),
        engine.mutate_normalized_momentum(
            generation=1,
            momentum_horizon=10,
            volatility_window=40,
            rationale=rationale["normalized_momentum"],
        ),
        engine.mutate_normalized_momentum(
            generation=1,
            momentum_horizon=20,
            volatility_window=60,
            rationale=rationale["normalized_momentum"],
        ),
        engine.mutate_robust_shock(
            generation=1, window=20, rationale=rationale["robust_shock"]
        ),
        engine.mutate_robust_shock(
            generation=1, window=40, rationale=rationale["robust_shock"]
        ),
        engine.mutate_robust_shock(
            generation=1, window=60, rationale=rationale["robust_shock"]
        ),
    ]
    return [attempt.feature_id for attempt in attempts]


def _plots(
    run_dir: Path,
    candidate_rows: list[dict[str, Any]],
    regime_rows: list[dict[str, Any]],
) -> list[str]:
    plot_dir = run_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    scored = [row for row in candidate_rows if row.get("status") == "SCORED"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    for ax, horizon in zip(axes, HORIZONS):
        subset = [row for row in scored if row["horizon"] == horizon]
        names = [row["feature_id"] for row in subset]
        deltas = [
            row["result"]["candidate_metrics"]["rmse"]
            - row["result"]["parent_baselines"]["parent_ridge"]["rmse"]
            for row in subset
        ]
        ax.axhline(0, color="black", linewidth=0.8)
        ax.bar(
            range(len(names)),
            deltas,
            color=["#2a7f62" if value < 0 else "#b95c52" for value in deltas],
        )
        ax.set_title(f"h={horizon}")
        ax.set_ylabel("Candidate − parent RMSE")
        ax.set_xticks(
            range(len(names)),
            [name[:12] for name in names],
            rotation=65,
            ha="right",
            fontsize=7,
        )
    path = plot_dir / "candidate_rmse_delta.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    outputs.append(str(path.relative_to(run_dir)))

    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    states = [row for row in regime_rows if row.get("status") == "SCORED"]
    labels = [f"h{row['horizon']} {row['state']}" for row in states]
    deltas = [row["incremental_rmse_improvement"] for row in states]
    ax.axhline(0, color="black", linewidth=0.8)
    ax.bar(
        range(len(labels)),
        deltas,
        color=["#2a7f62" if value > 0 else "#b95c52" for value in deltas],
    )
    ax.set_ylabel("Regime Ridge RMSE improvement vs shared Ridge")
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    path = plot_dir / "conditional_regime_delta.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    outputs.append(str(path.relative_to(run_dir)))
    return outputs


def run_phase11(
    input_path: str | Path,
    output_root: str | Path,
    *,
    seed: int = 2718,
    bootstrap_replicates: int = BOOTSTRAP_REPLICATES,
    now: datetime | None = None,
) -> Path:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if bootstrap_replicates < 20:
        raise ValueError("bootstrap_replicates must be at least 20")
    source = Path(input_path).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    raw, frame, labels, closes, base_features, targets, _starts, ends = _prepare(source)
    input_hash = _sha256(source)
    expected_hash = "7d3963a521a8013ed2bce788638087fd6fa2a1d48042362ca84781963556695e"
    if input_hash != expected_hash:
        raise ValueError(
            "input SHA-256 differs from the frozen Phase 11 preregistration; amend before scoring"
        )
    classification, warning = _input_classification(source)
    eligible, evaluations = _folds(base_features, targets, labels, ends)

    engine = FeatureEvolution(
        seed=seed,
        horizons=HORIZONS,
        max_generations=3,
        max_candidates=MAX_CANDIDATES,
        max_interaction_families=2,
    )
    candidate_ids = _g1_candidates(engine)
    candidate_specs = [
        engine.archive[feature_id]
        for feature_id in candidate_ids
        if feature_id in engine.archive
    ]
    bars = pd.DataFrame(
        {"close": closes.to_numpy(float)}, index=pd.RangeIndex(len(closes))
    )
    run_dir = _allocate_run_dir(Path(output_root), now)
    try:
        protocol = {
            "schema_version": "1.0.0",
            "status": "FROZEN_BEFORE_SCORING",
            "classification": classification,
            "warning": warning,
            "input_sha256": input_hash,
            "seed": seed,
            "horizons": list(HORIZONS),
            "target": "log(close[t+h] / close[t])",
            "comparison_only_anchor_exclusive": FROZEN_DEVELOPMENT_CUTOFF,
            "fold_protocol": "Phase10 three expanding outer folds, two inner chronological folds per outer train, purged intersecting closed outcome intervals, fold-local transforms; observation labels are order proxies only.",
            "baselines": [
                "zero_return",
                "outer-training-target-mean",
                "h-scaled latest one-period log return",
                "14-feature parent Ridge",
            ],
            "models": "Ridge only; alpha selected on the same two inner folds from [0.1, 1.0, 10.0]; candidate matrix adds exactly one candidate column.",
            "candidate_definitions": [spec.to_dict() for spec in candidate_specs],
            "candidate_attempt_ledger": engine.ledger(),
            "candidate_budget": {
                "max_generations": 3,
                "max_new_definitions": 20,
                "this_run_generation_1": 6,
                "max_interaction_families": 2,
            },
            "train_fold_redundancy": "Reject candidate if abs(Pearson r) >= 0.95 to any base feature in any outer training fold; unavailable correlations are recorded.",
            "candidate_gates": "At least 1% lower pooled RMSE than every frozen baseline, positive outer-fold loss improvement in at least 2/3 folds, Holm-adjusted p<0.05, and block-bootstrap 95% interval excludes zero versus parent and strongest simple baseline.",
            "conditional_refit": "Within each outer fold, learn q75 of volatility_regime_ratio_20_60 from outer training rows only; fit separate state Ridge models using parent outer-fold alpha; compare high/other state predictions with shared parent Ridge on identical validation rows; min train 100/eval 50.",
            "multiple_testing": "One Holm family over up to 60 candidate-horizon tests and 6 volatility-state-horizon refit contrasts; unavailable tests use p=1.",
            "bootstrap": {
                "method": "paired circular moving-block bootstrap within each outer fold",
                "replicates": bootstrap_replicates,
                "block_length": "max(horizon, ceil(n_pooled_outer_eval ** (1/3)))",
            },
            "excluded_inputs": [
                "macro/COT",
                "OHLC range/volume",
                "cross-asset",
                "calendar/session features",
            ],
            "provenance": "UNVERIFIED_EXPLORATORY_REAL; known_at is ASSUMED after bar completion; no feed or decision-clock authentication.",
            "holdout_rule": "No protected holdout opened, unsealed, or scored; prior 504-row segment remains development-only.",
        }
        protocol_path = run_dir / "protocol.json"
        _write_json(protocol_path, protocol)
        protocol_path.chmod(0o444)
        protocol_hash = _sha256(protocol_path)

        # Candidate values are first materialized only after the exact
        # definitions and evaluation rules have been frozen on disk.
        candidate_frame = materialize_candidates(bars, candidate_specs)

        candidate_rows: list[dict[str, Any]] = []
        all_hypotheses: list[dict[str, Any]] = []
        parent_outputs: dict[int, list[dict[str, Any]]] = {}
        baseline_metrics: dict[str, Any] = {}
        for horizon in HORIZONS:
            ids = eligible[horizon]
            base = base_features.iloc[ids].reset_index(drop=True)
            y = targets[f"h{horizon}"].iloc[ids].to_numpy(float)
            evaluation = evaluations[horizon]
            parent_outputs[horizon], parent_pooled = _evaluate_parent(
                base, y, evaluation, horizon=horizon, seed=seed + horizon * 100
            )
            baseline_metrics[str(horizon)] = parent_pooled
            for candidate_order, feature_id in enumerate(candidate_ids):
                if feature_id not in candidate_frame:
                    result = {"status": "REJECTED_DEFINITION", "p_value": 1.0}
                else:
                    candidate = (
                        candidate_frame[feature_id].iloc[ids].reset_index(drop=True)
                    )
                    coverage = float(candidate.notna().mean())
                    if coverage < 1.0:
                        result = {
                            "status": "REJECTED_INSUFFICIENT_COVERAGE",
                            "coverage": coverage,
                            "p_value": 1.0,
                        }
                    else:
                        result = _evaluate_candidate(
                            base,
                            candidate.rename(feature_id),
                            y,
                            evaluation,
                            horizon=horizon,
                            seed=seed + horizon * 10000 + candidate_order * 100,
                            bootstrap_replicates=bootstrap_replicates,
                        )
                p = float(result.get("raw_p_value", result.get("p_value", 1.0)))
                hypothesis = {
                    "family_id": f"candidate:{feature_id}:h{horizon}",
                    "kind": "candidate_horizon",
                    "feature_id": feature_id,
                    "horizon": int(horizon),
                    "raw_p_value": p,
                    "status": result.get("status", "INCONCLUSIVE"),
                }
                all_hypotheses.append(hypothesis)
                candidate_rows.append(
                    {
                        "feature_id": feature_id,
                        "horizon": int(horizon),
                        "status": result.get("status", "INCONCLUSIVE"),
                        "coverage": result.get("coverage", 1.0),
                        "result": result,
                        "hypothesis_id": hypothesis["family_id"],
                    }
                )

        regime_rows: list[dict[str, Any]] = []
        for horizon in HORIZONS:
            ids = eligible[horizon]
            base = base_features.iloc[ids].reset_index(drop=True)
            y = targets[f"h{horizon}"].iloc[ids].to_numpy(float)
            rows = _regime_refit(
                base,
                y,
                evaluations[horizon],
                parent_outputs[horizon],
                horizon=horizon,
                seed=seed + horizon * 1000,
                bootstrap_replicates=bootstrap_replicates,
            )
            for row in rows:
                hypothesis = {
                    "family_id": f"regime_refit:{row['state']}:h{horizon}",
                    "kind": "regime_state_horizon",
                    "feature_id": "volatility_regime_ratio_20_60",
                    "horizon": int(horizon),
                    "state": row["state"],
                    "raw_p_value": float(row.get("raw_p_value", 1.0)),
                    "status": row.get("status", "INCONCLUSIVE"),
                }
                all_hypotheses.append(hypothesis)
                row["hypothesis_id"] = hypothesis["family_id"]
                regime_rows.append(row)
        adjusted = _holm([row["raw_p_value"] for row in all_hypotheses])
        for hypothesis, value in zip(all_hypotheses, adjusted):
            hypothesis["holm_adjusted_p"] = value
        adjust_by_id = {
            row["family_id"]: row["holm_adjusted_p"] for row in all_hypotheses
        }
        selected = []
        for row in candidate_rows:
            adjusted_p = adjust_by_id[row["hypothesis_id"]]
            result = row["result"]
            if result.get("status") == "SCORED":
                result["holm_adjusted_p"] = adjusted_p
                gates = result["candidate_gates"]
                gates["holm_adjusted_p_below_0_05"] = adjusted_p < 0.05
                decision = (
                    "EXPLORATORY_CANDIDATE" if all(gates.values()) else "INCONCLUSIVE"
                )
                result["decision"] = decision
                if decision == "EXPLORATORY_CANDIDATE":
                    selected.append(
                        {"feature_id": row["feature_id"], "horizon": row["horizon"]}
                    )
            else:
                result["holm_adjusted_p"] = adjusted_p
                result["decision"] = (
                    "REJECTED"
                    if row["status"].startswith("REJECTED")
                    else "INCONCLUSIVE"
                )
        for row in regime_rows:
            row["holm_adjusted_p"] = adjust_by_id[row["hypothesis_id"]]
            interval = row.get("comparison", {})
            improvement = row.get("incremental_rmse_improvement")
            parent_rmse = row.get("parent_ridge", {}).get("rmse")
            one_percent_gain = (
                improvement is not None
                and parent_rmse is not None
                and parent_rmse > 0
                and improvement >= 0.01 * parent_rmse
            )
            passed = (
                row.get("status") == "SCORED"
                and one_percent_gain
                and row.get("positive_improvement_folds", 0) >= 2
                and row["holm_adjusted_p"] < 0.05
                and interval.get("lower_95") is not None
                and interval["lower_95"] > 0
            )
            row["decision"] = (
                "EXPLORATORY_CONDITIONAL_EVIDENCE" if passed else "INCONCLUSIVE"
            )

        plots = _plots(run_dir, candidate_rows, regime_rows)
        for row in candidate_rows:
            result = row["result"]
            status = result.get("decision", "INCONCLUSIVE")
            card = {
                "schema_version": "1.0.0",
                "status": "ADAPTIVE_EXPLORATORY",
                "decision": status,
                "classification": classification,
                "warning": warning,
                "feature_id": row["feature_id"],
                "horizon": row["horizon"],
                "dataset_sha256": input_hash,
                "protocol_sha256": protocol_hash,
                "model": "Ridge" if result.get("status") == "SCORED" else None,
                "target_definition": "log(close[t+h] / close[t])",
                "fit_settings": "fold-local median imputation/scaling; alpha selected on inner chronological folds from [0.1, 1.0, 10.0]",
                "metrics": result.get("pooled_metrics"),
                "fold_metrics": result.get("fold_metrics", []),
                "candidate_gates": result.get("candidate_gates"),
                "holm_adjusted_p": result.get("holm_adjusted_p"),
                "limitations": [
                    "Development-only adaptive research; not independent confirmation.",
                    "Provider, bar completion, feature availability, revision history and license remain unauthenticated.",
                    "Overlapping forward labels reduce effective independent sample size.",
                    "Not validated and not for trading.",
                ],
            }
            _write_json(
                run_dir
                / f"models/candidates/{row['feature_id']}_h{row['horizon']}.json",
                card,
            )
        for row in regime_rows:
            card = {
                "schema_version": "1.0.0",
                "status": "ADAPTIVE_EXPLORATORY",
                "decision": row.get("decision", "INCONCLUSIVE"),
                "classification": classification,
                "warning": warning,
                "model": "state-specific Ridge",
                "horizon": row["horizon"],
                "state": row["state"],
                "dataset_sha256": input_hash,
                "protocol_sha256": protocol_hash,
                "metrics": row,
                "limitations": [
                    "State threshold learned within each outer training fold; no threshold was fit on evaluation labels.",
                    "Only volatility state was evaluated; provider availability is assumed and labels overlap.",
                    "Development-only, non-confirmatory, not for trading.",
                ],
            }
            _write_json(
                run_dir
                / f"models/conditional/regime_ridge_h{row['horizon']}_{row['state']}.json",
                card,
            )
        _write_json(
            run_dir / "features/candidate_diagnostics.json",
            {
                "classification": classification,
                "warning": warning,
                "diagnostics_by_candidate_horizon": [
                    {
                        "feature_id": row["feature_id"],
                        "horizon": row["horizon"],
                        "coverage": row.get("coverage"),
                        "fold_ic": [
                            fold.get("feature_ic")
                            for fold in row["result"].get("fold_metrics", [])
                        ],
                        "train_fold_redundancy": row["result"].get(
                            "redundancy_by_fold", []
                        ),
                    }
                    for row in candidate_rows
                ],
            },
        )
        _write_json(
            run_dir / "models/baseline_metrics.json",
            {
                "classification": classification,
                "warning": warning,
                "baseline_definitions": {
                    "zero_return": "predict 0 future log return",
                    "historical_mean": "outer training-fold mean target, recomputed per fold",
                    "persistence": "h times latest row-aligned log_return_1",
                    "parent_ridge": "14 Phase10 features; alpha selected within two inner chronological folds",
                },
                "by_horizon": baseline_metrics,
            },
        )
        _write_json(
            run_dir / "features/candidate_catalog.json",
            {
                "classification": classification,
                "warning": warning,
                "seeds": [spec.to_dict() for spec in engine.seeds.values()],
                "candidates": [spec.to_dict() for spec in candidate_specs],
                "candidate_attempt_ledger": engine.ledger(),
            },
        )
        _write_json(
            run_dir / "experiments/candidate_metrics.json",
            {
                "classification": classification,
                "warning": warning,
                "decision_statuses": [
                    "REJECTED",
                    "INCONCLUSIVE",
                    "EXPLORATORY_CANDIDATE",
                ],
                "candidate_horizon_results": candidate_rows,
            },
        )
        _write_json(
            run_dir / "experiments/regime_metrics.json",
            {
                "classification": classification,
                "warning": warning,
                "conditional_results": regime_rows,
            },
        )
        _write_json(
            run_dir / "experiments/multiplicity_ledger.json",
            {
                "method": "Holm step-down adjusted p-values; missing/invalid tests p=1",
                "family_size": len(all_hypotheses),
                "expected_maximum_family_size": 66,
                "hypotheses": all_hypotheses,
            },
        )
        _write_json(
            run_dir / "experiments/experiment_ledger.json",
            {
                "classification": classification,
                "warning": warning,
                "candidate_attempts": engine.ledger(),
                "candidate_horizon_trials": candidate_rows,
                "conditional_refit_trials": regime_rows,
            },
        )
        summary = {
            "schema_version": "1.0.0",
            "run_id": run_dir.name,
            "status": "ADAPTIVE_EXPLORATORY",
            "classification": classification,
            "warning": warning,
            "input": str(source),
            "input_sha256": input_hash,
            "asset": "XAUUSD",
            "input_rows": int(len(frame)),
            "seed": seed,
            "observation_label_semantics": "chronology/order proxies only; not authenticated clocks",
            "comparison_only_anchor_exclusive": FROZEN_DEVELOPMENT_CUTOFF,
            "eligible_rows_by_horizon": {
                str(h): int(len(eligible[h])) for h in HORIZONS
            },
            "candidate_definitions_attempted": len(engine.ledger()),
            "candidate_horizon_evaluations": len(candidate_rows),
            "candidate_status_counts": {
                status: sum(
                    row["result"].get("decision") == status for row in candidate_rows
                )
                for status in ("REJECTED", "INCONCLUSIVE", "EXPLORATORY_CANDIDATE")
            },
            "selected_features": [],
            "exploratory_candidate_horizon_pairs": selected,
            "conditional_refits": len(regime_rows),
            "holm_family_size": len(all_hypotheses),
            "protocol_sha256": protocol_hash,
            "plot_files": plots,
            "verified_training": False,
            "trading_ready": False,
        }
        _write_json(run_dir / "run_summary.json", summary)
        code_root = Path(__file__).resolve().parents[1]
        code_paths = [
            Path(__file__),
            code_root / "eda/feature_evolution.py",
            code_root / "eda/phase10_run.py",
            code_root / "eda/features/registry.py",
            code_root / "models/evaluation.py",
        ]
        code_hashes = {
            str(path.relative_to(code_root.parent)): _sha256(path)
            for path in code_paths
            if path.is_file()
        }
        artifacts = {}
        for path in sorted(
            item
            for item in run_dir.rglob("*")
            if item.is_file() and item.name != "manifest.json"
        ):
            artifacts[str(path.relative_to(run_dir))] = {
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
        manifest = {
            "schema_version": "1.0.0",
            "run_id": run_dir.name,
            "created_at_local": datetime.now(ZoneInfo("Asia/Bangkok")).isoformat(),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "classification": classification,
            "status": "ADAPTIVE_EXPLORATORY",
            "warning": warning,
            "input": {
                "path": str(source),
                "sha256": input_hash,
                "bytes": source.stat().st_size,
            },
            "protocol_sha256": protocol_hash,
            "code_sha256": code_hashes,
            "feature_registry_version": "1.4.0",
            "seed": seed,
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "artifacts": artifacts,
        }
        _write_json(run_dir / "manifest.json", manifest)
        return run_dir
    except Exception:
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-root", default="reports/figures")
    parser.add_argument("--seed", type=int, default=2718)
    parser.add_argument(
        "--bootstrap-replicates", type=int, default=BOOTSTRAP_REPLICATES
    )
    args = parser.parse_args(argv)
    run_dir = run_phase11(
        args.input,
        args.output_root,
        seed=args.seed,
        bootstrap_replicates=args.bootstrap_replicates,
    )
    print(
        json.dumps(
            {
                "event": "phase11_run_complete",
                "run_id": run_dir.name,
                "output_dir": str(run_dir),
                "classification": "UNVERIFIED_EXPLORATORY_REAL",
                "warning": WARNING,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
