"""Phase 15 Cycle 1: past-only future-risk-state probability experiment.

Date labels are row-order proxies, not authenticated market clocks. The runner
is development-only and never reads a protected holdout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
import platform
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from quant.eda.multisource_inventory import build_project_data_inventory
from quant.models.evaluation import FROZEN_DEVELOPMENT_CUTOFF, create_nested_evaluation


HORIZON = 5
WINDOW = 252
SEED = 2718
C_GRID = (0.1, 1.0, 10.0)
WARNING = "UNVERIFIED_EXPLORATORY_REAL / NOT VALIDATED / NOT FOR TRADING"
RUN_SUFFIX = "_phase15_risk_state"
MINIMUM_CLASS_COUNTS = {
    "outer_train_each_class": 25,
    "outer_eval_each_class": 25,
    "inner_train_each_class": 20,
    "pooled_inner_eval_each_class": 20,
}


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False, default=str) + "\n"
    ).encode()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_json_bytes(value))


def _allocate_run_dir(output_root: Path, now: datetime | None = None) -> Path:
    stamp = (
        (now or datetime.now(timezone.utc))
        .astimezone(timezone.utc)
        .strftime("%Y-%m-%d_%H-%M-%S")
    )
    base = output_root / f"{stamp}{RUN_SUFFIX}"
    path, suffix = base, 1
    while path.exists():
        path = output_root / f"{stamp}_{suffix:02d}{RUN_SUFFIX}"
        suffix += 1
    path.mkdir(parents=True, exist_ok=False)
    return path


def build_targets_and_features(
    dates: Sequence[object], close: Sequence[float]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DatetimeIndex]:
    """Build the exact frozen h=5 label, past threshold, and causal features."""
    labels = pd.DatetimeIndex(pd.to_datetime(list(dates), errors="raise"))
    if labels.tz is None:
        labels = labels.tz_localize("UTC")
    else:
        labels = labels.tz_convert("UTC")
    prices = pd.Series(np.asarray(close, dtype=float))
    if len(prices) != len(labels) or len(prices) < WINDOW + HORIZON + 30:
        raise ValueError("date/close lengths mismatch or insufficient observations")
    if not labels.is_monotonic_increasing or labels.has_duplicates:
        raise ValueError("date labels must be strictly increasing and unique")
    if not np.isfinite(prices.to_numpy()).all() or (prices <= 0).any():
        raise ValueError("close values must be finite and positive")

    returns = np.log(prices / prices.shift(1))
    rv5 = returns.pow(2).rolling(HORIZON, min_periods=HORIZON).sum().pow(0.5)
    rv20 = returns.pow(2).rolling(20, min_periods=20).sum().pow(0.5)
    # At origin t, use the previous 252 completed RV5 endpoints t-252..t-1.
    threshold = (
        rv5.rolling(WINDOW, min_periods=WINDOW)
        .apply(
            lambda values: float(np.quantile(values, 0.75, method="linear")), raw=True
        )
        .shift(1)
    )
    future_rv5 = (
        returns.pow(2)
        .rolling(HORIZON, min_periods=HORIZON)
        .sum()
        .shift(-HORIZON)
        .pow(0.5)
    )
    downside_num = (
        returns.where(returns < 0, 0.0).pow(2).rolling(20, min_periods=20).sum()
    )
    downside_den = returns.pow(2).rolling(20, min_periods=20).sum()
    features = pd.DataFrame(
        {
            "log_rv5": np.log(rv5),
            "log_rv20": np.log(rv20),
            "downside_share20": downside_num / downside_den.replace(0.0, np.nan),
            "rv5": rv5,
            "threshold_q75_past252": threshold,
        }
    )
    targets = pd.DataFrame(
        {
            "future_rv5": future_rv5,
            "risk_state": (future_rv5 > threshold)
            .where(future_rv5.notna() & threshold.notna())
            .astype("Int64"),
            "label_end": pd.Series(labels).shift(-HORIZON),
        }
    )
    return features, targets, labels


def eligible_rows(
    features: pd.DataFrame, targets: pd.DataFrame, labels: pd.DatetimeIndex
) -> np.ndarray:
    cutoff = pd.Timestamp(FROZEN_DEVELOPMENT_CUTOFF)
    label_end = pd.DatetimeIndex(targets["label_end"])
    valid = (
        features[["log_rv5", "log_rv20", "downside_share20"]]
        .notna()
        .all(axis=1)
        .to_numpy()
        & targets["risk_state"].notna().to_numpy()
        & (labels < cutoff)
        & (label_end < cutoff)
    )
    return np.flatnonzero(valid)


def class_counts(y: Sequence[int]) -> dict[str, int]:
    values = np.asarray(y, dtype=int)
    return {
        "positive": int(np.sum(values == 1)),
        "negative": int(np.sum(values == 0)),
        "n": int(len(values)),
    }


def validate_class_counts(evaluation: Any, y: np.ndarray) -> dict[str, Any]:
    """Fail closed on the frozen outer/inner class-occupancy minima."""
    details: dict[str, Any] = {"outer": [], "inner": [], "passed": True, "failures": []}
    for outer_no, fold in enumerate(evaluation.outer_folds):
        train, valid = (
            np.asarray(fold.train_indices),
            np.asarray(fold.evaluation_indices),
        )
        train_counts, eval_counts = class_counts(y[train]), class_counts(y[valid])
        outer_ok = (
            min(train_counts["positive"], train_counts["negative"]) >= 25
            and min(eval_counts["positive"], eval_counts["negative"]) >= 25
        )
        details["outer"].append(
            {
                "fold": outer_no + 1,
                "train": train_counts,
                "evaluation": eval_counts,
                "passed": outer_ok,
            }
        )
        if not outer_ok:
            details["failures"].append(f"outer fold {outer_no + 1} class minimum")
        inner_train_groups, inner_eval_groups = [], []
        pooled_eval: list[np.ndarray] = []
        for inner_fold in evaluation.inner_folds[outer_no]:
            i_train, i_valid = (
                np.asarray(inner_fold.train_indices),
                np.asarray(inner_fold.evaluation_indices),
            )
            tc, vc = class_counts(y[i_train]), class_counts(y[i_valid])
            inner_train_groups.append(tc)
            inner_eval_groups.append(vc)
            pooled_eval.append(y[i_valid])
            if min(tc["positive"], tc["negative"]) < 20:
                details["failures"].append(
                    f"outer {outer_no + 1} inner training class minimum"
                )
        pooled = (
            class_counts(np.concatenate(pooled_eval))
            if pooled_eval
            else class_counts([])
        )
        if min(pooled["positive"], pooled["negative"]) < 20:
            details["failures"].append(
                f"outer {outer_no + 1} pooled inner evaluation class minimum"
            )
        details["inner"].append(
            {
                "outer_fold": outer_no + 1,
                "training": inner_train_groups,
                "evaluation": inner_eval_groups,
                "pooled_evaluation": pooled,
            }
        )
    details["passed"] = not details["failures"]
    return details


def _metric_row(
    y: np.ndarray, p: np.ndarray, *, model: str, fold: str
) -> dict[str, Any]:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, dtype=int)
    counts = class_counts(y)
    return {
        "model": model,
        "fold": fold,
        "n": len(y),
        "positive": counts["positive"],
        "negative": counts["negative"],
        "prevalence": float(np.mean(y)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "pr_auc": float(average_precision_score(y, p)) if counts["positive"] else None,
        "roc_auc": float(roc_auc_score(y, p))
        if counts["positive"] and counts["negative"]
        else None,
        "confusion_at_0_5": {
            "true_positive": int(np.sum((p >= 0.5) & (y == 1))),
            "false_positive": int(np.sum((p >= 0.5) & (y == 0))),
            "true_negative": int(np.sum((p < 0.5) & (y == 0))),
            "false_negative": int(np.sum((p < 0.5) & (y == 1))),
        },
        "calibration": _calibration(y, p),
    }


def _calibration(y: np.ndarray, p: np.ndarray, bins: int = 10) -> dict[str, Any]:
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for i in range(bins):
        mask = (p >= edges[i]) & (
            (p < edges[i + 1]) if i < bins - 1 else (p <= edges[i + 1])
        )
        if mask.any():
            rows.append(
                {
                    "bin": i,
                    "n": int(mask.sum()),
                    "mean_probability": float(p[mask].mean()),
                    "observed_rate": float(y[mask].mean()),
                }
            )
    logits = np.log(p / (1 - p))

    def objective(beta: np.ndarray) -> float:
        z = beta[0] + beta[1] * logits
        return float(np.sum(np.logaddexp(0, z) - y * z))

    fit = (
        minimize(objective, np.array([0.0, 1.0]), method="BFGS")
        if len(np.unique(y)) == 2
        else None
    )
    calib = (
        {
            "intercept": float(fit.x[0]),
            "slope": float(fit.x[1]),
            "converged": bool(fit.success),
        }
        if fit is not None and np.isfinite(fit.x).all()
        else {"intercept": None, "slope": None, "converged": False}
    )
    return {"bins": rows, "intercept_slope_descriptive_only": calib}


def _logistic(
    x_train: np.ndarray, y_train: np.ndarray, x_eval: np.ndarray, c_value: float
) -> np.ndarray:
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=float(c_value), solver="lbfgs", max_iter=2000, random_state=SEED
        ),
    )
    model.fit(x_train, y_train)
    return model.predict_proba(x_eval)[:, 1]


def _tune_c(
    x: np.ndarray, y: np.ndarray, inner_folds: Sequence[Any]
) -> tuple[float, list[dict[str, Any]]]:
    records = []
    for c_value in C_GRID:
        actual, probs = [], []
        for fold in inner_folds:
            train, valid = (
                np.asarray(fold.train_indices),
                np.asarray(fold.evaluation_indices),
            )
            probs.append(_logistic(x[train], y[train], x[valid], c_value))
            actual.append(y[valid])
        score = float(brier_score_loss(np.concatenate(actual), np.concatenate(probs)))
        records.append({"C": c_value, "pooled_inner_brier": score})
    selected = min(records, key=lambda row: (row["pooled_inner_brier"], row["C"]))
    return float(selected["C"]), records


def _block_bootstrap(
    differences_by_fold: Sequence[np.ndarray], *, seed: int, replicates: int = 1000
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    boot = np.empty(replicates)
    for b in range(replicates):
        sampled = []
        for values in differences_by_fold:
            n = len(values)
            if not n:
                continue
            block = max(5, int(math.ceil(n ** (1 / 3))))
            pieces = []
            while sum(map(len, pieces)) < n:
                start = int(rng.integers(0, n))
                pieces.append(values[(start + np.arange(block)) % n])
            sampled.append(np.concatenate(pieces)[:n])
        boot[b] = np.concatenate(sampled).mean() if sampled else np.nan
    observed = float(np.concatenate(differences_by_fold).mean())
    lower, upper = np.quantile(boot, [0.025, 0.975])
    p = float(
        max(
            1 / (replicates + 1),
            min(1.0, 2 * min(np.mean(boot <= 0), np.mean(boot >= 0))),
        )
    )
    return {
        "mean_improvement": observed,
        "lower_95": float(lower),
        "upper_95": float(upper),
        "bootstrap_p_value": p,
        "replicates": replicates,
        "fold_bounded": True,
    }


def _holm(p_values: Sequence[float]) -> list[float]:
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p, kind="stable")
    adjusted = np.empty(len(p), dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()


def _freeze_protocol(run_dir: Path, protocol: dict[str, Any]) -> str:
    path = run_dir / "protocol.json"
    _write_json(path, protocol)
    digest = _sha256(path)
    path.chmod(0o444)
    (run_dir / "protocol.sha256").write_text(f"{digest}  protocol.json\n")
    if _sha256(path) != digest or json.loads(path.read_text()) != protocol:
        raise RuntimeError("frozen protocol checksum/readback verification failed")
    return digest


def _load_xau(
    repo_root: Path, input_path: Path | None = None
) -> tuple[pd.DataFrame, Path]:
    path = input_path or repo_root / "src/quant/data/raw/XAUUSD_raw.csv"
    raw = pd.read_csv(path)
    date_col = (
        "date" if "date" in raw else "trade_date" if "trade_date" in raw else None
    )
    required = {"symbol", "close", "source"}
    if date_col is None or not required.issubset(raw.columns):
        raise ValueError(
            "XAU raw input must include date/trade_date, symbol, close, source"
        )
    frame = raw.loc[
        raw.symbol.astype(str).eq("XAUUSD"), [date_col, "close", "source"]
    ].copy()
    frame[date_col] = pd.to_datetime(frame[date_col], errors="coerce")
    frame["close"] = pd.to_numeric(frame.close, errors="coerce")
    frame = frame.sort_values(date_col, kind="stable").reset_index(drop=True)
    if (
        frame.empty
        or frame[date_col].isna().any()
        or frame[date_col].duplicated().any()
    ):
        raise ValueError("XAU date labels must be valid and unique")
    if frame.source.isna().any() or frame.source.nunique() != 1:
        raise ValueError("XAU source label must be present and unique")
    # Exclude post-cutoff rows before constructing returns, rolling features,
    # or forward labels. Hashing still binds the full original source file.
    cutoff_label = pd.Timestamp(FROZEN_DEVELOPMENT_CUTOFF).tz_localize(None)
    frame = frame.loc[frame[date_col] < cutoff_label].reset_index(drop=True)
    return frame, path


def _protocol(
    seed: int,
    input_path: Path,
    input_hash: str,
    code_hashes: dict[str, str],
    eligibility: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "protocol_id": "phase15_cycle1_risk_state_v1",
        "classification": "UNVERIFIED_EXPLORATORY_REAL",
        "warning": WARNING,
        "seed": int(seed),
        "input": {"path": input_path.as_posix(), "sha256": input_hash},
        "code_sha256": code_hashes,
        "source_policy": "XAUUSD raw only; no VIX/macro/COT/network/holdout",
        "decision_time": "after origin close assumed complete; date labels are unverified chronology proxies",
        "exclusive_development_cutoff": FROZEN_DEVELOPMENT_CUTOFF,
        "target": {
            "family": "future_high_risk_state",
            "horizon": HORIZON,
            "rv5": "sqrt(sum(r[t-4]..r[t] squared))",
            "threshold": "q75 of RV5 endpoints t-252..t-1; numpy.quantile(method=linear); rolling past-only",
            "future_rv5": "sqrt(sum(r[t+1]..r[t+5] squared))",
            "label": "1[future_RV5_t > q_t]",
            "purge_interval": "closed [origin t, endpoint t+5]",
            "missingness": "preserve unavailable warmup/trailing rows",
        },
        "features": {
            "base": ["log_rv5", "log_rv20"],
            "new": [
                {
                    "id": "downside_share20",
                    "formula": "sum(r_i^2 for r_i<0, i=t-19..t) / sum(r_i^2, i=t-19..t)",
                }
            ],
            "fit": "complete rows; scaler fit inside training fold",
        },
        "models": {
            "baselines": [
                "outer-training prevalence",
                "risk-state persistence 1[RV5_t>q_t] clipped to [1e-6,1-1e-6]",
            ],
            "logistic": "base and downside augmented; C in [0.1,1,10] selected by pooled Brier over two inner chronological folds; smaller C wins ties",
            "configuration_count": 8,
        },
        "evaluation": {
            "method": "Phase10 create_nested_evaluation; 3 expanding outer / 2 inner folds; h=5 closed interval purge",
            "minimum_class_counts": MINIMUM_CLASS_COUNTS,
            "eligibility": eligibility,
            "primary_metric": "Brier",
            "secondary_metrics": ["log_loss", "PR-AUC", "ROC-AUC", "calibration"],
            "paired_comparisons": [
                "base_vs_majority",
                "base_vs_persistence",
                "augmented_vs_base",
                "augmented_vs_majority",
                "augmented_vs_persistence",
            ],
            "multiplicity": "Holm over five paired tests",
            "bootstrap": {
                "method": "paired circular moving-block bootstrap independently inside each outer evaluation fold",
                "replicates": 1000,
                "block_length_per_fold": "max(5, ceil(n_fold^(1/3)))",
                "circular_wrap": True,
                "pooling": "concatenate fold resamples weighted by evaluation row count",
                "interval": "percentile [2.5%,97.5%]",
                "two_sided_sign_p": "min(1, 2*min(P(delta<=0), P(delta>=0)))",
                "p_value_floor": "1/1001",
            },
            "negative_control": {
                "method": "permute outer-training labels only; reselect C by same inner pooled Brier; refit and score unchanged outer evaluation labels",
                "replicates_per_fold_per_recipe": 10,
                "seed": "run_seed + 10000*outer_fold + 100*recipe_id + replicate; recipe_id base=0, augmented=1; replicate starts at 1",
            },
        },
        "holdout": "No protected holdout read or scored; prior development data is adaptive.",
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }


def _feature_lineage() -> dict[str, Any]:
    return {
        "classification": "UNVERIFIED_EXPLORATORY_REAL",
        "features": [
            {
                "id": "log_rv5",
                "formula": "log(sqrt(sum(r[t-4:t]^2)))",
                "availability": "through origin t",
            },
            {
                "id": "log_rv20",
                "formula": "log(sqrt(sum(r[t-19:t]^2)))",
                "availability": "through origin t",
            },
            {
                "id": "downside_share20",
                "formula": "sum(negative r_i^2, t-19..t)/sum(r_i^2, t-19..t)",
                "availability": "through origin t",
                "hypothesis": "P15_H_XAU_DOWNSIDE_TO_FUTURE_RISK",
            },
        ],
        "transform_policy": "all fitted transforms are training-fold local",
    }


def _run_models(
    x_base: np.ndarray,
    x_aug: np.ndarray,
    y: np.ndarray,
    persistence: np.ndarray,
    evaluation: Any,
    *,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    fold_predictions: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {
        k: [] for k in ("majority", "persistence", "base", "augmented")
    }
    metric_rows: list[dict[str, Any]] = []
    selections = []
    negative_controls = []
    for fold_index, outer in enumerate(evaluation.outer_folds):
        train, valid = (
            np.asarray(outer.train_indices),
            np.asarray(outer.evaluation_indices),
        )
        inner_folds = evaluation.inner_folds[fold_index]
        prevalence = float(y[train].mean())
        predictions = {
            "majority": np.full(len(valid), prevalence),
            "persistence": np.clip(persistence[valid], 1e-6, 1 - 1e-6),
        }
        selected_by_recipe = {}
        for name, matrix in (("base", x_base), ("augmented", x_aug)):
            # Phase10's nested evaluation stores inner positions in the full eligible-row coordinate.
            c_value, tuning = _tune_c(matrix, y, inner_folds)
            predictions[name] = _logistic(
                matrix[train], y[train], matrix[valid], c_value
            )
            selected_by_recipe[name] = {
                "selected_C": c_value,
                "candidate_scores": tuning,
            }
        selections.append({"outer_fold": fold_index + 1, "models": selected_by_recipe})
        for model, probability in predictions.items():
            fold_predictions[model].append((y[valid], probability))
            metric_rows.append(
                _metric_row(
                    y[valid], probability, model=model, fold=f"outer_{fold_index + 1}"
                )
            )
        for rep in range(10):
            for recipe_id, (name, matrix) in enumerate(
                (("base", x_base), ("augmented", x_aug))
            ):
                shuffled = np.random.default_rng(
                    seed + 10000 * (fold_index + 1) + 100 * recipe_id + (rep + 1)
                ).permutation(y[train])
                # Retune on permuted outer-training labels; evaluation labels remain untouched.
                # _tune_c takes full-row labels, so substitute shuffled labels only at outer train rows.
                shuffled_full = y.copy()
                shuffled_full[train] = shuffled
                c_value, _ = _tune_c(matrix, shuffled_full, inner_folds)
                p = _logistic(matrix[train], shuffled, matrix[valid], c_value)
                negative_controls.append(
                    {
                        "fold": fold_index + 1,
                        "replicate": rep + 1,
                        "model": name,
                        "brier": float(brier_score_loss(y[valid], p)),
                        "note": "training labels shuffled; evaluation labels unchanged; sanity control only",
                    }
                )
    for model in fold_predictions:
        pooled_y = np.concatenate([x[0] for x in fold_predictions[model]])
        pooled_p = np.concatenate([x[1] for x in fold_predictions[model]])
        metric_rows.append(
            _metric_row(pooled_y, pooled_p, model=model, fold="pooled_outer")
        )

    pairs = [
        ("base_vs_majority", "base", "majority"),
        ("base_vs_persistence", "base", "persistence"),
        ("augmented_vs_base", "augmented", "base"),
        ("augmented_vs_majority", "augmented", "majority"),
        ("augmented_vs_persistence", "augmented", "persistence"),
    ]
    comparisons = []
    for pair_index, (name, candidate, reference) in enumerate(pairs):
        diffs = []
        fold_improvements = []
        for (actual, cand_p), (ref_actual, ref_p) in zip(
            fold_predictions[candidate], fold_predictions[reference]
        ):
            if not np.array_equal(actual, ref_actual):
                raise RuntimeError("paired model rows diverged")
            diff = (actual - ref_p) ** 2 - (actual - cand_p) ** 2
            diffs.append(diff)
            fold_improvements.append(float(np.mean(diff)))
        boot = _block_bootstrap(diffs, seed=seed + pair_index, replicates=1000)
        comparisons.append(
            {
                "comparison": name,
                "candidate": candidate,
                "reference": reference,
                **boot,
                "fold_improvements": fold_improvements,
            }
        )
    adjusted = _holm([row["bootstrap_p_value"] for row in comparisons])
    for row, p_adj in zip(comparisons, adjusted):
        row["holm_adjusted_p"] = p_adj
    return (
        metric_rows,
        comparisons,
        [{"model_selections": selections, "negative_controls": negative_controls}],
    )


def _plots(
    run_dir: Path, metrics: pd.DataFrame, comparisons: list[dict[str, Any]]
) -> list[str]:
    paths = []
    fig, ax = plt.subplots(figsize=(8, 4.5))
    pooled = metrics.loc[metrics.fold.eq("pooled_outer")]
    ax.bar(
        pooled.model, pooled.brier, color=["#888888", "#b07aa1", "#4e79a7", "#e15759"]
    )
    ax.set_ylabel("Brier score (lower is better)")
    ax.set_title("Phase 15 risk-state development diagnostics")
    fig.tight_layout()
    path = run_dir / "plots/brier_scores.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    paths.append(path.relative_to(run_dir).as_posix())
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.axvline(0, color="black", linewidth=1)
    ax.errorbar(
        [r["mean_improvement"] for r in comparisons],
        range(len(comparisons)),
        xerr=[
            [r["mean_improvement"] - r["lower_95"] for r in comparisons],
            [r["upper_95"] - r["mean_improvement"] for r in comparisons],
        ],
        fmt="o",
    )
    ax.set_yticks(range(len(comparisons)), [r["comparison"] for r in comparisons])
    ax.set_xlabel("Brier improvement (positive favors candidate)")
    ax.set_title("Paired fold-bounded bootstrap intervals")
    fig.tight_layout()
    path = run_dir / "plots/paired_brier.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    paths.append(path.relative_to(run_dir).as_posix())
    return paths


def run_phase15_risk_state(
    repo_root: Path,
    output_root: Path,
    *,
    seed: int = SEED,
    now: datetime | None = None,
    input_path: Path | None = None,
) -> Path:
    frame, source_path = _load_xau(repo_root, input_path)
    # The loader projects columns; explicitly recover the parsed date column by name.
    date_column = "date" if "date" in frame else "trade_date"
    features, targets, labels = build_targets_and_features(
        frame[date_column], frame.close
    )
    ids = eligible_rows(features, targets, labels)
    if len(ids) == 0:
        raise ValueError("no eligible rows before the frozen development cutoff")
    y = targets.risk_state.iloc[ids].astype(int).to_numpy()
    feature_matrix = features.iloc[ids].reset_index(drop=True)
    endpoint = pd.DatetimeIndex(targets.label_end.iloc[ids])
    decisions = labels[ids]
    evaluation = create_nested_evaluation(
        decisions,
        decisions,
        endpoint,
        horizon=HORIZON,
        development_cutoff=FROZEN_DEVELOPMENT_CUTOFF,
    )
    counts = validate_class_counts(evaluation, y)
    project_inventory = build_project_data_inventory(repo_root)
    capability = {
        "classification": "UNVERIFIED_EXPLORATORY_REAL",
        "source": str(source_path),
        "source_label": str(frame.source.iloc[0]),
        "rows": int(len(frame)),
        "eligible_origins": int(len(ids)),
        "first_eligible": decisions[0].isoformat(),
        "last_eligible": decisions[-1].isoformat(),
        "class_counts": class_counts(y),
        "fold_class_counts": counts,
        "timestamp_status": "date-only chronology proxy; clocks unverified",
        "local_source_inventory": project_inventory.get("primary_source_datasets", []),
        "source_exclusion_reason": "Only XAUUSD is used because this frozen hypothesis concerns gold downside asymmetry; other local feeds have no authenticated historical availability/vintages or are outside the frozen protocol.",
        "non_source_artifacts": project_inventory.get("non_source_data_artifacts", []),
        "derived_tables": project_inventory.get(
            "derived_observation_level_eda_tables", []
        ),
    }
    run_dir = _allocate_run_dir(output_root, now)
    input_hash = _sha256(source_path)
    module_path = Path(__file__).resolve()
    evaluation_path = Path(__file__).resolve().parents[1] / "models/evaluation.py"
    code_hashes = {
        module_path.name: _sha256(module_path),
        evaluation_path.name: _sha256(evaluation_path),
    }
    protocol = _protocol(seed, source_path, input_hash, code_hashes, counts)
    protocol_hash = _freeze_protocol(run_dir, protocol)

    # Persist diagnostics before any candidate-model fit; class failures stop here.
    _write_json(run_dir / "data_capability.json", capability)
    _write_json(
        run_dir / "target_diagnostics.json",
        {
            "target": protocol["target"],
            "eligible_rows": int(len(ids)),
            "class_counts": class_counts(y),
            "threshold": {
                "window": WINDOW,
                "quantile": 0.75,
                "past_only_shift_rows": 1,
                "first_nonmissing_index": int(
                    features.threshold_q75_past252.first_valid_index() or 0
                ),
            },
            "label_endpoint": "observation t+5",
            "missing_rows_preserved": True,
        },
    )
    _write_json(run_dir / "feature_lineage.json", _feature_lineage())
    if not counts["passed"]:
        summary = {
            "decision": "BLOCKED_RESOURCE_OR_DEPENDENCY",
            "reason": "frozen class-count minimum failed",
            "classification": "UNVERIFIED_EXPLORATORY_REAL",
            "protocol_sha256": protocol_hash,
            "scored_configurations": 0,
            "limitations": ["no model was fit"],
        }
        _write_json(run_dir / "run_summary.json", summary)
        _write_json(
            run_dir / "experiment_ledger.json",
            {"status": "blocked", "fold_class_counts": counts, "trials": []},
        )
        _write_manifest(run_dir)
        return run_dir

    x_base = feature_matrix[["log_rv5", "log_rv20"]].to_numpy(float)
    x_aug = feature_matrix[["log_rv5", "log_rv20", "downside_share20"]].to_numpy(float)
    persistence = (
        feature_matrix.rv5.to_numpy(float)
        > feature_matrix.threshold_q75_past252.to_numpy(float)
    ).astype(float)
    metric_rows, comparisons, extra = _run_models(
        x_base, x_aug, y, persistence, evaluation, seed=seed
    )
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(run_dir / "model_metrics.csv", index=False)
    _write_json(run_dir / "paired_comparisons.json", {"comparisons": comparisons})
    _write_json(run_dir / "fold_metrics.json", {"rows": metric_rows})
    _write_json(
        run_dir / "calibration.json",
        {row["model"] + ":" + row["fold"]: row["calibration"] for row in metric_rows},
    )
    _write_json(run_dir / "negative_controls.json", extra[0]["negative_controls"])
    _write_json(run_dir / "parameter_selection.json", extra[0]["model_selections"])
    plots = _plots(run_dir, metrics, comparisons)
    _augmented = next(
        row for row in comparisons if row["comparison"] == "augmented_vs_base"
    )
    gates = [row for row in comparisons if row["candidate"] == "augmented"]
    passed = all(
        row["mean_improvement"]
        >= 0.01
        * metrics.loc[
            (metrics.model == row["reference"]) & (metrics.fold == "pooled_outer"),
            "brier",
        ].iloc[0]
        and row["lower_95"] > 0
        and row["holm_adjusted_p"] < 0.05
        and sum(value > 0 for value in row["fold_improvements"]) >= 2
        for row in gates
    )
    summary = {
        "decision": "RESEARCH_HYPOTHESIS_SUPPORTED_EXPLORATORY"
        if passed
        else "RESEARCH_PAUSED_NO_NEW_INFORMATION",
        "classification": "UNVERIFIED_EXPLORATORY_REAL",
        "warning": WARNING,
        "hypothesis_id": "P15_H_XAU_DOWNSIDE_TO_FUTURE_RISK",
        "protocol_sha256": protocol_hash,
        "scored_configurations": 8,
        "eligible_rows": int(len(ids)),
        "fold_count": 3,
        "selected_features": ["downside_share20"] if passed else [],
        "plots": plots,
        "limitations": [
            "adaptive development data",
            "unverified source clocks and availability",
            "no protected holdout opened or scored",
            "not validated / not for trading",
        ],
    }
    _write_json(run_dir / "run_summary.json", summary)
    ledger = {
        "hypothesis_id": "P15_H_XAU_DOWNSIDE_TO_FUTURE_RISK",
        "target_family_count": 1,
        "new_feature_definitions": 1,
        "model_configurations": 8,
        "comparisons": comparisons,
        "model_selection": extra[0]["model_selections"],
        "negative_controls": "negative_controls.json",
        "decision": summary["decision"],
    }
    _write_json(run_dir / "experiment_ledger.json", ledger)
    _write_manifest(run_dir)
    return run_dir


def _write_manifest(run_dir: Path) -> None:
    files = []
    for path in sorted(
        p for p in run_dir.rglob("*") if p.is_file() and p.name != "manifest.json"
    ):
        files.append(
            {
                "path": path.relative_to(run_dir).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
        )
    _write_json(
        run_dir / "manifest.json",
        {
            "schema_version": "1.0.0",
            "run_id": run_dir.name,
            "classification": "UNVERIFIED_EXPLORATORY_REAL",
            "files": files,
        },
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output-root", type=Path, default=None)
    args = parser.parse_args(argv)
    output = args.output_root or args.repo_root / "reports/figures"
    run_dir = run_phase15_risk_state(args.repo_root, output, seed=args.seed)
    print(run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
