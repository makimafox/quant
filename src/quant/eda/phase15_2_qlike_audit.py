"""Read-only independent audit of saved Phase 15.2 Ridge/EWMA forecasts.

The audit never refits a model or queries a warehouse. It consumes frozen
prediction artifacts and independently recalculates variance-scale QLIKE.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASELINE_RUN = Path(
    "reports/figures/2026-11-07_00-33-40_xauusd_phase15_1_daily_volatility"
)
RIDGE_RUN = Path("reports/figures/2026-11-07_01-08-42_xauusd_phase15_2_ridge_variance")
KEYS = ["horizon", "fold", "origin_date", "target_end_date"]
FLOOR = 1e-12
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 15152
FLOOR_GRID = (1e-15, 1e-12, 1e-9, 1e-6)


def qlike_row_losses(
    actual: Iterable[float], forecast: Iterable[float], floor: float = FLOOR
) -> np.ndarray:
    """Independent row QLIKE: log(max(f,floor)) + y/max(f,floor)."""
    y = np.asarray(actual, dtype=np.float64)
    f = np.asarray(forecast, dtype=np.float64)
    if y.ndim != 1 or f.shape != y.shape or y.size == 0:
        raise ValueError(
            "actual and forecast must be nonempty vectors with identical shapes"
        )
    if (
        not np.isfinite(y).all()
        or not np.isfinite(f).all()
        or np.any(y < 0)
        or np.any(f < 0)
    ):
        raise ValueError("actual variance and forecast must be finite and nonnegative")
    if not math.isfinite(floor) or floor <= 0:
        raise ValueError("floor must be finite and positive")
    safe = np.maximum(f, floor)
    return np.log(safe) + y / safe


def validate_prediction_alignment(
    ridge: pd.DataFrame, baseline: pd.DataFrame, *, atol: float = 1e-15
) -> pd.DataFrame:
    """Require exact full forecast keys and matching targets; return ordered pairs."""
    for label, frame in (("ridge", ridge), ("baseline", baseline)):
        missing = set(KEYS + ["actual_variance"]) - set(frame.columns)
        if missing:
            raise ValueError(
                f"{label} prediction frame missing columns: {sorted(missing)}"
            )
        if frame.duplicated(KEYS).any():
            raise ValueError(f"{label} predictions contain duplicate comparison keys")
    left = ridge.copy()
    right = baseline.copy()
    left["origin_date"] = left.origin_date.astype(str)
    left["target_end_date"] = left.target_end_date.astype(str)
    right["origin_date"] = right.origin_date.astype(str)
    right["target_end_date"] = right.target_end_date.astype(str)
    merged = left.merge(
        right,
        on=KEYS,
        how="outer",
        suffixes=("_ridge", "_baseline"),
        indicator=True,
        validate="one_to_one",
    )
    if not merged["_merge"].eq("both").all():
        unmatched = merged.loc[~merged["_merge"].eq("both"), KEYS + ["_merge"]].head(10)
        raise ValueError(
            f"Ridge/baseline comparison keys differ: {unmatched.to_dict('records')}"
        )
    target_delta = np.abs(
        merged.actual_variance_ridge.to_numpy(float)
        - merged.actual_variance_baseline.to_numpy(float)
    )
    if np.any(target_delta > atol):
        raise ValueError(
            f"actual target values differ; maximum absolute difference {target_delta.max():.17g}"
        )
    for column in ("training_rows",):
        ridge_name, baseline_name = f"{column}_ridge", f"{column}_baseline"
        if (
            ridge_name in merged
            and baseline_name in merged
            and not np.array_equal(
                merged[ridge_name].to_numpy(), merged[baseline_name].to_numpy()
            )
        ):
            raise ValueError(f"{column} differs between Ridge and baseline artifacts")
    merged["actual_variance"] = merged.actual_variance_ridge
    merged = merged.drop(
        columns=["_merge", "actual_variance_ridge", "actual_variance_baseline"]
    )
    # The Phase 15.2 row artifact carries copied Phase 15.1 forecasts as well;
    # use Phase 15.1's original columns as the benchmark reference.
    for column in (
        "ewma_daily_variance",
        "training_mean_variance",
        "training_median_variance",
        "last_daily_variance_persistence",
        "rolling_daily_variance",
        "garch11_training_bic_selected",
    ):
        baseline_column = f"{column}_baseline"
        if baseline_column in merged.columns:
            merged[column] = merged[baseline_column]
    return merged.sort_values(KEYS, kind="stable").reset_index(drop=True)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _verify_run(run: Path) -> dict:
    manifest_path = run / "manifest.json"
    manifest = _read_json(manifest_path)
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        raise ValueError(f"invalid or empty manifest in {run}")
    bad = []
    for name, expected in artifacts.items():
        path = run / name
        if (
            not path.is_file()
            or path.stat().st_size != expected.get("bytes")
            or _sha(path) != expected.get("sha256")
        ):
            bad.append(name)
    if bad:
        raise ValueError(f"manifest verification failed in {run}: {bad[:10]}")
    return {
        "manifest_sha256": _sha(manifest_path),
        "artifact_count": len(artifacts),
        "mismatches": [],
    }


def _bootstrap_foldwise(
    delta_by_fold: list[np.ndarray], horizon: int, block: int, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    fold_draws = []
    weights = []
    for values in delta_by_fold:
        n = len(values)
        blocks = int(math.ceil(n / block))
        draws = np.empty(BOOTSTRAP_REPLICATES, dtype=np.float64)
        batch_size = 500
        offsets = np.arange(block, dtype=np.int64)
        for first in range(0, BOOTSTRAP_REPLICATES, batch_size):
            count = min(batch_size, BOOTSTRAP_REPLICATES - first)
            starts = rng.integers(0, n, size=(count, blocks), endpoint=False)
            indices = ((starts[:, :, None] + offsets[None, None, :]) % n).reshape(
                count, -1
            )[:, :n]
            draws[first : first + count] = values[indices].mean(axis=1)
        fold_draws.append(draws)
        weights.append(n)
    return np.average(
        np.vstack(fold_draws), axis=0, weights=np.asarray(weights, dtype=float)
    )


def _comparison_metrics(frame: pd.DataFrame, horizon: int) -> tuple[dict, list[dict]]:
    subset = frame.loc[frame.horizon.eq(horizon)].sort_values(KEYS, kind="stable")
    y = subset.actual_variance.to_numpy(float)
    model_columns = {"ridge": "ridge_variance", "ewma": "ewma_daily_variance"}
    losses = {
        name: qlike_row_losses(y, subset[column].to_numpy(float))
        for name, column in model_columns.items()
    }
    delta = losses["ridge"] - losses["ewma"]
    fold_data = []
    for fold in sorted(subset.fold.unique()):
        mask = subset.fold.eq(fold).to_numpy()
        fold_data.append(
            {
                "fold": int(fold),
                "n": int(mask.sum()),
                "mean_delta": float(delta[mask].mean()),
                "median_delta": float(np.median(delta[mask])),
                "sd_delta": float(delta[mask].std(ddof=1)),
            }
        )
    stats = {
        "n": int(len(subset)),
        "mean_ridge_qlike": float(losses["ridge"].mean()),
        "mean_ewma_qlike": float(losses["ewma"].mean()),
        "mean_ridge_minus_ewma": float(delta.mean()),
        "median_ridge_minus_ewma": float(np.median(delta)),
        "sd_ridge_minus_ewma": float(delta.std(ddof=1)),
        "paired_standardized_effect_mean_over_sd": float(
            delta.mean() / delta.std(ddof=1)
        )
        if delta.std(ddof=1)
        else None,
        "fraction_rows_ridge_loss_greater": float(np.mean(delta > 0)),
        "folds": fold_data,
    }
    by_fold = [
        delta[subset.fold.eq(fold).to_numpy()] for fold in sorted(subset.fold.unique())
    ]
    cube_root_lengths = {int(math.ceil(f["n"] ** (1 / 3))) for f in fold_data}
    by_length = sorted(
        {
            horizon,
            *cube_root_lengths,
            *(max(horizon, value) for value in cube_root_lengths),
            min(min(f["n"] for f in fold_data), 2 * horizon),
        }
    )
    intervals = []
    for block in by_length:
        draws = _bootstrap_foldwise(
            by_fold, horizon, block, BOOTSTRAP_SEED + horizon * 100 + block
        )
        intervals.append(
            {
                "block_length": int(block),
                "ordinary_95_interval": [
                    float(np.quantile(draws, 0.025)),
                    float(np.quantile(draws, 0.975)),
                ],
                "bonferroni_simultaneous_95_interval_3_horizons": [
                    float(np.quantile(draws, 0.05 / 3 / 2)),
                    float(np.quantile(draws, 1 - 0.05 / 3 / 2)),
                ],
                "bootstrap_mean": float(draws.mean()),
            }
        )
    stats["bootstrap_intervals"] = intervals
    stats["bootstrap_replicates"] = BOOTSTRAP_REPLICATES
    stats["bootstrap_seed_base"] = BOOTSTRAP_SEED
    stats["sign_convention"] = (
        "Ridge QLIKE minus EWMA QLIKE; positive means Ridge is worse"
    )
    return stats, by_fold


def _floor_sensitivity(frame: pd.DataFrame) -> list[dict]:
    rows = []
    for horizon in (1, 5, 20):
        subset = frame.loc[frame.horizon.eq(horizon)]
        y = subset.actual_variance.to_numpy(float)
        ridge = subset.ridge_variance.to_numpy(float)
        ewma = subset.ewma_daily_variance.to_numpy(float)
        for floor in FLOOR_GRID:
            ridge_score = float(qlike_row_losses(y, ridge, floor).mean())
            ewma_score = float(qlike_row_losses(y, ewma, floor).mean())
            rows.append(
                {
                    "horizon": horizon,
                    "floor": floor,
                    "ridge_qlike": ridge_score,
                    "ewma_qlike": ewma_score,
                    "ridge_minus_ewma": ridge_score - ewma_score,
                }
            )
    return rows


def _audit_outer_folds(metrics: dict, panel_dates: list[str], cutoff: str) -> dict:
    dates = pd.DatetimeIndex(pd.to_datetime(panel_dates, utc=True))
    eligible_by_horizon = {}
    for horizon in (1, 5, 20):
        ends = pd.DatetimeIndex(
            pd.Series(dates, index=np.arange(len(dates))).shift(-horizon)
        )
        eligible_by_horizon[horizon] = np.flatnonzero(
            (dates < pd.Timestamp(cutoff))
            & (ends < pd.Timestamp(cutoff))
            & ~ends.isna()
        )
    result, all_passed = {}, True
    for horizon in (1, 5, 20):
        hresult = []
        eligible = eligible_by_horizon[horizon]
        saved = metrics[str(horizon)]["folds"]
        for fold in saved:
            tr_idx = np.asarray(fold["train_indices"], dtype=int)
            va_idx = np.asarray(fold["evaluation_indices"], dtype=int)
            purge_idx = np.asarray(fold["purged_indices"], dtype=int)
            emb_idx = np.asarray(fold["embargoed_indices"], dtype=int)
            if max(
                tr_idx.max(), va_idx.max(), purge_idx.max() if purge_idx.size else 0
            ) >= len(eligible):
                raise ValueError("saved fold index exceeds eligible origin array")
            train_rows, valid_rows, purged_rows = (
                eligible[tr_idx],
                eligible[va_idx],
                eligible[purge_idx],
            )
            # Closed row intervals are [origin, origin+h]. A chronological
            # expanding fold has no training/evaluation overlap iff no training
            # label endpoint reaches the first evaluation origin.
            no_overlap = bool(train_rows.max() + horizon < valid_rows.min())
            purge_intersects = bool(
                purged_rows.size and np.all(purged_rows + horizon >= valid_rows.min())
            )
            chronological = bool(
                train_rows.max() < valid_rows.min() and np.all(np.diff(valid_rows) > 0)
            )
            row = {
                "fold": int(fold["fold"]),
                "train_rows": int(len(tr_idx)),
                "validation_rows": int(len(va_idx)),
                "purged_train_rows": int(len(purge_idx)),
                "embargoed_rows": int(len(emb_idx)),
                "max_training_origin": dates[train_rows.max()].date().isoformat(),
                "first_validation_origin": dates[valid_rows.min()].date().isoformat(),
                "last_validation_origin": dates[valid_rows.max()].date().isoformat(),
                "max_training_label_end": dates[train_rows.max() + horizon]
                .date()
                .isoformat(),
                "no_training_label_overlap": no_overlap,
                "purged_intervals_reach_evaluation": purge_intersects,
                "strict_chronology": chronological,
                "no_extra_embargo": len(emb_idx) == 0,
            }
            row["passed"] = (
                no_overlap
                and purge_intersects
                and chronological
                and len(emb_idx) == 0
                and len(purge_idx) == horizon
            )
            all_passed &= row["passed"]
            hresult.append(row)
        result[str(horizon)] = hresult
    return {
        "method": "audit closed row-index outcome intervals from saved outer folds against the real feature-panel date order",
        "development_cutoff_exclusive_utc": cutoff,
        "horizons": result,
        "passed": all_passed,
    }


def _make_figures(run: Path, frame: pd.DataFrame, summaries: dict) -> list[str]:
    paths = []
    all_deltas = []
    for horizon in (1, 5, 20):
        subset = frame.loc[frame.horizon.eq(horizon)].copy()
        subset["ridge_loss"] = qlike_row_losses(
            subset.actual_variance, subset.ridge_variance
        )
        subset["ewma_loss"] = qlike_row_losses(
            subset.actual_variance, subset.ewma_daily_variance
        )
        subset["delta"] = subset.ridge_loss - subset.ewma_loss
        all_deltas.append(subset)
    delta_frame = pd.concat(all_deltas, ignore_index=True)
    fig, ax = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
    data = [
        delta_frame.loc[delta_frame.horizon.eq(h), "delta"].to_numpy()
        for h in (1, 5, 20)
    ]
    ax.boxplot(data, tick_labels=["h=1", "h=5", "h=20"], showfliers=False, whis=(5, 95))
    ax.axhline(0, color="#333333", linewidth=1)
    ax.set_yscale("symlog", linthresh=0.1)
    ax.set_ylabel("Per-origin QLIKE loss difference: Ridge − EWMA (symlog)")
    ax.set_title("Paired QLIKE differences; whiskers show 5th–95th percentiles")
    path = run / "paired_loss_distribution.png"
    fig.savefig(path, dpi=160, metadata={"Software": "quant QLIKE audit"})
    plt.close(fig)
    paths.append(path.name)

    fig, axes = plt.subplots(
        3, 1, figsize=(10, 8), constrained_layout=True, sharex=False
    )
    for ax, horizon, subset in zip(axes, (1, 5, 20), all_deltas):
        subset = subset.sort_values(["fold", "origin_date"], kind="stable")
        subset["cumulative_delta"] = subset.groupby("fold", sort=True).delta.cumsum()
        for fold, part in subset.groupby("fold", sort=True):
            ax.plot(
                np.arange(len(part)),
                part.cumulative_delta,
                label=f"fold {fold}",
                linewidth=1.2,
            )
        ax.axhline(0, color="#333333", linewidth=0.8)
        ax.set_title(f"h={horizon}")
        ax.set_ylabel("Cumulative Ridge − EWMA QLIKE")
        ax.legend(ncol=3, fontsize=8)
    axes[-1].set_xlabel("Validation origin within outer fold")
    path = run / "cumulative_loss_difference.png"
    fig.savefig(path, dpi=160, metadata={"Software": "quant QLIKE audit"})
    plt.close(fig)
    paths.append(path.name)

    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    colors = {1: "#3366A8", 5: "#D17724", 20: "#39885B"}
    labels, points, ordinary, adjusted, colors_list = [], [], [], [], []
    for horizon in (1, 5, 20):
        for item in summaries[str(horizon)]["bootstrap_intervals"]:
            labels.append(f"h={horizon}, L={item['block_length']}")
            points.append(item["bootstrap_mean"])
            ordinary.append(item["ordinary_95_interval"])
            adjusted.append(item["bonferroni_simultaneous_95_interval_3_horizons"])
            colors_list.append(colors[horizon])
    y = np.arange(len(labels))
    for i, color in enumerate(colors_list):
        ax.plot(
            [ordinary[i][0], ordinary[i][1]],
            [y[i], y[i]],
            color=color,
            linewidth=5,
            alpha=0.45,
        )
        ax.plot(
            [adjusted[i][0], adjusted[i][1]], [y[i], y[i]], color=color, linewidth=1.5
        )
        ax.scatter(points[i], y[i], color=color, s=22, zorder=3)
    ax.axvline(0, color="#333333", linewidth=1)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel(
        "Mean paired loss difference (Ridge − EWMA); positive means Ridge worse"
    )
    ax.set_title(
        "Fold-stratified block-bootstrap intervals: thin=Bonferroni simultaneous, thick=ordinary 95%"
    )
    path = run / "paired_loss_intervals.png"
    fig.savefig(path, dpi=160, metadata={"Software": "quant QLIKE audit"})
    plt.close(fig)
    paths.append(path.name)

    coverage = (
        frame.groupby(["horizon", "fold"], sort=True)
        .size()
        .rename("validation_rows")
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    positions = np.arange(3)
    width = 0.22
    for offset, fold in enumerate((1, 2, 3)):
        values = [
            int(
                coverage.loc[
                    (coverage.horizon.eq(h)) & (coverage.fold.eq(fold)),
                    "validation_rows",
                ].iloc[0]
            )
            for h in (1, 5, 20)
        ]
        ax.bar(
            positions + (offset - 1) * width, values, width=width, label=f"fold {fold}"
        )
    ax.set_xticks(positions, ["h=1", "h=5", "h=20"])
    ax.set_ylabel("Matched validation origins")
    ax.set_title("Matched outer-fold coverage by horizon")
    ax.legend()
    path = run / "fold_coverage.png"
    fig.savefig(path, dpi=160, metadata={"Software": "quant QLIKE audit"})
    plt.close(fig)
    paths.append(path.name)
    return paths


def run_audit(
    output_root: Path = Path("reports/figures"),
    baseline_run: Path = BASELINE_RUN,
    ridge_run: Path = RIDGE_RUN,
) -> Path:
    baseline_run, ridge_run = Path(baseline_run), Path(ridge_run)
    baseline_manifest = _verify_run(baseline_run)
    ridge_manifest = _verify_run(ridge_run)
    baseline_protocol = _read_json(baseline_run / "frozen_protocol.json")
    ridge_protocol = _read_json(ridge_run / "frozen_protocol.json")
    if baseline_protocol["input_sha256"] != ridge_protocol["input_sha256"]:
        raise ValueError("baseline and Ridge runs have different input snapshot hashes")
    if baseline_protocol["target"] != ridge_protocol["target"]:
        raise ValueError("baseline and Ridge runs declare different target definitions")
    if ridge_protocol.get("baseline_prediction_sha256") != _sha(
        baseline_run / "fold_predictions.csv"
    ):
        raise ValueError(
            "Ridge protocol does not reference the supplied baseline prediction file"
        )
    baseline = pd.read_csv(baseline_run / "fold_predictions.csv")
    ridge = pd.read_csv(ridge_run / "fold_predictions.csv")
    paired = validate_prediction_alignment(ridge, baseline)
    # Use the Ridge artifact's forecasts, and Phase15.1's EWMA; both are
    # matched by the full key and target above.
    if "ridge_variance" not in paired or "ewma_daily_variance" not in paired:
        raise ValueError("required Ridge/EWMA forecast columns are absent")
    if (
        not np.isfinite(paired.actual_variance.to_numpy(float)).all()
        or (paired.actual_variance < 0).any()
    ):
        raise ValueError("invalid target values in matched rows")
    for column in ("ridge_variance", "ewma_daily_variance"):
        values = paired[column].to_numpy(float)
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError(f"{column} must be finite and strictly positive")
    metrics_production = _read_json(ridge_run / "model_metrics.json")["horizons"]
    reference_vs_production = {
        "formula": "log(max(f,1e-12)) + y/max(f,1e-12); omitted outcome-only term cancels in paired comparisons",
        "target_units": "cumulative unannualized sum of squared close-to-close log returns",
        "input_snapshot_sha256": baseline_protocol["input_sha256"],
        "horizons": {},
    }
    paired_metrics, floor_rows, cumulative_rows, row_loss_rows = (
        {},
        _floor_sensitivity(paired),
        [],
        [],
    )
    for horizon in (1, 5, 20):
        subset = (
            paired.loc[paired.horizon.eq(horizon)]
            .sort_values(KEYS, kind="stable")
            .copy()
        )
        y = subset.actual_variance.to_numpy(float)
        prediction_columns = {
            "ridge": (subset.ridge_variance.to_numpy(float), "ridge_variance", "ridge"),
            "ewma": (
                subset.ewma_daily_variance.to_numpy(float),
                "ewma_daily_variance",
                "ewma_daily_variance",
            ),
        }
        reference_vs_production["horizons"][str(horizon)] = {}
        subset["ridge_qlike_loss_independent"] = qlike_row_losses(
            y, subset.ridge_variance
        )
        subset["ewma_qlike_loss_independent"] = qlike_row_losses(
            y, subset.ewma_daily_variance
        )
        subset["ridge_minus_ewma_qlike"] = (
            subset.ridge_qlike_loss_independent - subset.ewma_qlike_loss_independent
        )
        for name, (forecast, _, production_name) in prediction_columns.items():
            independent = float(qlike_row_losses(y, forecast).mean())
            production = float(
                metrics_production[str(horizon)]["pooled_metrics"][production_name][
                    "qlike"
                ]
            )
            diff = abs(independent - production)
            passed = bool(np.isclose(independent, production, rtol=1e-12, atol=1e-10))
            reference_vs_production["horizons"][str(horizon)][name] = {
                "independent_reference_qlike": independent,
                "saved_production_qlike": production,
                "absolute_difference": diff,
                "tolerance": {"rtol": 1e-12, "atol": 1e-10},
                "passed": passed,
            }
        # Compare every real model's per-fold production score to an independent row-loss mean.
        for fold in sorted(subset.fold.unique()):
            fold_mask = subset.fold.eq(fold)
            for model_name, column in [
                ("ridge", "ridge_variance"),
                ("ewma_daily_variance", "ewma_daily_variance"),
                ("training_mean_variance", "training_mean_variance"),
                ("training_median_variance", "training_median_variance"),
                ("last_daily_variance_persistence", "last_daily_variance_persistence"),
                ("rolling_daily_variance", "rolling_daily_variance"),
                ("garch11_training_bic_selected", "garch11_training_bic_selected"),
            ]:
                prod_key = "ridge" if model_name == "ridge" else model_name
                production = float(
                    metrics_production[str(horizon)]["outer_folds"][int(fold) - 1][
                        "metrics"
                    ][prod_key]["qlike"]
                )
                reference = float(
                    qlike_row_losses(
                        subset.loc[fold_mask, "actual_variance"],
                        subset.loc[fold_mask, column],
                    ).mean()
                )
                reference_vs_production["horizons"][str(horizon)].setdefault(
                    "per_fold", {}
                ).setdefault(str(int(fold)), {})[model_name] = {
                    "independent_reference_qlike": reference,
                    "saved_production_qlike": production,
                    "absolute_difference": abs(reference - production),
                    "passed": bool(
                        np.isclose(reference, production, rtol=1e-12, atol=1e-10)
                    ),
                }
            part = subset.loc[fold_mask]
            for _, row in part.iterrows():
                cumulative_rows.append(
                    {
                        "horizon": int(horizon),
                        "fold": int(fold),
                        "origin_date": row.origin_date,
                        "ridge_minus_ewma_qlike": float(row.ridge_minus_ewma_qlike),
                        "cumulative_within_fold": float(
                            part.loc[: row.name, "ridge_minus_ewma_qlike"].sum()
                        ),
                    }
                )
        paired_metrics[str(horizon)] = _comparison_metrics(subset, horizon)[0]
        delta_values = subset.ridge_minus_ewma_qlike.to_numpy(float)
        max_index = int(np.argmax(delta_values))
        min_index = int(np.argmin(delta_values))
        paired_metrics[str(horizon)]["largest_paired_differences"] = {
            "largest_ridge_worse": {
                "ridge_minus_ewma_qlike": float(delta_values[max_index]),
                "fold": int(subset.iloc[max_index].fold),
                "origin_date": str(subset.iloc[max_index].origin_date),
                "actual_variance": float(subset.iloc[max_index].actual_variance),
                "ridge_variance": float(subset.iloc[max_index].ridge_variance),
                "ewma_variance": float(subset.iloc[max_index].ewma_daily_variance),
            },
            "largest_ridge_better": {
                "ridge_minus_ewma_qlike": float(delta_values[min_index]),
                "fold": int(subset.iloc[min_index].fold),
                "origin_date": str(subset.iloc[min_index].origin_date),
            },
        }
        ridge_floor_count = int(
            np.count_nonzero(subset.ridge_variance.to_numpy(float) <= FLOOR)
        )
        ewma_floor_count = int(
            np.count_nonzero(subset.ewma_daily_variance.to_numpy(float) <= FLOOR)
        )
        upper = math.exp(10.0)
        ridge_ceiling_count = int(
            np.count_nonzero(
                np.isclose(
                    subset.ridge_variance.to_numpy(float), upper, rtol=1e-12, atol=0.0
                )
            )
        )
        paired_metrics[str(horizon)]["forecast_range_and_clipping"] = {
            "ridge_min": float(subset.ridge_variance.min()),
            "ridge_max": float(subset.ridge_variance.max()),
            "ewma_min": float(subset.ewma_daily_variance.min()),
            "ewma_max": float(subset.ewma_daily_variance.max()),
            "ridge_at_or_below_1e-12": ridge_floor_count,
            "ewma_at_or_below_1e-12": ewma_floor_count,
            "ridge_at_exp_10_ceiling": ridge_ceiling_count,
            "actual_zero_count": int(
                np.count_nonzero(subset.actual_variance.to_numpy(float) == 0.0)
            ),
        }
        for _, row in subset.iterrows():
            row_loss_rows.append(
                {
                    "horizon": horizon,
                    "fold": int(row.fold),
                    "origin_date": row.origin_date,
                    "target_end_date": row.target_end_date,
                    "actual_variance": float(row.actual_variance),
                    "ridge_variance": float(row.ridge_variance),
                    "ewma_variance": float(row.ewma_daily_variance),
                    "ridge_qlike_loss": float(row.ridge_qlike_loss_independent),
                    "ewma_qlike_loss": float(row.ewma_qlike_loss_independent),
                    "ridge_minus_ewma_qlike": float(row.ridge_minus_ewma_qlike),
                }
            )
    all_comparisons = [
        comparison
        for h in reference_vs_production["horizons"].values()
        for name, comparison in h.items()
        if name in {"ridge", "ewma"}
    ]
    all_fold_comparisons = [
        value
        for h in reference_vs_production["horizons"].values()
        for fold in h.get("per_fold", {}).values()
        for value in fold.values()
    ]
    reference_vs_production["passed"] = all(
        x["passed"] for x in all_comparisons + all_fold_comparisons
    )
    expected_forecast_keys = {
        "ridge",
        "training_mean_variance",
        "training_median_variance",
        "last_daily_variance_persistence",
        "rolling_daily_variance",
        "ewma_daily_variance",
        "garch11_training_bic_selected",
    }
    nonforecast_metric_keys = sorted(
        {
            key
            for horizon in metrics_production.values()
            for fold in horizon["outer_folds"]
            for key in fold["metrics"]
            if key not in expected_forecast_keys
        }
    )
    reference_vs_production["artifact_quality"] = {
        "unexpected_per_fold_metric_keys": nonforecast_metric_keys,
        "interpretation": (
            "The Phase 15.2 per-fold metrics contain a training_rows pseudo-model caused by metadata "
            "entering the forecast comprehension. It is excluded from independent forecast checks; "
            "pooled and actual model-specific scores are unaffected."
            if "training_rows" in nonforecast_metric_keys
            else "No unexpected per-fold metric keys."
        ),
    }
    keys = paired[KEYS].copy()
    if keys.duplicated().any():
        raise ValueError("duplicate paired keys after alignment")
    dates_panel = (
        pd.read_csv(BASELINE_RUN / "real_feature_panel.csv", usecols=["trade_date"])
        .trade_date.astype(str)
        .tolist()
    )
    date_position = {date: idx for idx, date in enumerate(dates_panel)}
    endpoint_mismatches = []
    for _, row in paired.iterrows():
        position = date_position.get(str(row.origin_date))
        if (
            position is None
            or position + int(row.horizon) >= len(dates_panel)
            or dates_panel[position + int(row.horizon)] != str(row.target_end_date)
        ):
            endpoint_mismatches.append(
                {
                    "horizon": int(row.horizon),
                    "origin_date": row.origin_date,
                    "target_end_date": row.target_end_date,
                }
            )
            if len(endpoint_mismatches) >= 10:
                break
    alignment = {
        "comparison_keys": KEYS,
        "row_count": int(len(paired)),
        "counts_by_horizon": {
            str(h): int((paired.horizon == h).sum()) for h in (1, 5, 20)
        },
        "unique_key_count": int(len(paired.drop_duplicates(KEYS))),
        "max_absolute_target_difference": float(
            np.max(
                np.abs(
                    ridge.actual_variance.to_numpy(float)
                    - baseline.actual_variance.to_numpy(float)
                )
            )
        )
        if len(ridge)
        else None,
        "target_end_horizon_row_step_mismatches": endpoint_mismatches,
        "passed": not endpoint_mismatches and len(paired) == 5322,
    }
    fold_audit = _audit_outer_folds(
        metrics_production,
        dates_panel,
        baseline_protocol["development_cutoff_exclusive_utc"],
    )
    out_root = Path(output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    # Timestamp is only in the directory name, not in deterministic result content.
    from datetime import datetime
    from zoneinfo import ZoneInfo

    stamp = datetime.now(ZoneInfo("Asia/Bangkok")).strftime("%Y-%m-%d_%H-%M-%S")
    run = out_root / f"{stamp}_xauusd_phase15_2_audit"
    suffix = 1
    while run.exists():
        run = out_root / f"{stamp}_{suffix:02d}_xauusd_phase15_2_audit"
        suffix += 1
    run.mkdir(parents=True)
    protocol = {
        "status": "FROZEN_BEFORE_PAIRED_RESULT_INSPECTION",
        "comparison_keys": KEYS,
        "target_tolerance": {"rtol": 0, "atol": 1e-15},
        "qlike": "log(max(f,1e-12)) + y/max(f,1e-12); outcome-only terms omitted",
        "qlike_metric_tolerance": {"rtol": 1e-12, "atol": 1e-10},
        "effect_sign": "Ridge loss minus EWMA loss; positive means Ridge is worse",
        "bootstrap": {
            "method": "fold-stratified circular moving-block bootstrap of paired loss difference",
            "replicates": BOOTSTRAP_REPLICATES,
            "seed": BOOTSTRAP_SEED,
            "block_length_rules": [
                "h",
                "ceil(n_fold^(1/3))",
                "max(h,ceil(n_fold^(1/3)))",
                "min(n_fold,2h)",
            ],
            "intervals": [
                "ordinary 95% percentile",
                "Bonferroni simultaneous 95% across 3 horizons",
            ],
        },
        "floor_sensitivity": list(FLOOR_GRID),
        "no_model_fit": True,
        "baseline_run": str(baseline_run),
        "ridge_run": str(ridge_run),
        "baseline_prediction_sha256": _sha(baseline_run / "fold_predictions.csv"),
        "ridge_prediction_sha256": _sha(ridge_run / "fold_predictions.csv"),
        "audit_code_sha256": _sha(Path(__file__)),
    }
    (run / "frozen_audit_protocol.json").write_text(
        json.dumps(protocol, sort_keys=True, indent=2) + "\n"
    )
    (run / "alignment_audit.json").write_text(
        json.dumps(alignment, sort_keys=True, indent=2) + "\n"
    )
    (run / "reference_vs_production.json").write_text(
        json.dumps(reference_vs_production, sort_keys=True, indent=2) + "\n"
    )
    (run / "paired_loss_metrics.json").write_text(
        json.dumps(paired_metrics, sort_keys=True, indent=2) + "\n"
    )
    (run / "fold_boundary_audit.json").write_text(
        json.dumps(fold_audit, sort_keys=True, indent=2) + "\n"
    )
    # Preserve exact source bytes recorded by the frozen model run before any
    # future defensive correction to its runner.
    source_map = {
        "phase15_2_real_ridge_source_as_scored.py": Path(
            "src/quant/eda/phase15_2_real_ridge.py"
        ),
        "phase15_1_real_baseline_source.py": Path(
            "src/quant/eda/phase15_1_real_baseline.py"
        ),
        "evaluation_source.py": Path("src/quant/models/evaluation.py"),
        "volatility_baseline_source.py": Path(
            "src/quant/models/volatility_baseline.py"
        ),
        "pipeline_source.py": Path("src/quant/eda/pipeline.py"),
    }
    expected_source_hashes = {
        **baseline_protocol.get("code_sha256", {}),
        **ridge_protocol.get("code_sha256", {}),
    }
    for target, source in source_map.items():
        source_hash = _sha(source)
        if expected_source_hashes.get(source.name) != source_hash:
            raise ValueError(
                f"source fingerprint no longer matches frozen experiment: {source}"
            )
        shutil.copyfile(source, run / target)
    pd.DataFrame(floor_rows).to_csv(
        run / "floor_sensitivity.csv", index=False, float_format="%.17g"
    )
    pd.DataFrame(row_loss_rows).to_csv(
        run / "row_loss_differences.csv", index=False, float_format="%.17g"
    )
    pd.DataFrame(cumulative_rows).to_csv(
        run / "cumulative_loss_differences.csv", index=False, float_format="%.17g"
    )
    coverage = (
        paired.groupby(["horizon", "fold"], sort=True)
        .agg(
            validation_rows=("origin_date", "size"),
            first_origin=("origin_date", "min"),
            last_origin=("origin_date", "max"),
            train_rows=("training_rows_ridge", "first"),
            purged_train_rows=("training_rows_ridge", "first"),
        )
        .reset_index()
    )
    # Ridge fold artifacts retain the training-row count; purged count is in
    # the saved model-metrics file and copied explicitly into this audit table.
    fold_metrics = _read_json(ridge_run / "model_metrics.json")["horizons"]
    purge_map = {
        (int(h), int(f["fold"])): int(f["purged_train_rows"])
        for h, hv in fold_metrics.items()
        for f in hv["outer_folds"]
    }
    coverage["purged_train_rows"] = [
        purge_map[(int(row.horizon), int(row.fold))] for row in coverage.itertuples()
    ]
    coverage.to_csv(run / "fold_coverage.csv", index=False)
    figure_paths = _make_figures(run, paired, paired_metrics)
    summary = {
        "classification": "UNVERIFIED_EXPLORATORY_REAL",
        "warning": "NOT VALIDATED / NOT FOR TRADING",
        "status": "SAVED_FORECAST_AUDIT_ONLY",
        "models_refit": False,
        "alignment_passed": alignment["passed"],
        "reference_vs_production_passed": reference_vs_production["passed"],
        "fold_boundary_audit_passed": fold_audit["passed"],
        "unexpected_per_fold_metric_keys": nonforecast_metric_keys,
        "source_input_sha256": baseline_protocol["input_sha256"],
        "matched_rows": len(paired),
        "counts_by_horizon": alignment["counts_by_horizon"],
        "baseline_manifest": baseline_manifest,
        "ridge_manifest": ridge_manifest,
        "figures": figure_paths,
        "limitations": [
            "adaptive development data",
            "point-in-time availability unverified",
            "no independent holdout",
            "overlapping h>1 targets",
            "model information sets differ: Ridge features stop at t-1 while baseline EWMA uses return through t",
        ],
    }
    (run / "run_summary.json").write_text(
        json.dumps(summary, sort_keys=True, indent=2) + "\n"
    )
    inventory = {}
    for path in sorted(run.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            inventory[path.relative_to(run).as_posix()] = {
                "bytes": path.stat().st_size,
                "sha256": _sha(path),
            }
    (run / "manifest.json").write_text(
        json.dumps({"artifacts": inventory}, sort_keys=True, indent=2) + "\n"
    )
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("reports/figures"))
    parser.add_argument("--baseline-run", type=Path, default=BASELINE_RUN)
    parser.add_argument("--ridge-run", type=Path, default=RIDGE_RUN)
    args = parser.parse_args()
    print(run_audit(args.output_root, args.baseline_run, args.ridge_run))


if __name__ == "__main__":
    main()
