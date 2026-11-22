"""Bounded Ridge comparison for the Phase 15.1 real-data variance benchmark.

Uses the same warehouse snapshot, targets, development cutoff, and purged
chronological folds as Phase 15.1. The fixed input is the existing 12-feature
lagged OHLC panel; this is a model-family comparison, not a new feature search.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from quant.eda.phase15_1_real_baseline import (
    BOOTSTRAP_REPLICATES,
    SOURCE_BASIS,
    _engineer_real_features,
    _load_xau_from_warehouse,
    _sha256,
    _write_json,
)
from quant.eda.target_research import build_targets
from quant.models.evaluation import (
    FROZEN_DEVELOPMENT_CUTOFF,
    create_nested_evaluation,
    fold_as_dict,
)
from quant.models.volatility_baseline import score_variance_forecasts


BASELINE_RUN = Path(
    "reports/figures/2026-11-07_00-33-40_xauusd_phase15_1_daily_volatility"
)
ALPHAS = (0.1, 1.0, 10.0)
FEATURE_FLOOR = 1e-12


def _json(path: Path) -> dict:
    return json.loads(path.read_text())


def _model(alpha: float):
    return make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=alpha)
    )


def _qlike(actual: np.ndarray, pred: np.ndarray) -> float:
    safe = np.maximum(pred, FEATURE_FLOOR)
    return float(np.mean(np.log(safe) + actual / safe))


def _select_alpha(
    x: np.ndarray, y: np.ndarray, folds: tuple
) -> tuple[float, list[dict]]:
    rows = []
    for alpha in ALPHAS:
        losses = []
        fold_values = []
        for fold in folds:
            tr, va = np.asarray(fold.train_indices), np.asarray(fold.evaluation_indices)
            log_y = np.log(np.maximum(y, FEATURE_FLOOR))
            raw = _model(alpha).fit(x[tr], log_y[tr]).predict(x[va])
            prediction = np.exp(np.clip(raw, np.log(FEATURE_FLOOR), 10.0))
            loss = _qlike(y[va], prediction)
            losses.append((loss, len(va)))
            fold_values.append(
                {"fold": int(fold.fold), "rows": int(len(va)), "qlike": loss}
            )
        weighted = float(
            np.average([a for a, _ in losses], weights=[b for _, b in losses])
        )
        rows.append(
            {"alpha": alpha, "weighted_inner_qlike": weighted, "folds": fold_values}
        )
    chosen = min(rows, key=lambda item: (item["weighted_inner_qlike"], item["alpha"]))
    return float(chosen["alpha"]), rows


def _paired_bootstrap(
    actual: np.ndarray,
    candidate: np.ndarray,
    reference: np.ndarray,
    folds: list[tuple[int, int]],
    horizon: int,
    seed: int,
) -> dict:
    """Fold-stratified paired circular moving-block interval for QLIKE advantage."""
    rng = np.random.default_rng(seed)
    per_fold = []
    for start, stop in folds:
        y, p, q = actual[start:stop], candidate[start:stop], reference[start:stop]
        advantage = (
            np.log(np.maximum(q, FEATURE_FLOOR)) + y / np.maximum(q, FEATURE_FLOOR)
        ) - (np.log(np.maximum(p, FEATURE_FLOOR)) + y / np.maximum(p, FEATURE_FLOOR))
        block = max(horizon, int(np.ceil(len(y) ** (1 / 3))))
        blocks = int(np.ceil(len(y) / block))
        draws = np.empty(BOOTSTRAP_REPLICATES)
        for rep in range(BOOTSTRAP_REPLICATES):
            starts = rng.integers(0, len(y), size=blocks)
            ids = np.concatenate([(s + np.arange(block)) % len(y) for s in starts])[
                : len(y)
            ]
            draws[rep] = advantage[ids].mean()
        per_fold.append((draws, len(y), block, float(advantage.mean())))
    pooled = np.average(
        np.vstack([x[0] for x in per_fold]),
        axis=0,
        weights=np.asarray([x[1] for x in per_fold], dtype=float),
    )
    return {
        "definition": "reference QLIKE minus Ridge QLIKE; positive favors Ridge",
        "mean_advantage": float(
            np.average([x[3] for x in per_fold], weights=[x[1] for x in per_fold])
        ),
        "fold_stratified_interval_95pct": [
            float(np.quantile(pooled, 0.025)),
            float(np.quantile(pooled, 0.975)),
        ],
        "replicates_per_fold": BOOTSTRAP_REPLICATES,
        "block_lengths": [int(x[2]) for x in per_fold],
        "interpretation": "descriptive, unadjusted, development-only interval; not a selection or confirmation gate",
    }


def _evaluate(
    gold: pd.DataFrame, features: pd.DataFrame, baseline_predictions: pd.DataFrame
) -> tuple[dict, pd.DataFrame, dict]:
    dates = pd.DatetimeIndex(pd.to_datetime(gold.trade_date, utc=True))
    close = pd.Series(gold.close.to_numpy(dtype=float), index=dates)
    feature_names = list(features.columns[1:])
    x_all = features[feature_names].to_numpy(dtype=float)
    all_predictions, summaries, fold_specs = [], {}, {}
    for horizon in (1, 5, 20):
        target = np.square(
            build_targets(close, (horizon,))[
                f"forward_realized_volatility_h{horizon}"
            ].to_numpy(dtype=float)
        )
        ends = pd.DatetimeIndex(
            pd.Series(dates, index=np.arange(len(dates))).shift(-horizon)
        )
        eligible = np.flatnonzero(
            (dates < pd.Timestamp(FROZEN_DEVELOPMENT_CUTOFF))
            & (ends < pd.Timestamp(FROZEN_DEVELOPMENT_CUTOFF))
            & np.isfinite(target)
        )
        nested = create_nested_evaluation(
            dates[eligible],
            dates[eligible],
            ends[eligible],
            horizon=horizon,
            development_cutoff=FROZEN_DEVELOPMENT_CUTOFF,
        )
        base = baseline_predictions.loc[baseline_predictions.horizon.eq(horizon)].copy()
        base["origin_date"] = pd.to_datetime(base.origin_date).dt.strftime("%Y-%m-%d")
        base["target_end_date"] = pd.to_datetime(base.target_end_date).dt.strftime(
            "%Y-%m-%d"
        )
        fold_metrics, fold_ranges, chosen_parameters = [], [], []
        cursor = 0
        for outer_idx, fold in enumerate(nested.outer_folds):
            tr, va = (
                np.asarray(fold.train_indices, dtype=int),
                np.asarray(fold.evaluation_indices, dtype=int),
            )
            alpha, inner_scores = _select_alpha(
                x_all[eligible], target[eligible], nested.inner_folds[outer_idx]
            )
            log_target = np.log(np.maximum(target[eligible], FEATURE_FLOOR))
            model = _model(alpha).fit(x_all[eligible[tr]], log_target[tr])
            pred = np.exp(
                np.clip(model.predict(x_all[eligible[va]]), np.log(FEATURE_FLOOR), 10.0)
            )
            origins = eligible[va]
            dates_out = [dates[i].date().isoformat() for i in origins]
            end_dates_out = [dates[i + horizon].date().isoformat() for i in origins]
            if len(dates_out) != len(set(dates_out)):
                raise ValueError("duplicate validation origin dates")
            requested_keys = pd.DataFrame(
                {
                    "horizon": horizon,
                    "fold": int(fold.fold),
                    "origin_date": dates_out,
                    "target_end_date": end_dates_out,
                }
            )
            keys = ["horizon", "fold", "origin_date", "target_end_date"]
            if requested_keys.duplicated(keys).any():
                raise ValueError("duplicate Ridge prediction keys")
            matched = requested_keys.merge(
                base, on=keys, how="left", validate="one_to_one", indicator=True
            )
            if not matched["_merge"].eq("both").all():
                raise ValueError(
                    f"baseline full prediction keys do not match Ridge horizon {horizon} fold {fold.fold}"
                )
            matched = matched.drop(columns="_merge")
            actual = target[origins]
            target_delta = np.abs(
                matched.actual_variance.to_numpy(dtype=float) - actual
            )
            if np.any(target_delta > 1e-15):
                raise ValueError(
                    f"baseline target mismatch; max absolute difference {target_delta.max():.17g}"
                )
            row_frame = pd.DataFrame(
                {
                    "horizon": horizon,
                    "fold": int(fold.fold),
                    "origin_date": dates_out,
                    "target_end_date": end_dates_out,
                    "actual_variance": actual,
                    "ridge_variance": pred,
                    "selected_alpha": alpha,
                }
            )
            for column in [
                c
                for c in matched.columns
                if c not in row_frame.columns
                and c not in {"origin_date", "horizon", "fold"}
            ]:
                row_frame[column] = matched[column].to_numpy()
            all_predictions.append(row_frame)
            fold_ranges.append((cursor, cursor + len(actual)))
            cursor += len(actual)
            forecasts = {
                name: row_frame[name].to_numpy(dtype=float)
                for name in row_frame.columns
                if name
                not in {
                    "horizon",
                    "fold",
                    "origin_date",
                    "target_end_date",
                    "actual_variance",
                    "ridge_variance",
                    "selected_alpha",
                    "training_rows",
                }
            }
            forecasts["ridge"] = pred
            metrics = score_variance_forecasts(actual, forecasts)
            fold_metrics.append(
                {
                    "fold": int(fold.fold),
                    "train_rows": len(tr),
                    "validation_rows": len(va),
                    "purged_train_rows": len(fold.purged_indices),
                    "selected_alpha": alpha,
                    "inner_alpha_scores": inner_scores,
                    "metrics": metrics,
                }
            )
            chosen_parameters.append(alpha)
        horizon_frame = pd.concat(
            [f for f in all_predictions if f.horizon.iloc[0] == horizon],
            ignore_index=True,
        )
        actual_pooled = horizon_frame.actual_variance.to_numpy(dtype=float)
        model_forecasts = {
            name: horizon_frame[name].to_numpy(dtype=float)
            for name in [
                "ridge",
                "training_mean_variance",
                "training_median_variance",
                "last_daily_variance_persistence",
                "rolling_daily_variance",
                "ewma_daily_variance",
                "garch11_training_bic_selected",
            ]
            if name in horizon_frame
        }
        model_forecasts["ridge"] = horizon_frame.ridge_variance.to_numpy(dtype=float)
        pooled = score_variance_forecasts(actual_pooled, model_forecasts)
        intervals = {
            name: _paired_bootstrap(
                actual_pooled,
                horizon_frame.ridge_variance.to_numpy(float),
                horizon_frame[name].to_numpy(float),
                fold_ranges,
                horizon,
                151 + horizon * 10 + i,
            )
            for i, name in enumerate(model_forecasts)
            if name != "ridge"
        }
        summaries[str(horizon)] = {
            "eligible_origins": int(len(eligible)),
            "outer_folds": fold_metrics,
            "pooled_metrics": pooled,
            "ridge_qlike_advantage_intervals": intervals,
            "alpha_by_outer_fold": chosen_parameters,
            "feature_count": len(feature_names),
            "fixed_feature_names": feature_names,
            "folds": [fold_as_dict(f) for f in nested.outer_folds],
        }
        fold_specs[str(horizon)] = [
            {
                "fold": f.fold,
                "train_rows": len(f.train_indices),
                "validation_rows": len(f.evaluation_indices),
                "purged_train_rows": len(f.purged_indices),
            }
            for f in nested.outer_folds
        ]
    return (
        {"horizons": summaries, "fold_coverage": fold_specs},
        pd.concat(all_predictions, ignore_index=True),
        {
            "features": feature_names,
            "rows": int(len(gold)),
            "dates": [dates.min().date().isoformat(), dates.max().date().isoformat()],
        },
    )


def run(output_root: Path, baseline_dir: Path, now: datetime | None = None) -> Path:
    if not (baseline_dir / "manifest.json").exists():
        raise FileNotFoundError("baseline run manifest missing")
    baseline_manifest = _json(baseline_dir / "manifest.json")["artifacts"]
    for name, info in baseline_manifest.items():
        path = baseline_dir / name
        if (
            not path.is_file()
            or path.stat().st_size != info["bytes"]
            or _sha256(path.read_bytes()) != info["sha256"]
        ):
            raise ValueError(f"baseline artifact integrity failure: {name}")
    baseline_predictions = pd.read_csv(baseline_dir / "fold_predictions.csv")
    gold, input_hash, metadata = _load_xau_from_warehouse()
    prior_protocol = _json(baseline_dir / "frozen_protocol.json")
    if input_hash != prior_protocol["input_sha256"]:
        raise ValueError(
            "warehouse snapshot changed since the matched baseline; stop and freeze a new comparison"
        )
    features, catalog, _ = _engineer_real_features(gold)
    local_time = (now or datetime.now(timezone.utc)).astimezone(
        ZoneInfo("Asia/Bangkok")
    )
    name = local_time.strftime("%Y-%m-%d_%H-%M-%S") + "_xauusd_phase15_2_ridge_variance"
    root = output_root / name
    suffix = 1
    while root.exists():
        root = output_root / (name + f"_{suffix:02d}")
        suffix += 1
    root.mkdir(parents=True)
    protocol = {
        "status": "FROZEN_BEFORE_SCORING",
        "classification": "UNVERIFIED_EXPLORATORY_REAL",
        "research_question": "Does a fixed multivariate Ridge model on the existing lagged OHLC feature panel add variance-forecast value versus the same-fold Phase15.1 statistical/EWMA/GARCH baselines?",
        "source_use_basis_claim": SOURCE_BASIS,
        "source_basis_status": "user assertion; not independently adjudicated",
        "input_source": "same PostgreSQL market_prices XAUUSD snapshot as Phase15.1",
        "input_sha256": input_hash,
        "query_filter": metadata["query_filter"],
        "baseline_run": str(baseline_dir),
        "baseline_manifest_sha256": _sha256(
            (baseline_dir / "manifest.json").read_bytes()
        ),
        "baseline_prediction_sha256": _sha256(
            (baseline_dir / "fold_predictions.csv").read_bytes()
        ),
        "features": "all 12 existing one-bar-lagged OHLC features, fixed as a single feature set; no search, pruning, or selection",
        "target": "sum of next h squared close-to-close log returns; cumulative, not annualized",
        "horizons": [1, 5, 20],
        "outer_inner_folds": "same frozen evaluation constructor as Phase15.1; 3 expanding outer, 2 expanding inner; interval purge; zero elapsed-time embargo",
        "preprocessing": "median imputation and standardization fitted within each inner/outer training fold only",
        "model": "sklearn Ridge on log(max(forward variance,1e-12)); alpha chosen on inner folds by validation-row-weighted QLIKE from [0.1,1,10]; refit on outer training fold; exponentiated forecasts",
        "metrics": ["QLIKE", "RMSE", "MAE"],
        "uncertainty": "paired circular moving-block bootstrap by outer fold, 1000 replicates; descriptive and unadjusted",
        "development_cutoff_exclusive_utc": FROZEN_DEVELOPMENT_CUTOFF,
        "interpretation": "adaptive development-only model-family comparison, not feature novelty, verified PIT, independent validation, or trading evidence",
        "code_sha256": {
            "phase15_2_real_ridge.py": _sha256(Path(__file__).read_bytes()),
            "phase15_1_real_baseline.py": _sha256(
                Path(
                    __import__(
                        "quant.eda.phase15_1_real_baseline", fromlist=["__file__"]
                    ).__file__
                ).read_bytes()
            ),
            "evaluation.py": _sha256(
                Path(
                    __import__(
                        "quant.models.evaluation", fromlist=["__file__"]
                    ).__file__
                ).read_bytes()
            ),
        },
        "sklearn_version": sklearn.__version__,
    }
    protocol_path = root / "frozen_protocol.json"
    _write_json(protocol_path, protocol)
    protocol_hash = _sha256(protocol_path.read_bytes())
    protocol_path.chmod(0o444)
    result, predictions, data_info = _evaluate(gold, features, baseline_predictions)
    _write_json(root / "model_metrics.json", result)
    predictions.to_csv(root / "fold_predictions.csv", index=False, float_format="%.17g")
    _write_json(
        root / "feature_catalog_reference.json",
        {
            "baseline_run": str(baseline_dir),
            **catalog,
            "role": "fixed inputs for one multivariate Ridge comparison; no individual feature attribution or selection",
        },
    )
    _write_json(
        root / "data_audit.json",
        {
            "input_source": metadata,
            "input_sha256": input_hash,
            "feature_panel_rows": len(features),
            "bar_completion_and_known_at": "UNKNOWN; not verified PIT",
            "feature_count": len(data_info["features"]),
            "features_are_engineered_from_real_warehouse_observations": True,
        },
    )
    rows = []
    for horizon, values in result["horizons"].items():
        for model, metrics in values["pooled_metrics"].items():
            rows.append({"horizon": int(horizon), "model": model, **metrics})
    table = pd.DataFrame(rows)
    table.to_csv(root / "pooled_comparison.csv", index=False, float_format="%.10g")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    for ax, metric in zip(axes, ("qlike", "rmse", "mae")):
        for model_name in [
            "ridge",
            "ewma_daily_variance",
            "garch11_training_bic_selected",
            "training_mean_variance",
            "rolling_daily_variance",
        ]:
            sub = table.loc[table.model.eq(model_name)].sort_values("horizon")
            if len(sub):
                ax.plot(
                    sub.horizon,
                    sub[metric],
                    marker="o",
                    label=model_name.replace("_", " "),
                )
        ax.set_xticks([1, 5, 20])
        ax.set_xlabel("Forecast horizon (observations)")
        ax.set_ylabel(metric.upper())
        ax.set_title(metric.upper())
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7, loc="best")
    fig.suptitle(
        "Ridge and statistical baselines on matched real XAUUSD variance targets"
    )
    fig.savefig(root / "ridge_baseline_comparison.png", dpi=160)
    plt.close(fig)
    summary = {
        "classification": "UNVERIFIED_EXPLORATORY_REAL",
        "status": "DEVELOPMENT_MODEL_COMPARISON",
        "baseline_run": str(baseline_dir),
        "protocol_sha256": protocol_hash,
        "input_sha256": input_hash,
        "rows": len(gold),
        "dates": data_info["dates"],
        "feature_count": len(data_info["features"]),
        "features_scored_individually": 0,
        "interpretation": "no independent validation or trading claim; QLIKE winner is descriptive only",
        "verified_pit": False,
        "independently_validated": False,
        "trading_ready": False,
    }
    _write_json(root / "run_summary.json", summary)
    inventory = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            inventory[path.relative_to(root).as_posix()] = {
                "bytes": path.stat().st_size,
                "sha256": _sha256(path.read_bytes()),
            }
    _write_json(
        root / "manifest.json",
        {
            "artifacts": inventory,
            "protocol_sha256": protocol_hash,
            "manifest_note": "All listed artifacts include frozen protocol, predictions, metrics and figure.",
        },
    )
    protocol_path.chmod(0o444)
    return root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("reports/figures"))
    parser.add_argument("--baseline-run", type=Path, default=BASELINE_RUN)
    args = parser.parse_args()
    print(run(args.output_root, args.baseline_run))


if __name__ == "__main__":
    main()
