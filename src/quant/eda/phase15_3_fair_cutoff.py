"""Fair-information-cutoff, development-only XAUUSD variance benchmark."""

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
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from quant.eda.phase15_1_real_baseline import (
    _load_xau_from_warehouse,
    _sha256,
    _write_json,
)
from quant.eda.target_research import build_targets
from quant.models.evaluation import (
    FROZEN_DEVELOPMENT_CUTOFF,
    create_nested_evaluation,
    fold_as_dict as fold_as_dict,
)


HORIZONS = (1, 5, 20)
ALPHAS = (0.1, 1.0, 10.0)
FLOOR = 1e-12
LOG_PREDICTION_CEILING = 10.0
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 15153
BLOCK_LENGTHS = {1: (5, 9), 5: (10,), 20: (20, 40)}
MODEL_NAMES = (
    "training_mean_variance",
    "last_daily_variance_persistence",
    "rolling20_variance",
    "ewma_094_variance",
    "garch11_gaussian",
    "fixed_panel_ridge",
    "har_daily_ridge",
)
RIDGE_PANEL = (
    "abs_return",
    "squared_return",
    "parkinson_variance",
    "garman_klass_variance",
    "rogers_satchell_variance",
    "log_range",
    "log_body",
    "log_gap",
    "realized_variance_5",
    "realized_variance_20",
    "volatility_of_variance_20",
    "ewma_variance_094",
)
HAR_PANEL = ("daily_variance_1", "daily_variance_mean_5", "daily_variance_mean_20")
BASELINE_RUN = Path(
    "reports/figures/2026-11-07_00-33-40_xauusd_phase15_1_daily_volatility"
)


def _json(path: Path) -> dict:
    return json.loads(path.read_text())


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, float_format="%.17g", lineterminator="\n")


def qlike_row_losses(
    actual: np.ndarray, forecast: np.ndarray, floor: float = FLOOR
) -> np.ndarray:
    """Reference row QLIKE implementation used by the Phase 15.3 runner."""
    y, f = np.asarray(actual, dtype=float), np.asarray(forecast, dtype=float)
    if y.ndim != 1 or f.shape != y.shape or y.size == 0:
        raise ValueError(
            "actual and forecast must be nonempty vectors with equal shape"
        )
    if (
        not np.isfinite(y).all()
        or (y < 0).any()
        or not np.isfinite(f).all()
        or (f <= 0).any()
    ):
        raise ValueError(
            "actuals must be finite/nonnegative and forecasts finite/positive"
        )
    if not np.isfinite(floor) or floor <= 0:
        raise ValueError("floor must be finite and positive")
    safe = np.maximum(f, floor)
    return np.log(safe) + y / safe


def build_fair_cutoff_features(gold: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the fixed panel at origin t, using current completed bar through t."""
    opened, high, low, close = (
        gold[c].to_numpy(dtype=float) for c in ("open", "high", "low", "close")
    )
    log_o, log_h, log_l, log_c = (
        np.log(opened),
        np.log(high),
        np.log(low),
        np.log(close),
    )
    returns = np.r_[np.nan, np.diff(log_c)]
    squared = pd.Series(np.square(returns))
    log_range = log_h - log_l
    log_body = log_c - log_o
    log_gap = np.r_[np.nan, log_o[1:] - log_c[:-1]]
    parkinson = np.square(log_range) / (4.0 * np.log(2.0))
    gk = 0.5 * np.square(log_range) - (2 * np.log(2) - 1) * np.square(log_body)
    rs = (log_h - log_c) * (log_h - log_o) + (log_l - log_c) * (log_l - log_o)
    panel = pd.DataFrame(
        {
            "abs_return": np.abs(returns),
            "squared_return": squared,
            "parkinson_variance": parkinson,
            "garman_klass_variance": gk,
            "rogers_satchell_variance": rs,
            "log_range": log_range,
            "log_body": log_body,
            "log_gap": log_gap,
            "realized_variance_5": squared.rolling(5, min_periods=5).mean(),
            "realized_variance_20": squared.rolling(20, min_periods=20).mean(),
            "volatility_of_variance_20": squared.rolling(20, min_periods=20).std(
                ddof=0
            ),
            "ewma_variance_094": squared.ewm(
                alpha=0.06, adjust=False, min_periods=1
            ).mean(),
        }
    )
    har = pd.DataFrame(
        {
            "daily_variance_1": squared,
            "daily_variance_mean_5": squared.rolling(5, min_periods=5).mean(),
            "daily_variance_mean_20": squared.rolling(20, min_periods=20).mean(),
        }
    )
    dates = pd.to_datetime(gold.trade_date).dt.strftime("%Y-%m-%d")
    panel.insert(0, "trade_date", dates)
    har.insert(0, "trade_date", dates)
    return panel, har


def as_of_history(daily_variance: np.ndarray, origin_index: int) -> np.ndarray:
    """Return squared-return history through origin t, never beyond t."""
    values = np.asarray(daily_variance, dtype=float)
    if values.ndim != 1 or origin_index < 0 or origin_index >= len(values):
        raise ValueError("invalid daily variance vector or origin index")
    history = values[: origin_index + 1]
    history = history[np.isfinite(history)]
    if history.size == 0 or (history < 0).any():
        raise ValueError("origin has no valid nonnegative return history")
    return history


def future_variance_target(close: np.ndarray, origin_index: int, horizon: int) -> float:
    """Cumulative squared log returns strictly after origin through t+h."""
    values = np.asarray(close, dtype=float)
    if horizon < 1 or origin_index < 1 or origin_index + horizon >= len(values):
        raise ValueError("target horizon is not available")
    future_returns = np.diff(
        np.log(values[origin_index - 1 : origin_index + horizon + 1])
    )
    return float(np.square(future_returns[1:]).sum())


def cumulative_garch_forecast(
    returns: np.ndarray,
    origin_index: int,
    horizon: int,
    params: dict,
    fit_variance: float,
) -> float:
    """Sum analytic Gaussian GARCH(1,1) forecasts after origin t."""
    r = np.asarray(returns, dtype=float)
    if (
        horizon < 1
        or origin_index >= len(r)
        or not np.isfinite(r[1 : origin_index + 1]).all()
    ):
        raise ValueError("invalid return history for GARCH forecast")
    omega, alpha, beta = (float(params[k]) for k in ("omega", "alpha_1", "beta_1"))
    mu = float(params["mean_return"])
    state = float(fit_variance)
    # The fitted variance is initialized at the first observed return. Recursion
    # advances only over observations available no later than t.
    for index in range(2, origin_index + 1):
        state = omega + alpha * (r[index - 1] - mu) ** 2 + beta * state
    next_variance = omega + alpha * (r[origin_index] - mu) ** 2 + beta * state
    total = next_variance
    for _ in range(1, horizon):
        next_variance = omega + (alpha + beta) * next_variance
        total += next_variance
    return max(float(total), FLOOR)


def _folds_for_data(gold: pd.DataFrame) -> tuple[dict, dict]:
    dates = pd.DatetimeIndex(pd.to_datetime(gold.trade_date, utc=True))
    close = pd.Series(gold.close.to_numpy(float), index=dates)
    target_values, nested_by_h, rows_by_h = {}, {}, {}
    cutoff = pd.Timestamp(FROZEN_DEVELOPMENT_CUTOFF)
    for h in HORIZONS:
        target = np.square(
            build_targets(close, (h,))[f"forward_realized_volatility_h{h}"].to_numpy(
                float
            )
        )
        ends = np.asarray(
            [i + h if i + h < len(dates) else -1 for i in range(len(dates))]
        )
        eligible = np.flatnonzero(
            (dates < cutoff)
            & np.isfinite(target)
            & (ends >= 0)
            & (dates.take(np.maximum(ends, 0)) < cutoff)
        )
        end_dates = dates.take(ends[eligible])
        nested = create_nested_evaluation(
            dates[eligible],
            dates[eligible],
            end_dates,
            horizon=h,
            development_cutoff=FROZEN_DEVELOPMENT_CUTOFF,
        )
        target_values[h], nested_by_h[h], rows_by_h[h] = (target, nested, eligible)
    return {
        str(h): [
            {
                "fold": f.fold,
                "train_rows": len(f.train_indices),
                "validation_rows": len(f.evaluation_indices),
                "purged_rows": len(f.purged_indices),
                "embargoed_rows": len(f.embargoed_indices),
                "train_origin_start": dates[rows_by_h[h][min(f.train_indices)]]
                .date()
                .isoformat(),
                "train_origin_end": dates[rows_by_h[h][max(f.train_indices)]]
                .date()
                .isoformat(),
                "validation_origin_start": dates[
                    rows_by_h[h][min(f.evaluation_indices)]
                ]
                .date()
                .isoformat(),
                "validation_origin_end": dates[rows_by_h[h][max(f.evaluation_indices)]]
                .date()
                .isoformat(),
            }
            for f in nested_by_h[h].outer_folds
        ]
        for h in HORIZONS
    }, {h: (target_values[h], nested_by_h[h], rows_by_h[h]) for h in HORIZONS}


def _source_paths() -> dict[str, Path]:
    return {
        "phase15_3_fair_cutoff.py": Path(__file__),
        "phase15_3_independent_audit.py": Path(
            __import__(
                "quant.eda.phase15_3_independent_audit", fromlist=["__file__"]
            ).__file__
        ),
        "phase15_1_real_baseline.py": Path(
            __import__(
                "quant.eda.phase15_1_real_baseline", fromlist=["__file__"]
            ).__file__
        ),
        "pipeline.py": Path(
            __import__("quant.eda.pipeline", fromlist=["__file__"]).__file__
        ),
        "evaluation.py": Path(
            __import__("quant.models.evaluation", fromlist=["__file__"]).__file__
        ),
        "volatility_baseline.py": Path(
            __import__(
                "quant.models.volatility_baseline", fromlist=["__file__"]
            ).__file__
        ),
        "target_research.py": Path(
            __import__("quant.eda.target_research", fromlist=["__file__"]).__file__
        ),
    }


def _code_hashes() -> dict[str, str]:
    return {name: _sha256(path.read_bytes()) for name, path in _source_paths().items()}


def _baseline_manifest_ok(baseline_dir: Path) -> tuple[dict, str]:
    manifest_path = baseline_dir / "manifest.json"
    manifest = _json(manifest_path)
    for name, spec in manifest["artifacts"].items():
        path = baseline_dir / name
        if (
            not path.is_file()
            or path.stat().st_size != spec["bytes"]
            or _sha256(path.read_bytes()) != spec["sha256"]
        ):
            raise ValueError(f"baseline manifest mismatch: {name}")
    return _json(baseline_dir / "frozen_protocol.json"), _sha256(
        manifest_path.read_bytes()
    )


def freeze_protocol(
    output_root: Path, baseline_dir: Path = BASELINE_RUN, now: datetime | None = None
) -> tuple[Path, str]:
    """Bind data snapshot and split geometry, then freeze before any model fit."""
    baseline_dir = Path(baseline_dir)
    prior_protocol, baseline_manifest_hash = _baseline_manifest_ok(baseline_dir)
    gold, input_hash, metadata = _load_xau_from_warehouse()
    if input_hash != prior_protocol["input_sha256"]:
        raise ValueError(
            "warehouse snapshot differs from the retained Phase 15.1 source"
        )
    fixed, har = build_fair_cutoff_features(gold)
    fold_summary, split_objects = _folds_for_data(gold)
    for h, folds in fold_summary.items():
        if any(
            row["purged_rows"] != int(h) or row["embargoed_rows"] != 0 for row in folds
        ):
            raise ValueError(f"unexpected purge/embargo geometry for h={h}: {folds}")
    local = (now or datetime.now(timezone.utc)).astimezone(ZoneInfo("Asia/Bangkok"))
    stem = local.strftime("%Y-%m-%d_%H-%M-%S") + "_xauusd_phase15_3_fair_cutoff"
    root = Path(output_root) / stem
    suffix = 1
    while root.exists():
        root = Path(output_root) / f"{stem}_{suffix:02d}"
        suffix += 1
    root.mkdir(parents=True)
    split_payload = json.dumps(
        fold_summary, sort_keys=True, separators=(",", ":")
    ).encode()
    protocol = {
        "status": "FROZEN_BEFORE_SCORING",
        "classification": "UNVERIFIED_EXPLORATORY_REAL",
        "result_status": ["NOT INDEPENDENTLY VALIDATED", "NOT FOR TRADING"],
        "dataset": {
            **metadata,
            "sha256": input_hash,
            "row_key": ["symbol", "trade_date"],
            "date_labels_are_authenticated_closes": False,
            "date_gaps_are_preserved_native_observation_gaps": True,
            "non_one_calendar_day_adjacent_intervals": int(
                (gold.trade_date.diff().dt.days.dropna() != 1).sum()
            ),
        },
        "baseline_run": str(baseline_dir),
        "baseline_manifest_sha256": baseline_manifest_hash,
        "baseline_snapshot_sha256": prior_protocol["input_sha256"],
        "split_fingerprint_sha256": _sha256(split_payload),
        "folds": fold_summary,
        "origin_contract": "t is the latest completed daily bar under an assumed after-close forecast origin; source clocks remain UNKNOWN. Every feature, observed-return state and forecast recursion may use indices <= t. No historical PIT claim is made.",
        "timestamp_semantics": "trade_date is a naive date label normalized to midnight UTC only for chronological comparisons; it is not an authenticated event, bar-close or availability timestamp. Native observation row indices define horizons and weekend/holiday gaps are preserved.",
        "target": "r[t]=ln(C[t]/C[t-1]); y[t,h]=sum_{j=1..h} r[t+j]^2; cumulative, unannualized squared log returns; endpoint observation t+h; exclude endpoint labels at/after 2024-11-20T00:00:00Z.",
        "horizons": list(HORIZONS),
        "feature_cutoff": {
            "fixed_panel": "same 12 Phase 15.2 definitions recomputed at row t without lag shift; maximum source row t",
            "har_panel": "r[t]^2, mean(r[t-4:t]^2), mean(r[t-19:t]^2); maximum source row t",
            "warmup": "missing values retained and median-imputed using current training fold only",
            "fixed_panel_lineage": {
                "abs_return": "abs(r[t])",
                "squared_return": "r[t]^2",
                "parkinson_variance": "log(H[t]/L[t])^2/(4*log(2))",
                "garman_klass_variance": "0.5*log(H[t]/L[t])^2-(2*log(2)-1)*log(C[t]/O[t])^2",
                "rogers_satchell_variance": "log(H[t]/C[t])*log(H[t]/O[t])+log(L[t]/C[t])*log(L[t]/O[t])",
                "log_range": "log(H[t]/L[t])",
                "log_body": "log(C[t]/O[t])",
                "log_gap": "log(O[t]/C[t-1])",
                "realized_variance_5": "mean(r[t-4:t]^2)",
                "realized_variance_20": "mean(r[t-19:t]^2)",
                "volatility_of_variance_20": "population_std(r[t-19:t]^2)",
                "ewma_variance_094": "EWMA(r[i]^2, lambda=.94), initialized at first finite r^2 and updated through i=t",
            },
            "har_lineage": {
                "daily_variance_1": "r[t]^2",
                "daily_variance_mean_5": "mean(r[t-4:t]^2)",
                "daily_variance_mean_20": "mean(r[t-19:t]^2)",
            },
        },
        "models": {
            "training_mean_variance": "mean purged training targets for this horizon; fixed per outer fold",
            "last_daily_variance_persistence": "h times the last observed daily squared return r[t]^2; causal persistence baseline through origin t",
            "rolling20_variance": "h times mean of the last 20 daily squared close returns ending at t",
            "ewma_094_variance": "lambda=.94 EWMA, initialized at first finite daily squared return, recursed through r[t]^2; h times final conditional daily variance (constant conditional variance expectation at future steps)",
            "garch11_gaussian": "fixed Gaussian GARCH(1,1); MLE parameters fitted only on returns through the maximum outer training origin; state updated using returns through t; sum h analytic conditional variance forecasts; Gaussian distribution fixed, no distribution selection/tuning; any optimizer failure reported as unavailable, no substitution",
            "fixed_panel_ridge": "direct horizon-specific Ridge on log(max(y,1e-12)) with the fixed 12 feature panel at t; median imputation and standardization fitted inside training folds; alpha selected from [0.1,1,10] by pooled inner-fold QLIKE, smaller alpha on ties; exp prediction clipped to [1e-12,exp(10)]",
            "har_daily_ridge": "direct horizon-specific Ridge on log(max(y,1e-12)) with daily 1/5/20 squared-return proxy means ending at t; same train-only preprocessing, alpha grid, tie rule and positivity mapping; daily proxy is not high-frequency HAR-RV",
        },
        "outer_inner": "3 expanding outer and 2 expanding inner chronological folds per horizon; label intervals [origin, origin+h] use actual native observation endpoints; purge every training label intersecting evaluation labels; zero additional embargo; all hyperparameter selection train-only.",
        "paired_subset": "For each horizon, exact common-key intersection across all seven models, restricted to rows with finite forecasts for every model. Missing forecasts are explicitly counted and excluded from all primary paired metrics; no fill/substitution. Individual coverage and own-available metrics reported separately.",
        "metrics": {
            "primary": "QLIKE = log(max(f,1e-12))+y/max(f,1e-12)",
            "secondary": ["RMSE variance units", "MAE variance units"],
            "floor": FLOOR,
            "raw_log_prediction_clip": [float(np.log(FLOOR)), LOG_PREDICTION_CEILING],
        },
        "primary_inference": {
            "reference": "ewma_094_variance",
            "delta": "candidate QLIKE - EWMA QLIKE; positive favors EWMA",
            "comparison_family": "6 non-EWMA models x 3 horizons = 18 comparisons",
            "comparison_count": 18,
            "bootstrap": "10,000 circular moving-block resamples within each outer fold; combine fold means weighted by eligible rows",
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "seed": BOOTSTRAP_SEED,
            "block_lengths_by_horizon": {
                str(k): list(v) for k, v in BLOCK_LENGTHS.items()
            },
            "intervals": "ordinary percentile 95% and Bonferroni familywise 95% intervals across all 18 primary comparisons; adaptive development only",
        },
        "shock_diagnostics": "h=1 mean/median/tails, top 1/top 5 positive paired-gap shares, largest paired-loss origin, and remove-largest-positive-gap mean; descriptive only.",
        "illustrative_plot_segment": "first 100 common forecast origins of outer fold 3, separately per horizon; fixed by chronology, no result selection.",
        "failure_rules": "fail closed on duplicate/mismatched keys, target mismatch, noncausal source index, nonfinite metric, invalid forecast or changed input snapshot. GARCH fit failure remains missing and is reported; primary pairwise comparisons use the global seven-model common intersection.",
        "no_holdout_or_new_data": True,
        "source_acquisition": "none; no new external sources or data retrieval",
        "code_sha256_before_scoring": _code_hashes(),
        "split_geometry_only_no_scores": True,
    }
    protocol_path = root / "protocol.json"
    _write_json(protocol_path, protocol)
    protocol_path.chmod(0o444)
    protocol_hash = _sha256(protocol_path.read_bytes())
    return root, protocol_hash


def _ridge_model(alpha: float):
    return make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=alpha)
    )


def _fit_gaussian_garch11(returns: np.ndarray) -> tuple[dict, float]:
    """Fit one fixed Gaussian GARCH(1,1) recipe; no distribution search."""
    from scipy.optimize import minimize

    values = np.asarray(returns, dtype=float)
    if values.ndim != 1 or len(values) < 100 or not np.isfinite(values).all():
        return {
            "status": "unavailable",
            "reason": "need at least 100 finite training returns",
        }, float("nan")
    mean = float(values.mean())
    centered = values - mean
    sample_variance = float(np.var(centered, ddof=1))
    if not np.isfinite(sample_variance) or sample_variance <= 0:
        return {
            "status": "unavailable",
            "reason": "training returns have zero or invalid variance",
        }, float("nan")

    def unpack(theta):
        omega = sample_variance * np.exp(np.clip(theta[0], -20, 5))
        alpha = 1 / (1 + np.exp(-np.clip(theta[1], -12, 12)))
        beta_fraction = 1 / (1 + np.exp(-np.clip(theta[2], -12, 12)))
        beta = (1 - alpha) * beta_fraction
        return float(omega), float(alpha), float(beta)

    def nll(theta):
        omega, alpha, beta = unpack(theta)
        variance = np.empty(len(centered), dtype=float)
        variance[0] = sample_variance
        for i in range(1, len(centered)):
            variance[i] = omega + alpha * centered[i - 1] ** 2 + beta * variance[i - 1]
        if not np.isfinite(variance).all() or (variance <= 0).any():
            return np.finfo(float).max / 100
        return float(
            0.5 * np.sum(np.log(2 * np.pi) + np.log(variance) + centered**2 / variance)
        )

    alpha_start, beta_start = 0.05, 0.9
    beta_fraction_start = beta_start / (1 - alpha_start)
    initial = np.array(
        [
            np.log(0.05),
            np.log(alpha_start / (1 - alpha_start)),
            np.log(beta_fraction_start / (1 - beta_fraction_start)),
        ]
    )
    fit = minimize(
        nll,
        initial,
        method="L-BFGS-B",
        bounds=[(-20, 5), (-12, 12), (-12, 12)],
        options={"maxiter": 3000, "ftol": 1e-12},
    )
    if not fit.success or not np.isfinite(fit.fun):
        return {"status": "unavailable", "reason": str(fit.message)}, float("nan")
    omega, alpha, beta = unpack(fit.x)
    return {
        "status": "completed",
        "distribution": "gaussian",
        "omega": omega,
        "alpha_1": alpha,
        "beta_1": beta,
        "persistence": alpha + beta,
        "mean_return": mean,
        "training_return_count": len(values),
        "optimizer_message": str(fit.message),
    }, sample_variance


def _select_alpha(
    x: np.ndarray, y: np.ndarray, folds: tuple
) -> tuple[float, list[dict]]:
    rows = []
    log_y = np.log(np.maximum(y, FLOOR))
    for alpha in ALPHAS:
        losses, weights = [], []
        per_fold = []
        for fold in folds:
            tr, va = np.asarray(fold.train_indices), np.asarray(fold.evaluation_indices)
            model = _ridge_model(alpha).fit(x[tr], log_y[tr])
            prediction = np.exp(
                np.clip(model.predict(x[va]), np.log(FLOOR), LOG_PREDICTION_CEILING)
            )
            loss = float(np.mean(qlike_row_losses(y[va], prediction)))
            losses.append(loss)
            weights.append(len(va))
            per_fold.append({"fold": int(fold.fold), "rows": len(va), "qlike": loss})
        rows.append(
            {
                "alpha": alpha,
                "pooled_inner_qlike": float(np.average(losses, weights=weights)),
                "inner_folds": per_fold,
            }
        )
    chosen = min(rows, key=lambda row: (row["pooled_inner_qlike"], row["alpha"]))
    return float(chosen["alpha"]), rows


def _forecast_garch_by_origin(
    returns: np.ndarray, origins: np.ndarray, horizon: int, train_max_origin: int
) -> tuple[np.ndarray, dict]:
    fit_returns = returns[1 : train_max_origin + 1]
    params, fit_variance = _fit_gaussian_garch11(fit_returns)
    if params.get("status") != "completed":
        return np.full(len(origins), np.nan), {
            **params,
            "training_return_end_index": int(train_max_origin),
        }
    forecasts = np.asarray(
        [
            cumulative_garch_forecast(returns, int(i), horizon, params, fit_variance)
            for i in origins
        ]
    )
    return forecasts, {
        **params,
        "omega": params["omega"],
        "alpha_1": params["alpha_1"],
        "beta_1": params["beta_1"],
        "training_return_end_index": int(train_max_origin),
        "training_return_count": int(len(fit_returns)),
    }


def _fold_predictions(gold: pd.DataFrame, protocol: dict) -> tuple[pd.DataFrame, dict]:
    dates = pd.DatetimeIndex(pd.to_datetime(gold.trade_date, utc=True))
    close_values = gold.close.to_numpy(float)
    returns = np.r_[np.nan, np.diff(np.log(close_values))]
    daily_variance = np.square(returns)
    panel, har = build_fair_cutoff_features(gold)
    panel_x = panel[list(RIDGE_PANEL)].to_numpy(float)
    har_x = har[list(HAR_PANEL)].to_numpy(float)
    targets = {}
    for h in HORIZONS:
        targets[h] = np.square(
            build_targets(pd.Series(close_values, index=dates), (h,))[
                f"forward_realized_volatility_h{h}"
            ].to_numpy(float)
        )
    cutoff = pd.Timestamp(FROZEN_DEVELOPMENT_CUTOFF)
    records, fold_details = [], {}
    for h in HORIZONS:
        end_indices = np.arange(len(dates)) + h
        eligible = np.flatnonzero(
            (dates < cutoff)
            & (end_indices < len(dates))
            & np.isfinite(targets[h])
            & (dates.take(np.minimum(end_indices, len(dates) - 1)) < cutoff)
        )
        ends = dates.take(end_indices[eligible])
        nested = create_nested_evaluation(
            dates[eligible],
            dates[eligible],
            ends,
            horizon=h,
            development_cutoff=FROZEN_DEVELOPMENT_CUTOFF,
        )
        y, x_panel, x_har = targets[h][eligible], panel_x[eligible], har_x[eligible]
        hfold = []
        for outer_no, fold in enumerate(nested.outer_folds):
            tr, va = np.asarray(fold.train_indices), np.asarray(fold.evaluation_indices)
            train_origins, origins = eligible[tr], eligible[va]
            train_y = y[tr]
            inner_folds = nested.inner_folds[outer_no]
            alpha_fixed, scores_fixed = _select_alpha(x_panel, y, inner_folds)
            alpha_har, scores_har = _select_alpha(x_har, y, inner_folds)
            log_y = np.log(np.maximum(train_y, FLOOR))
            fixed_model = _ridge_model(alpha_fixed).fit(x_panel[tr], log_y)
            har_model = _ridge_model(alpha_har).fit(x_har[tr], log_y)
            fixed_pred = np.exp(
                np.clip(
                    fixed_model.predict(x_panel[va]),
                    np.log(FLOOR),
                    LOG_PREDICTION_CEILING,
                )
            )
            har_pred = np.exp(
                np.clip(
                    har_model.predict(x_har[va]), np.log(FLOOR), LOG_PREDICTION_CEILING
                )
            )
            histories = [as_of_history(daily_variance, int(t)) for t in origins]
            rolling, ewma = [], []
            for history in histories:
                rolling.append(max(float(np.mean(history[-20:])) * h, FLOOR))
                state = float(history[0])
                for observation in history[1:]:
                    state = 0.94 * state + 0.06 * float(observation)
                ewma.append(max(state * h, FLOOR))
            mean_forecast = max(float(train_y.mean()), FLOOR)
            garch, garch_info = _forecast_garch_by_origin(
                returns, origins, h, int(train_origins.max())
            )
            forecast_arrays = {
                "training_mean_variance": np.full(len(va), mean_forecast),
                "last_daily_variance_persistence": np.asarray(
                    [max(float(history[-1]) * h, FLOOR) for history in histories]
                ),
                "rolling20_variance": np.asarray(rolling),
                "ewma_094_variance": np.asarray(ewma),
                "garch11_gaussian": garch,
                "fixed_panel_ridge": fixed_pred,
                "har_daily_ridge": har_pred,
            }
            for i, origin in enumerate(origins):
                rec = {
                    "dataset_id": protocol["dataset"]["sha256"],
                    "horizon": h,
                    "fold_id": int(fold.fold),
                    "origin_index": int(origin),
                    "origin_date": dates[origin].date().isoformat(),
                    "target_source_start_index": int(origin + 1),
                    "target_end_index": int(origin + h),
                    "target_end_date": dates[origin + h].date().isoformat(),
                    "actual_variance": float(targets[h][origin]),
                    "max_feature_source_index": int(origin),
                    "max_observed_forecast_return_index": int(origin),
                    "training_target_max_end_index": int(max(train_origins + h)),
                    "garch_fit_return_end_index": int(train_origins.max()),
                    "max_source_index_training_mean_variance": int(
                        max(train_origins + h)
                    ),
                    "max_source_index_last_daily_variance_persistence": int(origin),
                    "max_source_index_rolling20_variance": int(origin),
                    "max_source_index_ewma_094_variance": int(origin),
                    "max_source_index_garch11_gaussian": int(origin),
                    "max_source_index_fixed_panel_ridge": int(origin),
                    "max_source_index_har_daily_ridge": int(origin),
                    "fixed_panel_selected_alpha": alpha_fixed,
                    "har_selected_alpha": alpha_har,
                    "garch_available": bool(np.isfinite(garch[i])),
                }
                for name, values in forecast_arrays.items():
                    rec[name] = float(values[i]) if np.isfinite(values[i]) else np.nan
                records.append(rec)
            hfold.append(
                {
                    "fold_id": int(fold.fold),
                    "train_rows": len(tr),
                    "validation_rows": len(va),
                    "purged_train_rows": len(fold.purged_indices),
                    "embargo_rows": len(fold.embargoed_indices),
                    "max_train_origin_index": int(train_origins.max()),
                    "max_train_target_end_index": int(max(train_origins + h)),
                    "selected_alpha_fixed_panel": alpha_fixed,
                    "inner_scores_fixed_panel": scores_fixed,
                    "selected_alpha_har": alpha_har,
                    "inner_scores_har": scores_har,
                    "garch": garch_info,
                }
            )
        fold_details[str(h)] = hfold
    predictions = (
        pd.DataFrame(records)
        .sort_values(["horizon", "fold_id", "origin_index"])
        .reset_index(drop=True)
    )
    keys = [
        "dataset_id",
        "horizon",
        "fold_id",
        "origin_index",
        "origin_date",
        "target_end_index",
        "target_end_date",
    ]
    if predictions.duplicated(keys).any():
        raise ValueError("duplicate prediction keys")
    if (
        (predictions.target_source_start_index <= predictions.origin_index).any()
        or (predictions.max_feature_source_index > predictions.origin_index).any()
        or (
            predictions.max_observed_forecast_return_index > predictions.origin_index
        ).any()
        or (predictions.garch_fit_return_end_index > predictions.origin_index).any()
        or (
            predictions.training_target_max_end_index
            >= predictions.groupby(["horizon", "fold_id"]).origin_index.transform("min")
        ).any()
    ):
        raise ValueError(
            "noncausal feature/state or unresolved training target detected"
        )
    for name in MODEL_NAMES:
        if (predictions[f"max_source_index_{name}"] > predictions.origin_index).any():
            raise ValueError(f"{name} uses information after its forecast origin")
    return predictions, fold_details


def _paired_bootstrap(
    deltas_by_fold: list[np.ndarray],
    block_lengths: tuple[int, ...],
    rng: np.random.Generator,
) -> dict:
    fold_sizes = np.asarray([len(x) for x in deltas_by_fold], dtype=float)
    result = []
    family_size = (len(MODEL_NAMES) - 1) * len(HORIZONS)
    for block in block_lengths:
        fold_draws = []
        for deltas in deltas_by_fold:
            n = len(deltas)
            nblocks = int(np.ceil(n / block))
            starts = rng.integers(
                0, n, size=(BOOTSTRAP_REPLICATES, nblocks), dtype=np.int32
            )
            indices = (
                starts[:, :, None] + np.arange(block, dtype=np.int32)[None, None, :]
            ) % n
            indices = indices.reshape(BOOTSTRAP_REPLICATES, -1)[:, :n]
            fold_draws.append(deltas[indices].mean(axis=1))
        pooled = np.average(np.vstack(fold_draws), axis=0, weights=fold_sizes)
        alpha = 0.05 / family_size
        result.append(
            {
                "block_length": int(block),
                "ordinary_95_interval": [
                    float(np.quantile(pooled, 0.025)),
                    float(np.quantile(pooled, 0.975)),
                ],
                f"familywise_bonferroni_95_interval_{family_size}_comparisons": [
                    float(np.quantile(pooled, alpha / 2)),
                    float(np.quantile(pooled, 1 - alpha / 2)),
                ],
                "bootstrap_mean": float(pooled.mean()),
            }
        )
    return {
        "intervals": result,
        "replicates": BOOTSTRAP_REPLICATES,
        "seed": BOOTSTRAP_SEED,
        "fold_weights": fold_sizes.astype(int).tolist(),
    }


def _metrics(actual: np.ndarray, forecasts: dict[str, np.ndarray]) -> dict:
    output = {}
    for name, prediction in forecasts.items():
        loss = qlike_row_losses(actual, prediction)
        errors = prediction - actual
        output[name] = {
            "rows": int(len(actual)),
            "qlike": float(loss.mean()),
            "rmse": float(np.sqrt(np.mean(errors**2))),
            "mae": float(np.mean(np.abs(errors))),
        }
    return output


def _audit_and_metrics(
    predictions: pd.DataFrame, folds: dict
) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    prediction_rows, paired_summary, fold_rows, shock_rows = [], {}, [], []
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for h in HORIZONS:
        group = predictions.loc[predictions.horizon.eq(h)].copy().reset_index(drop=True)
        forecast_available = {
            name: np.isfinite(group[name].to_numpy(float)) for name in MODEL_NAMES
        }
        availability = {
            name: int(mask.sum()) for name, mask in forecast_available.items()
        }
        common = np.logical_and.reduce(
            [forecast_available[name] for name in MODEL_NAMES]
        )
        common_frame = group.loc[common].copy().reset_index(drop=True)
        if common_frame.empty:
            raise ValueError(f"no common forecast rows for h={h}")
        for key in [
            "dataset_id",
            "fold_id",
            "origin_index",
            "origin_date",
            "target_end_index",
            "target_end_date",
        ]:
            if common_frame[key].isna().any():
                raise ValueError(f"missing common key field {key} for h={h}")
        own_metrics = {}
        for name in MODEL_NAMES:
            selected = group.loc[forecast_available[name]]
            own_metrics[name] = _metrics(
                selected.actual_variance.to_numpy(float),
                {name: selected[name].to_numpy(float)},
            )[name]
        common_forecasts = {
            name: common_frame[name].to_numpy(float) for name in MODEL_NAMES
        }
        common_y = common_frame.actual_variance.to_numpy(float)
        common_metrics = _metrics(common_y, common_forecasts)
        for name in MODEL_NAMES:
            if not forecast_available[name].all():
                continue
            group.loc[:, f"qlike_loss_{name}"] = qlike_row_losses(
                group.actual_variance.to_numpy(float), group[name].to_numpy(float)
            )
        group.loc[:, "qlike_loss_ewma_reference"] = qlike_row_losses(
            group.actual_variance.to_numpy(float),
            group.ewma_094_variance.to_numpy(float),
        )
        for name in MODEL_NAMES:
            if name != "ewma_094_variance":
                group.loc[:, f"delta_{name}_minus_ewma"] = (
                    group[f"qlike_loss_{name}"] - group.qlike_loss_ewma_reference
                    if forecast_available[name].all()
                    else np.nan
                )
        fold_common = []
        for fold_id in sorted(common_frame.fold_id.unique()):
            part = common_frame.loc[common_frame.fold_id.eq(fold_id)]
            row = {"horizon": h, "fold_id": int(fold_id), "common_rows": len(part)}
            for name in MODEL_NAMES:
                arr = part[name].to_numpy(float)
                row[f"{name}_qlike"] = float(
                    qlike_row_losses(part.actual_variance.to_numpy(float), arr).mean()
                )
            for name in MODEL_NAMES:
                if name == "ewma_094_variance":
                    continue
                row[f"mean_delta_{name}_minus_ewma"] = (
                    row[f"{name}_qlike"] - row["ewma_094_variance_qlike"]
                )
            fold_rows.append(row)
            fold_common.append(part)
        for name in MODEL_NAMES:
            if name == "ewma_094_variance":
                continue
            d = qlike_row_losses(common_y, common_forecasts[name]) - qlike_row_losses(
                common_y, common_forecasts["ewma_094_variance"]
            )
            per_fold_delta = [
                qlike_row_losses(
                    p.actual_variance.to_numpy(float), p[name].to_numpy(float)
                )
                - qlike_row_losses(
                    p.actual_variance.to_numpy(float),
                    p.ewma_094_variance.to_numpy(float),
                )
                for p in fold_common
            ]
            intervals = _paired_bootstrap(per_fold_delta, BLOCK_LENGTHS[h], rng)
            paired_summary[f"h{h}:{name}"] = {
                "horizon": h,
                "candidate": name,
                "reference": "ewma_094_variance",
                "delta_definition": "candidate QLIKE - EWMA QLIKE; positive favors EWMA",
                "n_common_rows": int(len(common_frame)),
                "mean_delta": float(d.mean()),
                "median_delta": float(np.median(d)),
                "sd_delta": float(d.std(ddof=1)),
                "standardized_mean_over_sd": float(d.mean() / d.std(ddof=1))
                if d.std(ddof=1)
                else None,
                "fraction_candidate_loss_greater": float(np.mean(d > 0)),
                "fold_mean_deltas": [float(x.mean()) for x in per_fold_delta],
                "bootstrap": intervals,
            }
            if h == 1:
                order = np.argsort(d)[::-1]
                positive_sum = float(d[d > 0].sum())
                top1 = float(d[order[0]])
                top5 = float(d[order[:5]].clip(min=0).sum())
                shock_rows.append(
                    {
                        "horizon": h,
                        "candidate": name,
                        "mean_delta": float(d.mean()),
                        "median_delta": float(np.median(d)),
                        "max_delta": top1,
                        "max_delta_origin": str(
                            common_frame.origin_date.iloc[int(order[0])]
                        ),
                        "top1_share_of_positive_delta": top1 / positive_sum
                        if positive_sum
                        else 0.0,
                        "top5_share_of_positive_delta": top5 / positive_sum
                        if positive_sum
                        else 0.0,
                        "mean_delta_without_largest_positive": float(
                            np.delete(d, order[0]).mean()
                        )
                        if len(d) > 1
                        else None,
                        "positive_delta_total": positive_sum,
                    }
                )
        per_h = {
            "horizon": h,
            "target_units": "cumulative unannualized squared log returns",
            "forecast_availability_rows": availability,
            "common_all_model_rows": int(common.sum()),
            "model_metrics_own_available_rows": own_metrics,
            "model_metrics_common_subset": common_metrics,
            "folds_common_subset": [r for r in fold_rows if r["horizon"] == h],
            "garch_unavailable_rows": int(
                (~forecast_available["garch11_gaussian"]).sum()
            ),
        }
        prediction_rows.append(per_h)
        prediction_rows[-1]["keys_common_sha256"] = _sha256(
            common_frame[
                [
                    "dataset_id",
                    "horizon",
                    "fold_id",
                    "origin_index",
                    "origin_date",
                    "target_end_index",
                    "target_end_date",
                ]
            ]
            .to_csv(index=False, lineterminator="\n")
            .encode()
        )
        for name in MODEL_NAMES:
            if forecast_available[name].all():
                group.loc[:, f"delta_{name}_minus_ewma"] = (
                    group[f"qlike_loss_{name}"] - group.qlike_loss_ewma_reference
                    if name != "ewma_094_variance"
                    else 0.0
                )
        prediction_rows[-1]["common_metric_keys"] = list(MODEL_NAMES)
        prediction_rows[-1]["common_key_rows"] = int(len(common_frame))
        prediction_rows[-1]["shock"] = (
            shock_rows[-len(MODEL_NAMES) + 1 :] if h == 1 else []
        )
        paired_summary[f"h{h}:coverage"] = {
            "model_availability": availability,
            "common_all_model_rows": int(common.sum()),
            "all_candidate_rows": int(len(group)),
        }
        # Retain actual per-row losses and deltas for auditability.
        group.insert(0, "common_all_model_subset", common)
        prediction_rows[-1]["_prediction_frame"] = group
    full_predictions = pd.concat(
        [item.pop("_prediction_frame") for item in prediction_rows], ignore_index=True
    )
    metrics_summary = {f"h{h}": item for h, item in zip(HORIZONS, prediction_rows)}
    metrics_summary["paired_comparisons"] = paired_summary
    return (
        metrics_summary,
        full_predictions,
        pd.DataFrame(fold_rows),
        pd.DataFrame(shock_rows),
    )


def _save_figures(
    run_dir: Path,
    predictions: pd.DataFrame,
    metrics: dict,
    fold_rows: pd.DataFrame,
    shock: pd.DataFrame,
) -> list[str]:
    figures = []
    colors = {
        "training_mean_variance": "#596B8A",
        "last_daily_variance_persistence": "#8C564B",
        "rolling20_variance": "#C89B3C",
        "ewma_094_variance": "#167D9A",
        "garch11_gaussian": "#7A5195",
        "fixed_panel_ridge": "#EF5675",
        "har_daily_ridge": "#2F9C65",
    }
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    for name in MODEL_NAMES:
        ys = [
            metrics[f"h{h}"]["model_metrics_common_subset"][name]["qlike"]
            for h in HORIZONS
        ]
        ax.plot(
            HORIZONS, ys, marker="o", label=name.replace("_", " "), color=colors[name]
        )
    ax.set_xticks(HORIZONS)
    ax.set_xlabel("Horizon (native observations)")
    ax.set_ylabel("QLIKE (lower is better within horizon)")
    ax.set_title(
        "Fair-cutoff model QLIKE; raw values are not comparable across horizons"
    )
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, ncol=2)
    fig.savefig(run_dir / "model_qlike_by_horizon.png", dpi=180)
    plt.close(fig)
    figures.append("model_qlike_by_horizon.png")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), constrained_layout=True)
    for ax, h in zip(axes, HORIZONS):
        sub = fold_rows.loc[fold_rows.horizon.eq(h)]
        for name in MODEL_NAMES:
            if name == "ewma_094_variance":
                continue
            ax.plot(
                sub.fold_id,
                sub[f"mean_delta_{name}_minus_ewma"],
                marker="o",
                label=name.replace("_", " "),
            )
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(f"h={h}")
        ax.set_xlabel("Outer fold")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Mean paired QLIKE difference; candidate - EWMA")
    axes[-1].legend(fontsize=6, loc="best")
    fig.savefig(run_dir / "paired_loss_by_fold.png", dpi=180)
    plt.close(fig)
    figures.append("paired_loss_by_fold.png")

    fig, axes = plt.subplots(1, 3, figsize=(13, 5.5), constrained_layout=True)
    comparison_data = metrics["paired_comparisons"]
    for ax, h in zip(axes, HORIZONS):
        names = [name for name in MODEL_NAMES if name != "ewma_094_variance"]
        for y_pos, name in enumerate(names):
            item = comparison_data[f"h{h}:{name}"]
            selected = max(
                item["bootstrap"]["intervals"], key=lambda x: x["block_length"]
            )
            family_key = f"familywise_bonferroni_95_interval_{(len(MODEL_NAMES) - 1) * len(HORIZONS)}_comparisons"
            low, high = selected[family_key]
            mean = item["mean_delta"]
            ax.hlines(y_pos, low, high, color=colors[name], linewidth=1.4)
            ax.plot(mean, y_pos, marker="o", color=colors[name], markersize=4)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_yticks(
            range(len(names)), [name.replace("_", " ") for name in names], fontsize=7
        )
        ax.set_xscale("symlog", linthresh=0.05)
        # Explicit sparse ticks keep extreme persistence deltas from making the
        # automatic symlog locator print overlapping labels.
        tick_extent = {1: 10000, 5: 50000, 20: 100000}[h]
        ticks = [-tick_extent, 0, tick_extent]
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(x) for x in ticks])
        ax.set_title(f"h={h}; longest block")
        ax.grid(axis="x", alpha=0.25)
    axes[0].set_xlabel("Paired QLIKE difference; candidate - EWMA")
    fig.suptitle(
        f"Paired loss differences with familywise 95% intervals ({(len(MODEL_NAMES) - 1) * len(HORIZONS)} comparisons)"
    )
    fig.savefig(run_dir / "paired_loss_intervals.png", dpi=180)
    plt.close(fig)
    figures.append("paired_loss_intervals.png")

    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    if not shock.empty:
        x = np.arange(len(shock))
        width = 0.35
        ax.bar(
            x - width / 2,
            shock.top1_share_of_positive_delta,
            width,
            label="Largest gap share",
        )
        ax.bar(
            x + width / 2,
            shock.top5_share_of_positive_delta,
            width,
            label="Top-five gap share",
        )
        ax.set_xticks(
            x,
            [name.replace("_", " ") for name in shock.candidate],
            rotation=25,
            ha="right",
        )
        ax.set_ylabel("Share of total positive Ridge/model-minus-EWMA QLIKE gap")
    ax.set_title("h=1 paired-loss concentration stress diagnostic")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(run_dir / "loss_tail_concentration.png", dpi=180)
    plt.close(fig)
    figures.append("loss_tail_concentration.png")

    fig, axes = plt.subplots(
        3, 1, figsize=(11, 8), sharex=False, constrained_layout=True
    )
    for ax, h in zip(axes, HORIZONS):
        sub = predictions.loc[
            (predictions.horizon.eq(h)) & predictions.common_all_model_subset
        ].copy()
        fold3 = sub.loc[sub.fold_id.eq(sub.fold_id.max())].head(100)
        ax.plot(
            np.arange(len(fold3)),
            fold3.actual_variance,
            color="black",
            linewidth=1.3,
            label="realized variance",
        )
        for name in MODEL_NAMES:
            ax.plot(
                np.arange(len(fold3)),
                fold3[name],
                alpha=0.8,
                linewidth=0.8,
                label=name.replace("_", " "),
            )
        ax.set_title(f"h={h}; first 100 common origins in outer fold 3")
        ax.set_ylabel("Cumulative variance")
        ax.grid(alpha=0.2)
        if h == 1:
            ax.legend(fontsize=6, ncol=4)
    axes[-1].set_xlabel("Chronological forecast origin within fixed segment")
    fig.savefig(run_dir / "forecast_vs_realized_segment.png", dpi=180)
    plt.close(fig)
    figures.append("forecast_vs_realized_segment.png")

    fig, ax = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    for i, h in enumerate(HORIZONS):
        rows = (
            predictions.loc[predictions.horizon.eq(h)]
            .groupby("fold_id")
            .agg(
                total=("origin_index", "size"),
                common=("common_all_model_subset", "sum"),
            )
        )
        ax.bar(
            np.asarray(rows.index) + i * 0.22,
            rows.common,
            width=0.2,
            label=f"h={h} common",
        )
        ax.scatter(
            np.asarray(rows.index) + i * 0.22,
            rows.total,
            marker="_",
            color="black",
            s=100,
        )
    ax.set_xticks([1.22, 2.22, 3.22], ["Fold 1", "Fold 2", "Fold 3"])
    ax.set_ylabel("Rows; bars = common, black mark = eligible total")
    ax.set_title("Fold forecast coverage")
    ax.legend(fontsize=7)
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(run_dir / "fold_coverage.png", dpi=180)
    plt.close(fig)
    figures.append("fold_coverage.png")
    return figures


def _write_analysis_artifacts(
    run_dir: Path, protocol: dict, metrics: dict, folds: dict, predictions: pd.DataFrame
) -> None:
    cards_dir = run_dir / "model_cards"
    cards_dir.mkdir(exist_ok=True)
    for name in MODEL_NAMES:
        card = {
            "model_id": name,
            "classification": "UNVERIFIED_EXPLORATORY_REAL",
            "specification": protocol["models"][name],
            "forecast_information_cutoff": "completed source observations through row t only",
            "target": protocol["target"],
            "metrics_by_horizon": {
                f"h{h}": metrics[f"h{h}"]["model_metrics_common_subset"][name]
                for h in HORIZONS
            },
            "availability_by_horizon": {
                f"h{h}": metrics[f"h{h}"]["forecast_availability_rows"][name]
                for h in HORIZONS
            },
            "fold_fit_details": {
                h: [
                    {
                        "fold_id": row["fold_id"],
                        "train_rows": row["train_rows"],
                        "validation_rows": row["validation_rows"],
                        "purged_train_rows": row["purged_train_rows"],
                        "fit_or_tuning": row["garch"]
                        if name == "garch11_gaussian"
                        else {"selected_alpha": row["selected_alpha_fixed_panel"]}
                        if name == "fixed_panel_ridge"
                        else {"selected_alpha": row["selected_alpha_har"]}
                        if name == "har_daily_ridge"
                        else "fixed recipe; no fitted hyperparameter",
                    }
                    for row in rows
                ]
                for h, rows in folds.items()
            },
            "paired_qlike_vs_ewma": {
                f"h{h}": metrics["paired_comparisons"].get(f"h{h}:{name}")
                for h in HORIZONS
                if name != "ewma_094_variance"
            },
            "status": "exploratory adaptive-development diagnostic; not independent validation",
        }
        _write_json(cards_dir / f"{name}.json", card)
    catalog = {
        "fixed_panel": protocol["feature_cutoff"]["fixed_panel_lineage"],
        "har_panel": protocol["feature_cutoff"]["har_lineage"],
        "shared_max_source_index": "origin_index t",
        "preprocessing": "training-fold-only median imputation and standardization",
        "source": "real XAUUSD warehouse OHLC/close rows",
        "synthetic_empirical_rows": 0,
    }
    _write_json(run_dir / "feature_catalog.json", catalog)
    _write_json(
        run_dir / "fingerprints.json",
        {
            "dataset_sha256": protocol["dataset"]["sha256"],
            "split_fingerprint_sha256": protocol["split_fingerprint_sha256"],
            "protocol_sha256": _sha256((run_dir / "protocol.json").read_bytes()),
            "code_sha256_before_scoring": protocol["code_sha256_before_scoring"],
            "core_prediction_keys_sha256": {
                f"h{h}": metrics[f"h{h}"]["keys_common_sha256"] for h in HORIZONS
            },
        },
    )
    sensitivity = []
    for h in HORIZONS:
        data = predictions.loc[
            predictions.horizon.eq(h) & predictions.common_all_model_subset
        ]
        y = data.actual_variance.to_numpy(float)
        for floor in (1e-15, 1e-12, 1e-9, 1e-6):
            scores = {
                name: float(
                    np.mean(
                        np.log(np.maximum(data[name].to_numpy(float), floor))
                        + y / np.maximum(data[name].to_numpy(float), floor)
                    )
                )
                for name in MODEL_NAMES
            }
            winner = min(scores, key=scores.get)
            for name in MODEL_NAMES:
                sensitivity.append(
                    {
                        "horizon": h,
                        "forecast_floor": floor,
                        "model": name,
                        "qlike": scores[name],
                        "paired_delta_vs_ewma": scores[name]
                        - scores["ewma_094_variance"],
                        "lowest_qlike_model": winner,
                    }
                )
    _write_csv(pd.DataFrame(sensitivity), run_dir / "floor_sensitivity.csv")
    # Primary paired report has one row per model-horizon comparison and retains
    # all block-length uncertainty variants from the frozen family.
    paired_rows = []
    for key, item in metrics["paired_comparisons"].items():
        if key.endswith(":coverage"):
            continue
        for interval in item["bootstrap"]["intervals"]:
            paired_rows.append(
                {
                    "horizon": item["horizon"],
                    "candidate": item["candidate"],
                    "reference": item["reference"],
                    "n_common_rows": item["n_common_rows"],
                    "mean_delta": item["mean_delta"],
                    "median_delta": item["median_delta"],
                    "sd_delta": item["sd_delta"],
                    "standardized_mean_over_sd": item["standardized_mean_over_sd"],
                    "fraction_candidate_loss_greater": item[
                        "fraction_candidate_loss_greater"
                    ],
                    "fold_mean_deltas": json.dumps(item["fold_mean_deltas"]),
                    "block_length": interval["block_length"],
                    "ordinary_95_low": interval["ordinary_95_interval"][0],
                    "ordinary_95_high": interval["ordinary_95_interval"][1],
                    "familywise_95_low": interval[
                        f"familywise_bonferroni_95_interval_{(len(MODEL_NAMES) - 1) * len(HORIZONS)}_comparisons"
                    ][0],
                    "familywise_95_high": interval[
                        f"familywise_bonferroni_95_interval_{(len(MODEL_NAMES) - 1) * len(HORIZONS)}_comparisons"
                    ][1],
                    "bootstrap_replicates": item["bootstrap"]["replicates"],
                }
            )
    _write_csv(pd.DataFrame(paired_rows), run_dir / "paired_loss_report.csv")
    # Forecast and transformed-prediction clipping diagnostics. The saved
    # forecasts are already transformed and the strict inequalities reveal all
    # actual floor/ceiling hits without relying on rounded presentation.
    bounds = []
    for h in HORIZONS:
        data = predictions.loc[predictions.horizon.eq(h)]
        for name in MODEL_NAMES:
            values = data[name].to_numpy(float)
            bounds.append(
                {
                    "horizon": h,
                    "model": name,
                    "available_rows": int(np.isfinite(values).sum()),
                    "forecast_at_or_below_primary_floor": int((values <= FLOOR).sum()),
                    "forecast_at_or_above_exp10_ceiling": int(
                        (values >= np.exp(LOG_PREDICTION_CEILING)).sum()
                    ),
                    "minimum_forecast": float(np.nanmin(values)),
                    "maximum_forecast": float(np.nanmax(values)),
                }
            )
    _write_csv(pd.DataFrame(bounds), run_dir / "forecast_bounds.csv")


def _manifest(run_dir: Path) -> dict:
    files = {}
    for path in sorted(
        p for p in run_dir.rglob("*") if p.is_file() and p.name != "manifest.json"
    ):
        rel = path.relative_to(run_dir).as_posix()
        payload = path.read_bytes()
        files[rel] = {"bytes": len(payload), "sha256": _sha256(payload)}
    manifest = {"artifacts": files, "artifact_count": len(files)}
    _write_json(run_dir / "manifest.json", manifest)
    return manifest


def execute(run_dir: Path, expected_protocol_sha256: str) -> Path:
    run_dir = Path(run_dir)
    protocol_path = run_dir / "protocol.json"
    actual_hash = _sha256(protocol_path.read_bytes())
    if actual_hash != expected_protocol_sha256:
        raise ValueError("frozen protocol hash mismatch; do not score")
    protocol = _json(protocol_path)
    if protocol.get("status") != "FROZEN_BEFORE_SCORING":
        raise ValueError("protocol was not frozen before scoring")
    if _code_hashes() != protocol.get("code_sha256_before_scoring"):
        raise ValueError(
            "implementation changed after protocol freeze; freeze a new protocol before scoring"
        )
    gold, input_hash, metadata = _load_xau_from_warehouse()
    if input_hash != protocol["dataset"]["sha256"]:
        raise ValueError("warehouse snapshot changed after protocol freeze")
    predictions, fold_details = _fold_predictions(gold, protocol)
    summary, predictions, fold_rows, shock_rows = _audit_and_metrics(
        predictions, fold_details
    )
    _write_json(run_dir / "fold_metrics.json", fold_details)
    _write_json(run_dir / "model_metrics.json", summary)
    _write_csv(predictions, run_dir / "matched_predictions.csv")
    _write_csv(fold_rows, run_dir / "fold_metrics_common.csv")
    _write_csv(shock_rows, run_dir / "h1_shock_sensitivity.csv")
    paired_comparisons = summary["paired_comparisons"]
    paired = {
        "reference": "ewma_094_variance",
        "delta_definition": "candidate QLIKE - EWMA QLIKE; positive means candidate is worse",
        "comparison_count": (len(MODEL_NAMES) - 1) * len(HORIZONS),
        "familywise_correction": "Bonferroni 95% intervals across all primary model-horizon comparisons",
        "comparisons": {
            key: value
            for key, value in paired_comparisons.items()
            if not key.endswith(":coverage")
        },
        "coverage": {
            key: value
            for key, value in paired_comparisons.items()
            if key.endswith(":coverage")
        },
    }
    _write_json(run_dir / "paired_loss_intervals.json", paired)
    actual = predictions.actual_variance.to_numpy(float)
    for name in MODEL_NAMES:
        values = predictions[name].to_numpy(float)
        available = np.isfinite(values)
        if np.any(values[available] <= 0):
            raise ValueError(f"nonpositive {name} forecast")
        predictions.loc[:, f"qlike_loss_{name}"] = np.nan
        predictions.loc[available, f"qlike_loss_{name}"] = qlike_row_losses(
            actual[available], values[available]
        )
    _write_csv(predictions, run_dir / "row_losses.csv")
    _write_analysis_artifacts(run_dir, protocol, summary, fold_details, predictions)
    from quant.eda.phase15_3_independent_audit import run_independent_audit

    independent_audit = run_independent_audit(run_dir)
    figures = _save_figures(run_dir, predictions, summary, fold_rows, shock_rows)
    source_dir = run_dir / "source_snapshots"
    source_dir.mkdir(exist_ok=True)
    for name, source_path in _source_paths().items():
        payload = source_path.read_bytes()
        if _sha256(payload) != protocol["code_sha256_before_scoring"][name]:
            raise ValueError(
                f"source changed after freeze while preserving snapshot: {name}"
            )
        (source_dir / name).write_bytes(payload)
    run_summary = {
        "status": "SCORED_FAIR_CUTOFF_DEVELOPMENT_ONLY",
        "classification": "UNVERIFIED_EXPLORATORY_REAL",
        "validation": "NOT INDEPENDENTLY VALIDATED",
        "trading": "NOT FOR TRADING",
        "models_refit": True,
        "protocol_sha256": actual_hash,
        "input_sha256": input_hash,
        "input_metadata": metadata,
        "matched_rows_by_horizon": {
            h: summary[f"h{h}"]["common_all_model_rows"] for h in ("1", "5", "20")
        },
        "garch_unavailable_by_horizon": {
            h: summary[f"h{h}"]["garch_unavailable_rows"] for h in ("1", "5", "20")
        },
        "figures": figures,
        "code_sha256_at_execution": _code_hashes(),
        "independent_audit": independent_audit,
        "warnings": [
            "adaptive development data",
            "historical bar completion/PIT unverified",
            "overlapping h>1 targets",
            "no independent holdout",
        ],
    }
    _write_json(run_dir / "run_summary.json", run_summary)
    core_names = [
        "matched_predictions.csv",
        "row_losses.csv",
        "fold_metrics.json",
        "model_metrics.json",
        "fold_metrics_common.csv",
        "h1_shock_sensitivity.csv",
        "paired_loss_intervals.json",
        "paired_loss_report.csv",
        "floor_sensitivity.csv",
        "forecast_bounds.csv",
        "feature_catalog.json",
        "fingerprints.json",
        "independent_audit.json",
        *figures,
    ]
    core_names.extend(f"model_cards/{name}.json" for name in MODEL_NAMES)
    core_names.extend(f"source_snapshots/{name}" for name in _source_paths())
    core_hashes = {name: _sha256((run_dir / name).read_bytes()) for name in core_names}
    _write_json(
        run_dir / "reproducibility_core.json",
        {"protocol_sha256": actual_hash, "core_sha256": core_hashes},
    )
    _manifest(run_dir)
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("reports/figures"))
    parser.add_argument("--baseline-dir", type=Path, default=BASELINE_RUN)
    parser.add_argument(
        "--freeze-only",
        action="store_true",
        help="bind data/splits and write immutable protocol without model scoring",
    )
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--protocol-sha256")
    args = parser.parse_args()
    if args.freeze_only:
        path, digest = freeze_protocol(args.output_root, args.baseline_dir)
        print(f"run_dir={path}\nprotocol_sha256={digest}")
        return
    if not args.run_dir or not args.protocol_sha256:
        parser.error(
            "scoring requires --run-dir and the separately recorded --protocol-sha256"
        )
    print(execute(args.run_dir, args.protocol_sha256))


if __name__ == "__main__":
    main()
