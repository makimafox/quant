"""Development-only realized-variance baselines from the PostgreSQL warehouse.

Baseline-only by design: prior OHLC hypotheses are not reintroduced. The
source-use basis is user-asserted non-profit academic research, not independent
legal clearance or PIT verification.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from quant.eda.phase15_1_synthetic import (
    HORIZONS,
    _allocate_run_dir,
    _sha256,
    _write_json,
)
from quant.eda.phase15_1_synthetic import _cumulative_experiment_ledger
from quant.data.warehouse import query_postgres
from quant.eda.pipeline import _fit_garch11
from quant.eda.target_research import build_targets
from quant.models.evaluation import FROZEN_DEVELOPMENT_CUTOFF, create_nested_evaluation
from quant.models.volatility_baseline import (
    score_variance_forecasts,
    variance_baseline_forecasts,
)


SOURCE_BASIS = "USER_CLAIMED_NONPROFIT_ACADEMIC_RESEARCH_EXCEPTION"
BOOTSTRAP_REPLICATES = 1000
BOOTSTRAP_SEED = 151


def _load_xau_from_warehouse() -> tuple[pd.DataFrame, str, dict]:
    columns = [
        "trade_date",
        "symbol",
        "open",
        "high",
        "low",
        "close",
        "ohlc_valid",
        "source",
        "provider_symbol",
        "source_interval",
    ]
    frame = query_postgres(
        "SELECT trade_date, symbol, open, high, low, close, ohlc_valid, source, provider_symbol, source_interval "
        "FROM market_prices WHERE symbol = :symbol AND trade_date < :cutoff ORDER BY trade_date ASC",
        {"symbol": "XAUUSD", "cutoff": FROZEN_DEVELOPMENT_CUTOFF},
    )
    required = {
        "trade_date",
        "symbol",
        "open",
        "high",
        "low",
        "close",
        "ohlc_valid",
        "source",
        "provider_symbol",
        "source_interval",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"market input missing required columns: {sorted(missing)}")
    gold = frame.loc[frame["symbol"].astype(str).eq("XAUUSD")].copy()
    if gold.empty:
        raise ValueError("no XAUUSD rows found")
    if set(gold["source"].dropna().astype(str).str.lower()) != {"tradingview"}:
        raise ValueError("expected only TradingView-labeled XAUUSD records")
    if set(gold["provider_symbol"].dropna().astype(str)) != {"OANDA:XAUUSD"}:
        raise ValueError("provider symbol changed; stop and review source provenance")
    if set(gold["source_interval"].dropna().astype(str)) != {"1d"}:
        raise ValueError("input is not exclusively daily bars")
    gold["trade_date"] = pd.to_datetime(gold["trade_date"], errors="raise")
    if gold["trade_date"].duplicated().any():
        raise ValueError("duplicate XAUUSD date labels")
    gold = gold.sort_values("trade_date").reset_index(drop=True)
    if not gold["trade_date"].is_monotonic_increasing:
        raise ValueError("XAUUSD labels are not chronological")
    for col in ("open", "high", "low", "close"):
        gold[col] = pd.to_numeric(gold[col], errors="raise")
    ohlc = gold[["open", "high", "low", "close"]].to_numpy(dtype=float)
    coherent = (
        gold.low.to_numpy() <= np.minimum(gold.open.to_numpy(), gold.close.to_numpy())
    ) & (
        gold.high.to_numpy() >= np.maximum(gold.open.to_numpy(), gold.close.to_numpy())
    )
    if not np.isfinite(ohlc).all() or (ohlc <= 0).any() or not coherent.all():
        raise ValueError(
            "warehouse XAUUSD contains nonfinite, nonpositive, or incoherent OHLC rows"
        )
    if not gold["ohlc_valid"].fillna(False).astype(bool).all():
        raise ValueError("warehouse XAUUSD contains rows not marked OHLC-valid")
    canonical = gold[columns].copy()
    canonical["trade_date"] = canonical["trade_date"].astype(str)
    digest = _sha256(
        canonical.to_csv(
            index=False, lineterminator="\n", float_format="%.17g"
        ).encode()
    )
    metadata = {
        "table": "market_prices",
        "symbol": "XAUUSD",
        "query_filter": f"trade_date < {FROZEN_DEVELOPMENT_CUTOFF} (exclusive)",
        "row_count": len(gold),
        "date_start": gold.trade_date.min().date().isoformat(),
        "date_end": gold.trade_date.max().date().isoformat(),
        "source_labels": sorted(set(gold["source"].dropna().astype(str))),
        "provider_symbols": sorted(set(gold["provider_symbol"].dropna().astype(str))),
        "intervals": sorted(set(gold["source_interval"].dropna().astype(str))),
    }
    return gold, digest, metadata


def _benchmark(gold: pd.DataFrame) -> dict:
    dates = pd.DatetimeIndex(pd.to_datetime(gold["trade_date"], utc=True))
    close = pd.Series(gold["close"].to_numpy(dtype=float), index=dates)
    targets = build_targets(close, HORIZONS)
    returns = np.r_[np.nan, np.diff(np.log(close.to_numpy()))]
    daily_variance = np.square(returns)
    trailing20_daily_variance = (
        pd.Series(daily_variance).rolling(20, min_periods=20).mean().to_numpy()
    )
    output: dict[str, dict] = {}
    predictions: list[dict] = []
    for horizon in HORIZONS:
        end_dates = pd.DatetimeIndex(
            pd.Series(dates, index=np.arange(len(dates))).shift(-horizon)
        )
        y = np.square(
            targets[f"forward_realized_volatility_h{horizon}"].to_numpy(dtype=float)
        )
        cutoff = pd.Timestamp(FROZEN_DEVELOPMENT_CUTOFF)
        eligible = np.flatnonzero(
            (dates < cutoff) & (end_dates < cutoff) & np.isfinite(y)
        )
        nested = create_nested_evaluation(
            dates[eligible],
            dates[eligible],
            end_dates[eligible],
            horizon=horizon,
            development_cutoff=FROZEN_DEVELOPMENT_CUTOFF,
        )
        fold_records, actual_all, forecast_all = [], [], {}
        bootstrap_draws: dict[str, list[tuple[np.ndarray, int]]] = {}
        rng = np.random.default_rng(BOOTSTRAP_SEED + horizon)
        for outer_index, fold in enumerate(nested.outer_folds):
            train = np.asarray(fold.train_indices, dtype=int)
            valid = np.asarray(fold.evaluation_indices, dtype=int)
            origins = eligible[valid]
            forecasts = variance_baseline_forecasts(
                y[eligible[train]],
                [
                    daily_variance[: origin + 1][
                        np.isfinite(daily_variance[: origin + 1])
                    ]
                    for origin in origins
                ],
                horizon=horizon,
            )
            max_train_origin = int(eligible[train].max())
            training_returns = pd.Series(returns[: max_train_origin + 1]).dropna()
            fit_started = perf_counter()
            garch_fit, _ = _fit_garch11(training_returns)
            garch_fit_seconds = perf_counter() - fit_started
            if garch_fit.get("status") == "completed":
                garch_daily_state = np.full(len(returns), np.nan, dtype=float)
                sample_variance = float(training_returns.var(ddof=1))
                garch_daily_state[:2] = sample_variance
                mu = float(garch_fit["mean_return"])
                omega, alpha, beta = (
                    float(garch_fit[name]) for name in ("omega", "alpha_1", "beta_1")
                )
                for index in range(2, len(returns)):
                    garch_daily_state[index] = (
                        omega
                        + alpha * (returns[index - 1] - mu) ** 2
                        + beta * garch_daily_state[index - 1]
                    )
                garch_forecasts = []
                for origin in origins:
                    next_variance = (
                        omega
                        + alpha * (returns[origin] - mu) ** 2
                        + beta * garch_daily_state[origin]
                    )
                    cumulative = next_variance
                    for _ in range(1, horizon):
                        next_variance = omega + (alpha + beta) * next_variance
                        cumulative += next_variance
                    garch_forecasts.append(max(float(cumulative), 1e-12))
                forecasts["garch11_training_bic_selected"] = np.asarray(
                    garch_forecasts, dtype=float
                )
            actual = y[origins]
            metrics = score_variance_forecasts(actual, forecasts)
            reference = forecasts["training_mean_variance"]
            reference_loss = np.log(np.maximum(reference, 1e-12)) + actual / np.maximum(
                reference, 1e-12
            )
            block_length = max(horizon, int(np.ceil(len(actual) ** (1 / 3))))
            fold_bootstrap = {}
            for name, forecast in forecasts.items():
                if name == "training_mean_variance":
                    continue
                candidate_loss = np.log(
                    np.maximum(forecast, 1e-12)
                ) + actual / np.maximum(forecast, 1e-12)
                advantage = reference_loss - candidate_loss
                draws = np.empty(BOOTSTRAP_REPLICATES)
                blocks = int(np.ceil(len(actual) / block_length))
                for replicate in range(BOOTSTRAP_REPLICATES):
                    starts = rng.integers(0, len(actual), size=blocks)
                    indices = np.concatenate(
                        [
                            (start + np.arange(block_length)) % len(actual)
                            for start in starts
                        ]
                    )[: len(actual)]
                    draws[replicate] = float(advantage[indices].mean())
                bootstrap_draws.setdefault(name, []).append((draws, len(actual)))
                fold_bootstrap[name] = {
                    "reference": "training_mean_variance",
                    "mean_qlike_advantage_reference_minus_candidate": float(
                        advantage.mean()
                    ),
                    "block_length": block_length,
                    "interval_95pct": [
                        float(np.quantile(draws, 0.025)),
                        float(np.quantile(draws, 0.975)),
                    ],
                }
            fold_records.append(
                {
                    "fold": int(fold.fold),
                    "train_rows": int(len(train)),
                    "validation_rows": int(len(valid)),
                    "purged_train_rows": int(len(fold.purged_indices)),
                    "inner_folds": len(nested.inner_folds[outer_index]),
                    "metrics": metrics,
                    "paired_qlike_bootstrap_vs_training_mean": fold_bootstrap,
                    "garch_fit": (
                        {
                            "status": garch_fit.get("status"),
                            "distribution": garch_fit.get("distribution"),
                            "converged": garch_fit.get("converged"),
                            "reason": garch_fit.get("reason"),
                            "fit_seconds": float(garch_fit_seconds),
                        }
                    ),
                }
            )
            training_regime_values = trailing20_daily_variance[eligible[train]]
            training_regime_values = training_regime_values[
                np.isfinite(training_regime_values)
            ]
            regime_cut = float(np.quantile(training_regime_values, 0.75))
            validation_regime_values = trailing20_daily_variance[origins]
            regime_slices = {}
            for regime_name, mask in (
                ("lower_three_quartiles", validation_regime_values <= regime_cut),
                ("upper_quartile", validation_regime_values > regime_cut),
            ):
                regime_slices[regime_name] = {
                    "validation_rows": int(mask.sum()),
                    "training_only_threshold_trailing20_variance": regime_cut,
                    "metrics": score_variance_forecasts(
                        actual[mask],
                        {name: values[mask] for name, values in forecasts.items()},
                    )
                    if mask.any()
                    else {},
                }
            fold_records[-1]["training_only_regime_metrics"] = regime_slices
            for row, origin in enumerate(origins):
                item = {
                    "horizon": horizon,
                    "fold": int(fold.fold),
                    "origin_date": dates[origin].date().isoformat(),
                    "target_end_date": dates[origin + horizon].date().isoformat(),
                    "training_rows": len(train),
                    "actual_variance": float(actual[row]),
                }
                item.update(
                    {name: float(values[row]) for name, values in forecasts.items()}
                )
                predictions.append(item)
            actual_all.append(actual)
            for name, values in forecasts.items():
                forecast_all.setdefault(name, []).append(values)
        pooled = score_variance_forecasts(
            np.concatenate(actual_all),
            {name: np.concatenate(chunks) for name, chunks in forecast_all.items()},
        )
        pooled_bootstrap = {}
        for name, fold_draws in bootstrap_draws.items():
            combined = np.average(
                np.vstack([draws for draws, _ in fold_draws]),
                axis=0,
                weights=np.asarray([weight for _, weight in fold_draws], dtype=float),
            )
            pooled_bootstrap[name] = {
                "reference": "training_mean_variance",
                "mean_qlike_advantage_reference_minus_candidate": float(
                    np.average(
                        [
                            fold["paired_qlike_bootstrap_vs_training_mean"][name][
                                "mean_qlike_advantage_reference_minus_candidate"
                            ]
                            for fold in fold_records
                        ],
                        weights=[fold["validation_rows"] for fold in fold_records],
                    )
                ),
                "fold_stratified_interval_95pct": [
                    float(np.quantile(combined, 0.025)),
                    float(np.quantile(combined, 0.975)),
                ],
                "replicates_per_fold": BOOTSTRAP_REPLICATES,
                "block_lengths_by_fold": [
                    fold["paired_qlike_bootstrap_vs_training_mean"][name][
                        "block_length"
                    ]
                    for fold in fold_records
                ],
            }
        garch_failures = [
            fold
            for fold in fold_records
            if fold["garch_fit"].get("status") != "completed"
        ]
        if garch_failures:
            # Keep baseline coverage matched if any fold's optimizer fails.
            forecast_all.pop("garch11_training_bic_selected", None)
            bootstrap_draws.pop("garch11_training_bic_selected", None)
            pooled = score_variance_forecasts(
                np.concatenate(actual_all),
                {name: np.concatenate(chunks) for name, chunks in forecast_all.items()},
            )
            pooled_bootstrap.pop("garch11_training_bic_selected", None)
            for fold in fold_records:
                fold["metrics"].pop("garch11_training_bic_selected", None)
                fold["paired_qlike_bootstrap_vs_training_mean"].pop(
                    "garch11_training_bic_selected", None
                )
            for prediction in predictions:
                if prediction["horizon"] == horizon:
                    prediction.pop("garch11_training_bic_selected", None)
        output[str(horizon)] = {
            "outer_folds": fold_records,
            "pooled_metrics": pooled,
            "paired_qlike_bootstrap_vs_training_mean": pooled_bootstrap,
            "garch_status": "skipped_for_matched_coverage"
            if garch_failures
            else "completed_all_folds",
            "eligible_origins": int(len(eligible)),
            "target_units": "cumulative squared log returns; not annualized",
        }
    return {"folds": output, "predictions": predictions}


def _calibration_audit(predictions: list[dict]) -> dict:
    frame = pd.DataFrame(predictions)
    results = {}
    for horizon, group in frame.groupby("horizon", sort=True):
        actual_mean = float(group["actual_variance"].mean())
        forecasts = {}
        for name in [
            column
            for column in group.columns
            if column
            not in {
                "horizon",
                "fold",
                "origin_date",
                "target_end_date",
                "training_rows",
                "actual_variance",
            }
        ]:
            mean_prediction = float(group[name].mean())
            forecasts[name] = {
                "mean_forecast_variance": mean_prediction,
                "mean_realized_variance": actual_mean,
                "realized_to_forecast_mean_ratio": float(actual_mean / mean_prediction)
                if mean_prediction > 0
                else None,
            }
        results[str(int(horizon))] = {
            "origins": int(len(group)),
            "forecasts": forecasts,
        }
    return {
        "classification": "UNVERIFIED_EXPLORATORY_REAL",
        "definition": "pooled mean realized variance divided by pooled mean forecast variance",
        "interpretation": "descriptive calibration summary; no recalibration or selection",
        "horizons": results,
    }


def _distribution(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return {
        "count": int(values.size),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "q05": float(np.quantile(values, 0.05)),
        "median": float(np.median(values)),
        "q95": float(np.quantile(values, 0.95)),
        "max": float(values.max()),
        "zero_count": int(np.count_nonzero(values == 0.0)),
    }


def _target_audit(gold: pd.DataFrame) -> dict:
    dates = pd.DatetimeIndex(pd.to_datetime(gold.trade_date, utc=True))
    close = pd.Series(gold.close.to_numpy(dtype=float), index=dates)
    targets = build_targets(close, HORIZONS)
    result = {}
    for horizon in HORIZONS:
        rv = targets[f"forward_realized_volatility_h{horizon}"].to_numpy(dtype=float)
        valid = np.isfinite(rv)
        result[str(horizon)] = {
            "target": f"forward_realized_variance_h{horizon}",
            "formula": "sum_{j=1..h} log(close[t+j]/close[t+j-1])^2",
            "units": "cumulative squared log returns; not annualized",
            "origin_assumption": "after fully completed daily close at t; close time is unauthenticated",
            "endpoint": "observation row t+h",
            "valid_origins": int(valid.sum()),
            "unavailable_trailing_origins": int((~valid).sum()),
            "realized_volatility_distribution": _distribution(rv[valid]),
            "realized_variance_distribution": _distribution(np.square(rv[valid])),
        }
    return {
        "classification": "UNVERIFIED_EXPLORATORY_REAL",
        "targets": result,
        "interpretation": "Targets describe adaptive development data; not PIT or holdout evidence.",
    }


def _lag_sensitivity(gold: pd.DataFrame) -> dict:
    raw = np.square(
        np.log(gold.high.to_numpy(dtype=float) / gold.low.to_numpy(dtype=float))
    ) / (4 * np.log(2))
    mutated_high, mutated_low = (
        gold.high.to_numpy(dtype=float).copy(),
        gold.low.to_numpy(dtype=float).copy(),
    )
    cut = len(gold) // 2
    mutated_high[cut:] *= 1.1
    mutated_low[cut:] /= 1.1
    changed = np.square(np.log(mutated_high / mutated_low)) / (4 * np.log(2))
    origins = np.arange(len(gold))
    checks = []
    for lag in (1, 2, 3):
        before = pd.Series(raw).shift(lag).to_numpy()
        after = pd.Series(changed).shift(lag).to_numpy()
        uses_unchanged = origins - lag < cut
        matches = np.isclose(
            before[uses_unchanged], after[uses_unchanged], equal_nan=True
        )
        checks.append(
            {
                "lag_completed_bars": lag,
                "feature": "Parkinson single-bar variance contribution",
                "future_mutation_cut_row": cut,
                "origins_checked": int(uses_unchanged.sum()),
                "passed": bool(matches.all()),
                "passed_rows": int(matches.sum()),
                "candidate_scored": False,
                "claim_limit": "causal transformation check only; does not authenticate source availability",
            }
        )
    return {
        "classification": "UNVERIFIED_EXPLORATORY_REAL",
        "scored_feature_candidates": 0,
        "scenarios": checks,
    }


def _engineer_real_features(
    gold: pd.DataFrame,
) -> tuple[pd.DataFrame, dict, np.ndarray]:
    """Build a compact prior-bar feature panel; never score features against targets."""
    o = gold.open.to_numpy(dtype=float)
    h = gold.high.to_numpy(dtype=float)
    low = gold.low.to_numpy(dtype=float)
    c = gold.close.to_numpy(dtype=float)
    log_o, log_h, log_l, log_c = np.log(o), np.log(h), np.log(low), np.log(c)
    returns = np.r_[np.nan, np.diff(log_c)]
    squared_returns = np.square(returns)
    log_range = log_h - log_l
    log_body = log_c - log_o
    log_gap = np.r_[np.nan, log_o[1:] - log_c[:-1]]
    parkinson = np.square(log_range) / (4.0 * np.log(2.0))
    garman_klass = 0.5 * np.square(log_range) - (2.0 * np.log(2.0) - 1.0) * np.square(
        log_body
    )
    rogers_satchell = (log_h - log_c) * (log_h - log_o) + (log_l - log_c) * (
        log_l - log_o
    )
    squared = pd.Series(squared_returns)
    features = pd.DataFrame(
        {
            "abs_return_lag1": pd.Series(np.abs(returns)).shift(1),
            "squared_return_lag1": squared.shift(1),
            "parkinson_variance_lag1": pd.Series(parkinson).shift(1),
            "garman_klass_variance_lag1": pd.Series(garman_klass).shift(1),
            "rogers_satchell_variance_lag1": pd.Series(rogers_satchell).shift(1),
            "log_range_lag1": pd.Series(log_range).shift(1),
            "log_body_lag1": pd.Series(log_body).shift(1),
            "log_gap_lag1": pd.Series(log_gap).shift(1),
            "realized_variance_5_lag1": squared.rolling(5, min_periods=5)
            .mean()
            .shift(1),
            "realized_variance_20_lag1": squared.rolling(20, min_periods=20)
            .mean()
            .shift(1),
            "volatility_of_variance_20_lag1": squared.rolling(20, min_periods=20)
            .std(ddof=0)
            .shift(1),
            "ewma_variance_094_lag1": squared.ewm(
                alpha=1.0 - 0.94, adjust=False, min_periods=1
            )
            .mean()
            .shift(1),
        }
    )
    features.insert(
        0, "trade_date", pd.to_datetime(gold.trade_date).dt.strftime("%Y-%m-%d")
    )
    matrix = features.drop(columns="trade_date")
    corr = matrix.corr(method="spearman", min_periods=100)
    pairs = []
    for i, left in enumerate(corr.columns):
        for right in corr.columns[i + 1 :]:
            value = corr.loc[left, right]
            if np.isfinite(value) and abs(value) >= 0.95:
                pairs.append(
                    {
                        "feature_a": left,
                        "feature_b": right,
                        "spearman_rho": float(value),
                    }
                )
    catalog = {
        "classification": "UNVERIFIED_EXPLORATORY_REAL",
        "source": "actual XAUUSD rows queried from PostgreSQL warehouse market_prices",
        "feature_candidates_scored": 0,
        "feature_count": len(matrix.columns),
        "features": [
            {
                "id": name,
                "formula_or_definition": definition,
                "source_fields": fields,
                "availability": "shifted one completed observation; decision clock remains unauthenticated",
                "role": "descriptive engineering/causal alignment only; no predictive evaluation",
            }
            for name, definition, fields in [
                ("abs_return_lag1", "abs(log(C[t-1]/C[t-2]))", ["close"]),
                ("squared_return_lag1", "log(C[t-1]/C[t-2])^2", ["close"]),
                (
                    "parkinson_variance_lag1",
                    "log(H/L)^2/(4 ln 2) at t-1",
                    ["high", "low"],
                ),
                (
                    "garman_klass_variance_lag1",
                    "0.5 log(H/L)^2 - (2 ln 2 - 1) log(C/O)^2 at t-1",
                    ["open", "high", "low", "close"],
                ),
                (
                    "rogers_satchell_variance_lag1",
                    "log(H/C)log(H/O)+log(L/C)log(L/O) at t-1",
                    ["open", "high", "low", "close"],
                ),
                ("log_range_lag1", "log(H/L) at t-1", ["high", "low"]),
                ("log_body_lag1", "log(C/O) at t-1", ["open", "close"]),
                ("log_gap_lag1", "log(O[t-1]/C[t-2])", ["open", "close"]),
                (
                    "realized_variance_5_lag1",
                    "mean of five prior squared close returns, ending t-1",
                    ["close"],
                ),
                (
                    "realized_variance_20_lag1",
                    "mean of 20 prior squared close returns, ending t-1",
                    ["close"],
                ),
                (
                    "volatility_of_variance_20_lag1",
                    "population std of 20 prior squared close returns, ending t-1",
                    ["close"],
                ),
                (
                    "ewma_variance_094_lag1",
                    "EWMA of squared close returns with fixed lambda=.94, through t-1",
                    ["close"],
                ),
            ]
        ],
        "warmup_missing_rows": {
            name: int(matrix[name].isna().sum()) for name in matrix.columns
        },
        "redundancy_pairs_abs_spearman_at_least_0_95": pairs,
        "historical_overlap_warning": "Several definitions overlap prior Phase 9-12 close/range searches; this catalog is not a novelty claim or a candidate-selection batch.",
    }
    return features, catalog, corr.to_numpy(dtype=float)


def run_real_baseline_validation(
    output_root: str | Path = "reports/figures", *, now: datetime | None = None
) -> Path:
    run_started = perf_counter()
    run = _allocate_run_dir(Path(output_root), now)
    gold, input_hash, data_metadata = _load_xau_from_warehouse()
    ledger = _cumulative_experiment_ledger() + [
        {
            "phase": "15.1-real-baseline",
            "family": "daily XAU forward realized-variance baseline benchmark",
            "recorded_outcome": "baseline-only development evaluation; no predictive feature candidate scored",
            "candidate_count": 0,
            "baseline_configuration_count": len(HORIZONS) * 6,
            "comparison_count": len(HORIZONS) * 5,
            "comparison_scope": "15 descriptive QLIKE contrasts of each non-mean baseline against training mean; not candidate-feature hypothesis tests",
            "source_use_basis_claim": SOURCE_BASIS,
            "interpretation": "user-asserted non-profit academic research use; rights status not independently adjudicated; not independent validation",
        }
    ]
    ledger_path = run / "experiment_ledger.jsonl"
    ledger_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in ledger)
    )
    ledger_hash = _sha256(ledger_path.read_bytes())
    # Freeze all choices before the first target/forecast/metric calculation.
    protocol = {
        "status": "FROZEN_BEFORE_SCORING",
        "classification": "UNVERIFIED_EXPLORATORY_REAL",
        "source_basis_claim": SOURCE_BASIS,
        "source_basis_status": "user assertion; not independently adjudicated legal advice",
        "input_source": "PostgreSQL data warehouse table market_prices, symbol XAUUSD",
        "warehouse_query_filter": data_metadata["query_filter"],
        "input_sha256": input_hash,
        "cumulative_experiment_ledger_sha256": ledger_hash,
        "source_metadata": "TradingView-labeled OANDA:XAUUSD daily bars; source/session availability unauthenticated",
        "prediction_origin": "after fully completed bar at t; this is a modeling assumption, not a verified historical clock",
        "development_cutoff_exclusive_utc": FROZEN_DEVELOPMENT_CUTOFF,
        "horizons_observations": list(HORIZONS),
        "target": "sum of next h squared close-to-close log returns; cumulative, not annualized",
        "features_scored": [],
        "candidate_hypotheses_scored": 0,
        "folds": {
            "outer": 3,
            "inner_per_outer": 2,
            "type": "expanding chronological walk-forward",
            "inner_folds_used_for_tuning": False,
        },
        "purging": "remove training labels whose closed outcome interval intersects evaluation intervals",
        "baselines": [
            "training_mean_variance",
            "training_median_variance",
            "last_daily_variance_persistence",
            "rolling_daily_variance_20",
            "ewma_daily_variance_decay_0.94",
            "training-only BIC-selected Gaussian/Student-t GARCH(1,1), analytic h-step cumulative variance",
        ],
        "metrics": ["QLIKE", "RMSE", "MAE"],
        "feature_engineering": "12 one-bar-lagged features are constructed from real warehouse OHLC/close rows for descriptive diagnostics only; no feature-outcome comparison or feature selection",
        "regime_diagnostics": "trailing 20-observation squared-return mean; upper quartile threshold learned on each outer training fold only",
        "uncertainty": {
            "method": "paired circular moving-block bootstrap within each outer fold; combine fold draws with validation-row weights",
            "replicates_per_fold": BOOTSTRAP_REPLICATES,
            "block_length": "max(horizon, ceil(n_validation^(1/3)))",
            "seed": BOOTSTRAP_SEED,
            "multiplicity_adjusted": False,
            "interpretation": "descriptive intervals only; no selection or confirmatory claim",
        },
        "lag_policy": "baselines use daily return history through each origin; prior OHLC hypotheses are not rescored",
        "interpretation": "adaptive development baseline evidence only; not verified PIT, independent validation, or trading evidence",
        "code_sha256": {
            "phase15_1_real_baseline.py": _sha256(Path(__file__).read_bytes()),
            "volatility_baseline.py": _sha256(
                Path(
                    __import__(
                        "quant.models.volatility_baseline", fromlist=["__file__"]
                    ).__file__
                ).read_bytes()
            ),
            "pipeline.py": _sha256(
                Path(
                    __import__("quant.eda.pipeline", fromlist=["__file__"]).__file__
                ).read_bytes()
            ),
        },
    }
    protocol_path = run / "frozen_protocol.json"
    _write_json(protocol_path, protocol)
    protocol_hash = _sha256(protocol_path.read_bytes())
    protocol_path.chmod(0o444)

    result = _benchmark(gold)
    predictions = result.pop("predictions")
    _write_json(run / "fold_metrics.json", result)
    pd.DataFrame(predictions).to_csv(
        run / "fold_predictions.csv", index=False, float_format="%.17g"
    )
    _write_json(run / "calibration.json", _calibration_audit(predictions))
    _write_json(
        run / "regime_metrics.json",
        {
            "classification": "UNVERIFIED_EXPLORATORY_REAL",
            "method": "per-outer-fold Q75 of trailing-20 daily variance learned from training origins only",
            "interpretation": "descriptive error slices; not an additional candidate search",
            "horizons": {
                horizon: [
                    {
                        "fold": fold["fold"],
                        "regimes": fold["training_only_regime_metrics"],
                    }
                    for fold in item["outer_folds"]
                ]
                for horizon, item in result["folds"].items()
            },
        },
    )
    _write_json(
        run / "data_audit.json",
        {
            "source": "PostgreSQL warehouse market_prices XAUUSD rows; TradingView source label preserved",
            "source_use_basis_claim": SOURCE_BASIS,
            "input_source": data_metadata,
            "input_sha256": input_hash,
            "rows": int(len(gold)),
            "date_start": gold.trade_date.min().date().isoformat(),
            "date_end": gold.trade_date.max().date().isoformat(),
            "ohlc_valid_true_rows": int(
                gold.ohlc_valid.fillna(False).astype(bool).sum()
            ),
            "ohlc_nonfinite_rows": int(
                (
                    ~np.isfinite(
                        gold[["open", "high", "low", "close"]].to_numpy(dtype=float)
                    ).all(axis=1)
                ).sum()
            ),
            "duplicate_date_labels": int(gold.trade_date.duplicated().sum()),
            "ohlc_ordering_violations": int(
                (
                    (gold.low > gold[["open", "close"]].min(axis=1))
                    | (gold.high < gold[["open", "close"]].max(axis=1))
                    | (gold.low <= 0)
                    | (gold.high <= 0)
                    | (gold.close <= 0)
                ).sum()
            ),
            "bar_completion_and_known_at": "UNKNOWN; not verified PIT",
            "interpretation": "descriptive input checks; row dates establish ordering only",
        },
    )
    targets = _target_audit(gold)
    lags = _lag_sensitivity(gold)
    feature_panel, feature_catalog, feature_corr = _engineer_real_features(gold)
    _write_json(run / "target_diagnostics.json", targets)
    _write_json(run / "lag_sensitivity.json", lags)
    feature_panel.to_csv(
        run / "real_feature_panel.csv", index=False, float_format="%.17g"
    )
    _write_json(run / "feature_catalog.json", feature_catalog)
    feature_names = feature_panel.columns[1:].tolist()
    corr_matrix = pd.DataFrame(feature_corr, index=feature_names, columns=feature_names)
    _write_json(
        run / "feature_redundancy.json",
        {
            "method": "Spearman correlation on chronological development observations; feature-only, no target used",
            "threshold_abs_rho": 0.95,
            "pairs": feature_catalog["redundancy_pairs_abs_spearman_at_least_0_95"],
            "interpretation": "descriptive redundancy only; no features pruned or selected",
        },
    )
    _write_json(
        run / "fold_coverage.json",
        {
            h: [
                {
                    key: fold[key]
                    for key in (
                        "fold",
                        "train_rows",
                        "validation_rows",
                        "purged_train_rows",
                        "inner_folds",
                    )
                }
                for fold in item["outer_folds"]
            ]
            for h, item in result["folds"].items()
        },
    )
    cards = run / "model_cards"
    cards.mkdir()
    for horizon, item in result["folds"].items():
        for name, pooled in item["pooled_metrics"].items():
            _write_json(
                cards / f"h{horizon}_{name}.json",
                {
                    "classification": "UNVERIFIED_EXPLORATORY_REAL",
                    "warning": "NOT VERIFIED PIT / NOT INDEPENDENTLY VALIDATED / NOT FOR TRADING",
                    "source_use_basis_claim": SOURCE_BASIS,
                    "model_or_baseline": name,
                    "horizon_observations": int(horizon),
                    "target_units": "cumulative squared log returns; not annualized",
                    "fold_metrics": [
                        {"fold": fold["fold"], "metrics": fold["metrics"][name]}
                        for fold in item["outer_folds"]
                    ],
                    "pooled_metrics": pooled,
                    "paired_qlike_bootstrap_vs_training_mean": item[
                        "paired_qlike_bootstrap_vs_training_mean"
                    ].get(name),
                    "candidate_feature": False,
                },
            )
    plots = run / "plots"
    plots.mkdir()
    dates = pd.DatetimeIndex(pd.to_datetime(gold.trade_date))
    close = gold.close.to_numpy(dtype=float)
    returns = np.diff(np.log(close), prepend=np.log(close[0]))
    rv_targets = build_targets(
        pd.Series(
            close, index=pd.DatetimeIndex(pd.to_datetime(gold.trade_date, utc=True))
        ),
        HORIZONS,
    )
    target_fig, target_axes = plt.subplots(
        1, 3, figsize=(12, 3.5), constrained_layout=True
    )
    for ax, horizon in zip(target_axes, HORIZONS):
        vals = rv_targets[f"forward_realized_volatility_h{horizon}"].dropna().to_numpy()
        ax.hist(vals, bins=35, color="#4472C4", alpha=0.85)
        ax.set_title(f"h={horizon} forward RV")
        ax.set_xlabel("root sum squared log returns")
    target_axes[0].set_ylabel("Count")
    target_fig.suptitle("XAUUSD development target distributions — exploratory only")
    target_fig.savefig(plots / "target_distributions.png", dpi=130)
    plt.close(target_fig)

    rolling_rv20 = (
        pd.Series(np.square(returns)).rolling(20, min_periods=20).mean().pow(0.5)
    )
    vol_fig, vol_axes = plt.subplots(
        2, 1, figsize=(10, 5), sharex=True, constrained_layout=True
    )
    vol_axes[0].plot(dates, returns, linewidth=0.6)
    vol_axes[0].set_ylabel("Daily log return")
    vol_axes[1].plot(dates, rolling_rv20, color="#C0504D", linewidth=0.8)
    vol_axes[1].set_ylabel("Trailing 20-observation RV")
    vol_axes[1].set_xlabel("Source session label")
    vol_fig.suptitle("XAUUSD descriptive volatility panel — source times unverified")
    vol_fig.savefig(plots / "volatility_panel.png", dpi=130)
    plt.close(vol_fig)

    baseline_names = list(result["folds"][str(HORIZONS[0])]["pooled_metrics"])
    label_map = {
        "training_mean_variance": "Train mean",
        "training_median_variance": "Train median",
        "last_daily_variance_persistence": "Last obs × h",
        "rolling_daily_variance": "Rolling 20 × h",
        "ewma_daily_variance": "EWMA × h",
        "garch11_training_bic_selected": "GARCH(1,1)",
    }
    metric_fig, metric_axes = plt.subplots(
        1, 3, figsize=(14, 4), constrained_layout=True
    )
    qlike = {}
    for ax, horizon in zip(metric_axes, HORIZONS):
        values = [
            result["folds"][str(horizon)]["pooled_metrics"][name]["qlike"]
            for name in baseline_names
        ]
        qlike[str(horizon)] = dict(zip(baseline_names, values))
        plotted = ax.bar(
            [label_map[name] for name in baseline_names], np.clip(values, -10, 10)
        )
        ax.set_ylim(-10, 10)
        ax.set_title(f"h={horizon}")
        ax.tick_params(axis="x", labelrotation=22)
        for bar, value in zip(plotted, values):
            if abs(value) > 10:
                ax.annotate(
                    f"{value:.2g}",
                    (bar.get_x() + bar.get_width() / 2, np.sign(value) * 8.3),
                    ha="center",
                    va="bottom" if value > 0 else "top",
                    fontsize=7,
                )
    metric_axes[0].set_ylabel("QLIKE (display clipped at ±10; exact values in JSON)")
    metric_fig.suptitle("XAUUSD adaptive development variance baselines")
    metric_fig.savefig(plots / "baseline_qlike.png", dpi=130)
    plt.close(metric_fig)
    _write_json(
        run / "figure_data.json",
        {
            "classification": "UNVERIFIED_EXPLORATORY_REAL",
            "qlike_by_horizon": qlike,
            "display_clip": [-10, 10],
            "exact_metrics_artifact": "fold_metrics.json",
        },
    )
    fig, ax = plt.subplots(figsize=(10, 8), constrained_layout=True)
    image = ax.imshow(
        corr_matrix.to_numpy(), vmin=-1, vmax=1, cmap="coolwarm", aspect="auto"
    )
    ax.set_xticks(
        np.arange(len(feature_names)),
        feature_names,
        rotation=70,
        ha="right",
        fontsize=7,
    )
    ax.set_yticks(np.arange(len(feature_names)), feature_names, fontsize=7)
    ax.set_title(
        "Real warehouse features: Spearman redundancy map\nNo target correlations or feature selection"
    )
    fig.colorbar(image, ax=ax, label="Spearman rho")
    fig.savefig(plots / "feature_redundancy.png", dpi=140)
    plt.close(fig)
    _write_json(
        run / "run_summary.json",
        {
            "run_id": run.name,
            "classification": "UNVERIFIED_EXPLORATORY_REAL",
            "status": "BASELINE_ONLY_DEVELOPMENT_EVIDENCE",
            "warning": "NOT VERIFIED PIT; NOT INDEPENDENTLY VALIDATED; NOT FOR TRADING",
            "source_use_basis_claim": SOURCE_BASIS,
            "input_sha256": input_hash,
            "protocol_sha256": protocol_hash,
            "cumulative_experiment_ledger_sha256": ledger_hash,
            "rows": len(gold),
            "candidate_features_scored": 0,
            "horizons": list(HORIZONS),
            "selected_features": [],
            "verified_pit": False,
            "independently_validated": False,
            "trading_ready": False,
            "fold_metrics": "fold_metrics.json",
            "predictions": "fold_predictions.csv",
            "experiment_ledger_records": len(ledger),
            "input_source": data_metadata,
            "elapsed_seconds": perf_counter() - run_started,
        },
    )
    manifest = {}
    for path in sorted(run.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            payload = path.read_bytes()
            manifest[str(path.relative_to(run))] = {
                "bytes": len(payload),
                "sha256": _sha256(payload),
            }
    _write_json(
        run / "manifest.json",
        {
            "classification": "UNVERIFIED_EXPLORATORY_REAL",
            "input_sha256": input_hash,
            "protocol_sha256": protocol_hash,
            "cumulative_experiment_ledger_sha256": ledger_hash,
            "artifacts": manifest,
        },
    )
    return run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default="reports/figures")
    args = parser.parse_args(argv)
    run = run_real_baseline_validation(args.output_root)
    print(
        json.dumps(
            {
                "event": "phase15_1_real_baseline_complete",
                "run_dir": str(run),
                "classification": "UNVERIFIED_EXPLORATORY_REAL",
                "features_scored": 0,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
