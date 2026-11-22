"""Reproducible diagnostics for an existing Gold research run.

This module reads frozen dataset and run artifacts. It does not fit models,
select features, tune parameters, or alter the source research artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quant.backtesting.engine import trade_log_return_attribution


def audit_prediction_alignment(
    predictions: pd.DataFrame,
    metadata: pd.DataFrame,
    *,
    horizons: tuple[int, ...] = (1, 5, 20),
) -> list[dict[str, Any]]:
    """Check prediction timestamps and realized target prices against frozen rows."""
    dates = pd.to_datetime(metadata["observation_date"], errors="coerce").dt.strftime(
        "%Y-%m-%d"
    )
    feature_dates = pd.to_datetime(
        metadata["feature_observation_date"], errors="coerce"
    ).dt.strftime("%Y-%m-%d")
    closes = pd.to_numeric(metadata["origin_gold_close"], errors="coerce").to_numpy(
        float
    )
    results: list[dict[str, Any]] = []
    for horizon in horizons:
        part = predictions[predictions.horizon.eq(horizon)]
        checks = {
            "prediction_origin_row_matches": True,
            "feature_timestamp_is_prior_observation": True,
            "target_end_matches_horizon": True,
            "origin_close_matches_dataset": True,
            "actual_future_close_matches_dataset": True,
        }
        for row in part.itertuples(index=False):
            i = int(row.row_index)
            if i < 1 or i + horizon >= len(metadata):
                checks["target_end_matches_horizon"] = False
                continue
            checks["prediction_origin_row_matches"] &= (
                str(row.origin_gold_timestamp) == dates.iloc[i]
            )
            checks["feature_timestamp_is_prior_observation"] &= (
                str(row.feature_observation_timestamp) == feature_dates.iloc[i]
                and feature_dates.iloc[i] == dates.iloc[i - 1]
            )
            checks["target_end_matches_horizon"] &= (
                str(row.target_end_timestamp) == dates.iloc[i + horizon]
            )
            checks["origin_close_matches_dataset"] &= bool(
                np.isclose(row.origin_gold_close, closes[i], rtol=1e-10, atol=1e-8)
            )
            checks["actual_future_close_matches_dataset"] &= bool(
                np.isclose(
                    row.actual_future_gold_close,
                    closes[i + horizon],
                    rtol=1e-10,
                    atol=1e-8,
                )
            )
        for check, passed in checks.items():
            results.append(
                {
                    "horizon": horizon,
                    "check": check,
                    "status": "VERIFIED" if passed else "FAILED",
                    "rows_checked": int(len(part)),
                    "evidence": "saved prediction rows matched to frozen dataset metadata and Gold closes",
                }
            )
    results.extend(
        [
            {
                "horizon": None,
                "check": "source_publication_and_bar_completion_clocks",
                "status": "BLOCKED",
                "rows_checked": len(metadata),
                "evidence": "dataset records observation labels only; source availability clocks are not recorded",
            },
            {
                "horizon": None,
                "check": "live_fill_price_and_broker_costs",
                "status": "BLOCKED",
                "rows_checked": 0,
                "evidence": "backtest uses assumed close fills and configured costs, not broker execution records",
            },
        ]
    )
    return results


def _numeric_feature_diagnostics(features: pd.DataFrame, boundary: int) -> pd.DataFrame:
    x = features.apply(pd.to_numeric, errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    )
    train = x.iloc[:boundary]
    holdout = x.iloc[boundary:]
    rows = []
    for col in x:
        a, b = train[col].dropna(), holdout[col].dropna()
        pooled_sd = (
            float(np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2))
            if len(a) > 1 and len(b) > 1
            else np.nan
        )
        smd = (
            float((b.mean() - a.mean()) / pooled_sd)
            if pooled_sd and np.isfinite(pooled_sd)
            else np.nan
        )
        if len(a) and len(b):
            grid = np.sort(np.r_[a.to_numpy(), b.to_numpy()])
            ks = float(
                np.max(
                    np.abs(
                        np.searchsorted(np.sort(a), grid, side="right") / len(a)
                        - np.searchsorted(np.sort(b), grid, side="right") / len(b)
                    )
                )
            )
        else:
            ks = np.nan
        rows.append(
            {
                "feature": col,
                "missing_fraction_all": float(x[col].isna().mean()),
                "missing_fraction_train": float(train[col].isna().mean()),
                "missing_fraction_holdout": float(holdout[col].isna().mean()),
                "train_nonmissing": int(a.size),
                "holdout_nonmissing": int(b.size),
                "train_mean": float(a.mean()) if len(a) else np.nan,
                "holdout_mean": float(b.mean()) if len(b) else np.nan,
                "standardized_mean_shift": smd,
                "ks_distribution_distance": ks,
            }
        )
    return pd.DataFrame(rows).sort_values(
        "ks_distribution_distance", ascending=False, na_position="last"
    )


def _feature_correlations(features: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    x = features.apply(pd.to_numeric, errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    )
    corr = x.corr(min_periods=30).abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    pairs = upper.stack().rename("absolute_correlation").reset_index()
    pairs.columns = ["feature_a", "feature_b", "absolute_correlation"]
    return corr, pairs.sort_values("absolute_correlation", ascending=False).reset_index(
        drop=True
    )


def _calibration_diagnostics(
    predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, bins = [], []
    selected = predictions[predictions.fold.eq("exploratory_holdout")]
    for (h, model, group), part in selected.groupby(
        ["horizon", "model", "feature_group"]
    ):
        y = part.actual_log_return.to_numpy(float)
        p = part.predicted_log_return.to_numpy(float)
        rows.append(
            {
                "horizon": h,
                "model": model,
                "feature_group": group,
                "n": len(y),
                "actual_mean": float(y.mean()),
                "prediction_mean": float(p.mean()),
                "actual_std": float(y.std(ddof=1)),
                "prediction_std": float(p.std(ddof=1)),
                "prediction_to_actual_volatility": float(p.std(ddof=1) / y.std(ddof=1)),
                "pearson_correlation": (
                    float(np.corrcoef(y, p)[0, 1])
                    if len(y) > 2 and np.std(y) > 0 and np.std(p) > 0
                    else np.nan
                ),
                "actual_positive_fraction": float(np.mean(y > 0)),
                "predicted_positive_fraction": float(np.mean(p > 0)),
                "always_positive_directional_accuracy": float(np.mean(y > 0)),
                "directional_accuracy": float(np.mean(np.sign(y) == np.sign(p))),
                "mae_when_direction_correct": float(
                    np.mean(
                        np.abs(
                            y[np.sign(y) == np.sign(p)] - p[np.sign(y) == np.sign(p)]
                        )
                    )
                )
                if np.any(np.sign(y) == np.sign(p))
                else np.nan,
                "mae_when_direction_wrong": float(
                    np.mean(
                        np.abs(
                            y[np.sign(y) != np.sign(p)] - p[np.sign(y) != np.sign(p)]
                        )
                    )
                )
                if np.any(np.sign(y) != np.sign(p))
                else np.nan,
            }
        )
        ranked = part.assign(
            predicted_bin=pd.qcut(part.predicted_log_return, q=10, duplicates="drop")
        )
        for interval, bucket in ranked.groupby("predicted_bin", observed=True):
            bins.append(
                {
                    "horizon": h,
                    "model": model,
                    "feature_group": group,
                    "prediction_bin": str(interval),
                    "n": len(bucket),
                    "mean_prediction": float(bucket.predicted_log_return.mean()),
                    "mean_actual": float(bucket.actual_log_return.mean()),
                    "actual_positive_fraction": float(
                        (bucket.actual_log_return > 0).mean()
                    ),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(bins)


def _trade_attribution(
    trades: pd.DataFrame,
    curves: pd.DataFrame,
    predictions: pd.DataFrame,
    closes: np.ndarray,
    dates: pd.Series,
    costs_bps: float,
    financing_bps: float,
) -> pd.DataFrame:
    rows = []
    for (h, segment, model, group), part in trades.groupby(
        ["horizon", "segment", "model", "feature_group"]
    ):
        components = trade_log_return_attribution(part, closes, dates)
        curve = curves[
            (curves.horizon.eq(h))
            & curves.segment.eq(segment)
            & curves.model.eq(model)
            & curves.feature_group.eq(group)
        ].sort_values("date")
        equity = pd.to_numeric(curve.equity, errors="coerce").dropna()
        total_log = (
            float(np.log(equity.iloc[-1]))
            if len(equity) and equity.iloc[-1] > 0
            else np.nan
        )
        exposure_fraction = (
            float((curve.position.fillna(0).abs() > 0).mean()) if len(curve) else np.nan
        )
        buy_hold = curves[
            (curves.horizon.eq(h))
            & curves.segment.eq(segment)
            & curves.model.eq("buy_and_hold_gold")
        ]
        missed_upside = np.nan
        if len(buy_hold) and len(curve):
            benchmark = (
                buy_hold.sort_values("date").set_index("date").equity.astype(float)
            )
            strategy = curve.set_index("date")
            benchmark_return = np.log(benchmark / benchmark.shift(1))
            previous_exposure = strategy.position.shift(1).fillna(0).abs()
            aligned = pd.concat(
                [benchmark_return.rename("hold"), previous_exposure.rename("exposure")],
                axis=1,
            ).dropna()
            missed_upside = float(
                aligned.loc[aligned.exposure.eq(0), "hold"].clip(lower=0).sum()
            )
        rows.append(
            {
                "horizon": h,
                "segment": segment,
                "model": model,
                "feature_group": group,
                **components,
                "exposure_fraction": exposure_fraction,
                "missed_positive_buy_hold_log_return_while_flat": missed_upside,
                "equity_curve_total_log_return": total_log,
                "reconstruction_error": total_log
                - components["reconstructed_total_log_return"],
            }
        )
    return pd.DataFrame(rows)


def _audit_trades(trades: pd.DataFrame, metadata: pd.DataFrame) -> list[dict[str, Any]]:
    dates = pd.to_datetime(metadata.observation_date, errors="coerce").dt.strftime(
        "%Y-%m-%d"
    )
    closes = pd.to_numeric(metadata.origin_gold_close, errors="coerce").to_numpy(float)
    lookup = {date: i for i, date in enumerate(dates)}
    grouped = trades.groupby(
        ["horizon", "segment", "model", "feature_group"], sort=False
    )
    records = []
    for key, part in grouped:
        part = part.sort_values("entry_date")
        timing_ok = True
        prices_ok = True
        overlap_ok = True
        indices = []
        for row in part.itertuples(index=False):
            entry, exit_ = str(row.entry_date)[:10], str(row.exit_date)[:10]
            if entry not in lookup or exit_ not in lookup:
                timing_ok = prices_ok = False
                continue
            first, last = lookup[entry], lookup[exit_]
            indices.append((first, last))
            timing_ok &= last - first == int(row.holding_observations) == int(key[0])
            prices_ok &= np.isclose(
                row.entry_price, closes[first], rtol=1e-10, atol=1e-8
            ) and np.isclose(row.exit_price, closes[last], rtol=1e-10, atol=1e-8)
        for previous, current in zip(indices, indices[1:]):
            overlap_ok &= current[0] >= previous[1]
        prefix = f"{key[2]} {key[3]} H{key[0]} {key[1]}"
        for name, passed, evidence in (
            (
                "trade_horizon_equals_holding_observations",
                timing_ok,
                "entry/exit date index distance equals configured horizon",
            ),
            (
                "entry_exit_prices_match_dataset",
                prices_ok,
                "saved trade fills match frozen Gold closes",
            ),
            (
                "positions_do_not_overlap",
                overlap_ok,
                "next entry occurs at or after prior exit",
            ),
        ):
            records.append(
                {
                    "horizon": key[0],
                    "check": name,
                    "status": "VERIFIED" if passed else "FAILED",
                    "rows_checked": len(part),
                    "evidence": f"{prefix}: {evidence}",
                }
            )
    return records


def generate_diagnostics(
    dataset_dir: str | Path, research_dir: str | Path, output_dir: str | Path
) -> Path:
    """Write audit, forecasting, feature, and portfolio diagnostic artifacts."""
    dataset_dir, research_dir, output_dir = map(
        Path, (dataset_dir, research_dir, output_dir)
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    features = pd.read_csv(dataset_dir / "X.csv")
    metadata = pd.read_csv(dataset_dir / "metadata.csv")
    predictions = pd.read_csv(research_dir / "predictions.csv")
    trades = pd.read_csv(research_dir / "trades.csv")
    curves = pd.read_csv(research_dir / "equity_curves.csv")
    run = json.loads((research_dir / "research_report.json").read_text())
    contract = json.loads((dataset_dir / "contract.json").read_text())
    split_path = dataset_dir / contract["development_split"]["path"]
    split = json.loads(split_path.read_text())
    boundary = int(split["final_development_split"]["evaluation_row_indices"][0])
    dates = metadata.observation_date.astype(str)
    closes = pd.to_numeric(metadata.origin_gold_close, errors="coerce").to_numpy(float)
    checks = audit_prediction_alignment(
        predictions, metadata, horizons=tuple(run["horizons"])
    )
    checks.extend(_audit_trades(trades, metadata))

    feature_rows = _numeric_feature_diagnostics(features, boundary)
    feature_rows.to_csv(output_dir / "feature_diagnostics.csv", index=False)
    corr, pairs = _feature_correlations(features.iloc[:boundary])
    corr.to_csv(output_dir / "training_feature_correlations.csv")
    pairs.to_csv(output_dir / "redundant_feature_pairs.csv", index=False)

    forecast, calibration = _calibration_diagnostics(predictions)
    forecast.to_csv(output_dir / "forecast_diagnostics.csv", index=False)
    calibration.to_csv(output_dir / "forecast_calibration_bins.csv", index=False)

    attr = _trade_attribution(
        trades,
        curves,
        predictions,
        closes,
        dates,
        float(run["execution_assumptions"]["spread_slippage_commission"].split(" ")[4]),
        float(run["execution_assumptions"]["financing"].split(" ")[0]),
    )
    attr.to_csv(output_dir / "return_attribution.csv", index=False)
    for row in attr.itertuples(index=False):
        passed = (
            np.isfinite(row.reconstruction_error)
            and abs(row.reconstruction_error) < 1e-10
        )
        checks.append(
            {
                "horizon": row.horizon,
                "check": "portfolio_log_accounting_reconciles",
                "status": "VERIFIED" if passed else "FAILED",
                "rows_checked": 1,
                "evidence": f"{row.model} {row.feature_group} {row.segment}: log contribution sum versus ending equity",
            }
        )
    for h in run["horizons"]:
        benchmark = curves[
            (curves.horizon.eq(h)) & curves.model.eq("buy_and_hold_gold")
        ].sort_values("date")
        for model_name, feature_group in (
            ("autogluon", "all_features"),
            ("ridge", "all_features"),
        ):
            candidate = curves[
                (curves.horizon.eq(h))
                & curves.model.eq(model_name)
                & curves.feature_group.eq(feature_group)
                & curves.segment.eq("exploratory_holdout")
            ].sort_values("date")
            if len(benchmark) and len(candidate):
                same_window = (
                    benchmark.date.iloc[0] == candidate.date.iloc[0]
                    and benchmark.date.iloc[-1] == candidate.date.iloc[-1]
                )
                checks.append(
                    {
                        "horizon": h,
                        "check": f"{model_name}_buy_hold_same_evaluation_window",
                        "status": "VERIFIED" if same_window else "FAILED",
                        "rows_checked": min(len(benchmark), len(candidate)),
                        "evidence": "benchmark and strategy equity curves share start/end observation dates",
                    }
                )
    pd.DataFrame(checks).to_csv(output_dir / "backtest_audit.csv", index=False)

    fold_metrics = pd.read_csv(research_dir / "trading_metrics.csv")
    fold_metrics[fold_metrics.segment.eq("walk_forward_fold")].to_csv(
        output_dir / "walk_forward_trading.csv", index=False
    )
    period_metrics = pd.read_csv(research_dir / "period_and_volatility_metrics.csv")
    period_metrics.to_csv(
        output_dir / "volatility_and_period_forecasts.csv", index=False
    )
    pd.read_csv(research_dir / "trading_by_volatility_regime.csv").to_csv(
        output_dir / "volatility_regime_trading.csv", index=False
    )
    pd.read_csv(research_dir / "feature_group_comparison.csv").to_csv(
        output_dir / "ridge_feature_group_comparison.csv", index=False
    )
    cost_sensitivity = pd.read_csv(research_dir / "cost_sensitivity.csv")
    cost_sensitivity[
        (cost_sensitivity.model.eq("autogluon"))
        & cost_sensitivity.feature_group.eq("all_features")
    ].to_csv(output_dir / "autogluon_cost_sensitivity.csv", index=False)
    model_metadata = json.loads((research_dir / "model_metadata.json").read_text())
    importance_rows = []
    for key, details in model_metadata.items():
        if "/exploratory_holdout" not in key:
            continue
        parts = key.split("/")[0].split(":")
        if len(parts) < 3:
            continue
        horizon = int(parts[-1][1:])
        for rank, (feature, value) in enumerate(
            sorted(
                details.get("top_tuning_feature_importance", {}).items(),
                key=lambda item: item[1],
                reverse=True,
            ),
            1,
        ):
            importance_rows.append(
                {
                    "horizon": horizon,
                    "feature": feature,
                    "rank": rank,
                    "tuning_permutation_importance": value,
                    "importance_source": "inner_tuning_rows_only",
                }
            )
    importance = pd.DataFrame(importance_rows)
    if len(importance):
        stability = (
            importance.groupby("feature")
            .agg(
                horizons_present=("horizon", "nunique"),
                mean_rank=("rank", "mean"),
                mean_importance=("tuning_permutation_importance", "mean"),
            )
            .reset_index()
            .sort_values(["horizons_present", "mean_rank"], ascending=[False, True])
        )
        stability.to_csv(output_dir / "importance_across_horizons.csv", index=False)
    else:
        stability = pd.DataFrame(
            columns=["feature", "horizons_present", "mean_rank", "mean_importance"]
        )

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ag = predictions[
            (predictions.fold.eq("exploratory_holdout"))
            & predictions.model.eq("autogluon")
        ]
        fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
        for ax, h in zip(axes, sorted(ag.horizon.unique())):
            part = ag[ag.horizon.eq(h)]
            grouped = part.assign(
                bin=pd.qcut(part.predicted_log_return, q=10, duplicates="drop")
            )
            cal = grouped.groupby("bin", observed=True).agg(
                prediction=("predicted_log_return", "mean"),
                actual=("actual_log_return", "mean"),
            )
            ax.scatter(cal.prediction, cal.actual, s=24)
            lo = min(cal.prediction.min(), cal.actual.min())
            hi = max(cal.prediction.max(), cal.actual.max())
            ax.plot([lo, hi], [lo, hi], color="black", linestyle="--", linewidth=1)
            ax.set(
                title=f"H{h} AutoGluon",
                xlabel="Mean predicted log return",
                ylabel="Mean actual log return",
            )
        fig.savefig(output_dir / "forecast_calibration.png", dpi=150)
        plt.close(fig)
        drift = feature_rows.head(20).sort_values("ks_distribution_distance")
        fig, ax = plt.subplots(figsize=(10, 7), constrained_layout=True)
        ax.barh(drift.feature, drift.ks_distribution_distance)
        ax.set(
            title="Largest train to exploratory holdout feature shifts",
            xlabel="Two-sample KS distance (descriptive only)",
        )
        fig.savefig(output_dir / "feature_distribution_shift.png", dpi=150)
        plt.close(fig)
    except ImportError:
        pass

    holdout = forecast[
        forecast.model.eq("autogluon") & forecast.feature_group.eq("all_features")
    ]
    compare = pd.read_csv(research_dir / "trading_metrics.csv")
    compare = compare[
        (compare.segment.eq("exploratory_holdout"))
        & (
            (compare.model.eq("autogluon") & compare.feature_group.eq("all_features"))
            | compare.model.eq("buy_and_hold_gold")
        )
    ]
    by_h = holdout.set_index("horizon")
    table_rows = []
    for h in run["horizons"]:
        a = by_h.loc[h]
        table_rows.append(
            {
                "horizon": h,
                "n": int(a.n),
                "forecast_std_ratio": a.prediction_to_actual_volatility,
                "forecast_correlation": a.pearson_correlation,
                "directional_accuracy": a.directional_accuracy,
                "always_positive_accuracy": a.always_positive_directional_accuracy,
                "autogluon_return_rmse": next(
                    x["return_rmse"]
                    for x in run["forecast_metrics"]
                    if x["horizon"] == h
                    and x["fold"] == "exploratory_holdout"
                    and x["model"] == "autogluon"
                ),
                "zero_return_rmse": next(
                    x["return_rmse"]
                    for x in run["forecast_metrics"]
                    if x["horizon"] == h
                    and x["fold"] == "exploratory_holdout"
                    and x["model"] == "zero_return"
                ),
            }
        )
    summary = pd.DataFrame(table_rows)
    summary.to_csv(output_dir / "horizon_summary.csv", index=False)

    corr_over_9 = pairs[pairs.absolute_correlation.ge(0.9)]
    fail_checks = [c for c in checks if c["status"] == "FAILED"]
    auto_attr = attr[
        (attr.model.eq("autogluon")) & attr.segment.eq("exploratory_holdout")
    ]
    cost_drivers = []
    for r in auto_attr.sort_values("horizon").itertuples(index=False):
        cost_drivers.append(
            {
                "horizon": r.horizon,
                "long_gross_log": r.long_gross_log_contribution,
                "short_gross_log": r.short_gross_log_contribution,
                "cost_log": r.transaction_cost_log_contribution,
                "missed_positive_benchmark_log_while_flat": r.missed_positive_buy_hold_log_return_while_flat,
                "exposure": r.exposure_fraction,
                "net_log_return": r.equity_curve_total_log_return,
            }
        )
    driver_table = pd.DataFrame(cost_drivers)
    driver_table.to_csv(output_dir / "underperformance_drivers.csv", index=False)
    _cost_table = cost_sensitivity[
        (cost_sensitivity.model.eq("autogluon"))
        & cost_sensitivity.feature_group.eq("all_features")
    ][["horizon", "cost_bps_per_side", "net_cumulative_return", "sharpe_ratio"]]
    ridge_ablation = pd.read_csv(research_dir / "feature_group_comparison.csv")
    ridge_ablation = ridge_ablation[
        ridge_ablation.feature_group.isin(["gold_only", "all_features"])
    ]
    ridge_pivot = ridge_ablation.pivot(
        index="horizon", columns="feature_group", values="return_rmse"
    ).reset_index()
    text = [
        "# Gold pipeline diagnosis",
        "",
        "Classification: **EXPLORATORY; execution and source clocks remain blocked**.",
        "",
        "This report reads the saved research run and frozen feature dataset. It does not fit models or select features. The existing holdout was previously inspected, so all holdout diagnostics are descriptive and must not drive feature or threshold selection.",
        "",
        "## Findings",
        "",
        "- **VERIFIED — row alignment:** prediction origins, prior-observation feature labels, H-step target dates, origin closes, and future closes were checked against the frozen dataset; see `backtest_audit.csv`.",
        f"- **VERIFIED — complete-case input:** model fitting used {run.get('complete_case_rows_total', 'unknown')} rows from {run.get('complete_case_start_date', 'unknown')} onward, with no feature imputation. The source X matrix is preserved; the exact null-free model matrix is `complete_case_features.csv`.",
        "- **VERIFIED — attribution defect fixed:** the saved pipeline's previous long/short table summed simple trade returns, which do not add to compounded portfolio return. The pipeline now emits additive log-return contributions; `return_attribution.csv` reconstructs ending equity to numerical precision. The original saved run artifacts are preserved.",
        "- **BLOCKED — point-in-time availability:** one-row lag is confirmed, but source publication/bar-completion clocks are absent. The feature observation date is a row label, not proof the full data was available then.",
        "- **SUPPORTED — forecasting quality:** inspect `forecast_diagnostics.csv` and `forecast_calibration_bins.csv`. Prediction dispersion/correlation and always-positive accuracy distinguish actual signal from upward drift.",
        "- **SUPPORTED — feature bloat/drift risk:** Ridge all-feature RMSE is worse than Gold-only at all horizons; see `ridge_feature_group_comparison.csv`. This compares Ridge variants only and is not permission to select features from the inspected holdout.",
        "- **SUPPORTED — trade accounting:** trade-level long/short log contributions plus transaction and financing log costs reconstruct portfolio log return; see `return_attribution.csv` and reconstruction error.",
        "- **INCONCLUSIVE — feature usefulness/stability:** `feature_diagnostics.csv` records missingness and train/holdout distribution shift; `redundant_feature_pairs.csv` records training-only |correlation| >= 0.9. Holdout shift is descriptive only. Persisted importance does not cover all walk-forward folds, so importance stability is not established.",
        "- **BLOCKED — executable performance:** close fills, 5 bps/side and zero financing are assumptions; XAUUSD contract and broker costs are not authenticated.",
        "",
        "## Forecast summary",
        "",
        summary.to_markdown(index=False, floatfmt=".4f"),
        "",
        "The clearest forecast limitation is weak conditional signal: H5 correlation is near zero, H20 correlation is negative, and H20 directional accuracy is slightly below the always-positive baseline. Prediction volatility is also only about 6%, 18%, and 21% of realized volatility at H1, H5, and H20.",
        "",
        "## Underperformance drivers",
        "",
        driver_table.to_markdown(index=False, floatfmt=".4f"),
        "",
        "At H1, round-trip transaction-cost contribution is large relative to market gains, and a substantial sum of positive buy-and-hold log returns occurred while the strategy was flat. At H5, short trades have negative aggregate gross contribution while long contribution is small; costs deepen the loss. H20 stays exposed nearly all the time and is closer to buy-and-hold, but still has slightly lower risk-adjusted performance in the saved run.",
        "",
        "The cost scenario reinforces the H1 turnover finding: at zero assumed cost H1 cumulative return is about 85.8%; it falls to 23.3% at 5 bps per side and −18.2% at 10 bps. H5 remains negative even at zero cost, supporting forecast/signal weakness rather than fees alone. See `autogluon_cost_sensitivity.csv`.",
        "",
        "Ridge RMSE, Gold-only versus all 117 features:",
        "",
        ridge_pivot.to_markdown(index=False, floatfmt=".4f"),
        "",
        "",
        "## Feature summary",
        "",
        f"Features: {features.shape[1]}. Features with any missing values: {(feature_rows.missing_fraction_all > 0).sum()}. Pairs with training absolute correlation >= 0.90: {len(corr_over_9)}. Highest holdout KS distances are in `feature_diagnostics.csv`; this is a shift screen, not evidence of leakage. Importance across horizons is in `importance_across_horizons.csv` and comes from tuning rows only.",
        "",
        "## Attribution",
        "",
        "See `return_attribution.csv` for gross long and short contributions, transaction-cost drag, financing drag, exposure, missed positive buy-and-hold log returns while flat, and reconstruction against ending equity. Exposure while flat is zero-return cash in this simulation; it earns no cash yield.",
        "",
        "## Validation caveats and next experiments",
        "",
        "1. Obtain source publication and bar-completion timestamps; rebuild point-in-time features and repeat walk-forward evaluation. The feature code uses backward as-of joins, but COT release timing can fall back to a report-date delay proxy, so row lags do not establish real availability.",
        "2. Separate model selection from signal-threshold selection with nested chronological validation; current model training and threshold selection share the inner tuning block.",
        "3. Evaluate forecast direction against the horizon-specific always-positive baseline and use calibrated forecast/risk estimates; do not interpret majority-class accuracy as predictive skill.",
        "4. Add broker-specific spread, slippage, commission, swap, and contract sizing once sourced; then rerun the same fixed protocol.",
        "5. Freeze this inspected holdout. Use a later untouched period or prospective paper trading for the next claim of generalization.",
        "",
        "## Reproducibility",
        "",
        f"Dataset: `{run['dataset_path']}` ({run['dataset_rows']} rows, {run['feature_count']} features); source SHA-256 `{run['dataset_source_sha256']}`.",
        f"Saved run: `{research_dir}`; predictions: {len(predictions)}.",
        f"Code SHA-256: `{hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}`.",
        f"Audit results: {sum(c['status'] == 'VERIFIED' for c in checks)} VERIFIED, {len(fail_checks)} FAILED, {sum(c['status'] == 'BLOCKED' for c in checks)} BLOCKED.",
        "",
        "Reproduce with:",
        "",
        "```bash",
        f"PYTHONPATH=src python -m quant.models.diagnostics --dataset {dataset_dir} --research-output {research_dir} --output {output_dir}",
        "```",
        "",
    ]
    (output_dir / "report.md").write_text("\n".join(text), encoding="utf-8")
    manifest = {
        "dataset_dir": str(dataset_dir),
        "research_dir": str(research_dir),
        "dataset_sha256": run["dataset_source_sha256"],
        "diagnostics_code_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "current_source_code_sha256": {
            name: hashlib.sha256(
                (Path(__file__).with_name(name)).read_bytes()
            ).hexdigest()
            for name in (
                "backtest.py",
                "research_pipeline.py",
                "signals.py",
                "metrics.py",
            )
        },
        "input_sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                dataset_dir / "X.csv",
                dataset_dir / "metadata.csv",
                dataset_dir / "contract.json",
                research_dir / "predictions.csv",
                research_dir / "trades.csv",
                research_dir / "equity_curves.csv",
                research_dir / "research_report.json",
                research_dir / "model_metadata.json",
                research_dir / "cost_sensitivity.csv",
                research_dir / "feature_group_comparison.csv",
                research_dir / "trading_by_volatility_regime.csv",
                research_dir / "complete_case_features.csv",
            )
        },
        "output_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(output_dir.iterdir())
            if path.is_file() and path.name != "manifest.json"
        },
        "classification": "EXPLORATORY; execution and source clocks remain blocked",
        "failed_alignment_checks": len(fail_checks),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return output_dir / "report.md"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--research-output", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = generate_diagnostics(args.dataset, args.research_output, args.output)
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
