"""Build figures and tables from a warehouse-snapshot macro evaluation run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from quant.backtesting.engine import BacktestConfig, simulate_strategy
from quant.models.gold_benchmark_data import (
    load_benchmark,
    load_snapshot_benchmark,
    sha256_file,
)
from quant.evaluation.metrics import forecasting_metrics, trading_metrics
from quant.models.gold_macro.training import _load_expanded_batches


ROOT = Path(__file__).resolve().parents[4]
DEFAULT_SOURCE = (
    ROOT / "reports/models/gold/macro-feature-117-stable-block-permutation-20261122"
)


def run(source: Path, output: Path) -> Path:
    if output.exists():
        raise ValueError("output exists; choose a new directory")
    base_features_path = source / "base_feature_candidates.csv"
    base_features = (
        pd.read_csv(base_features_path, parse_dates=["trade_date"])
        if base_features_path.is_file()
        else None
    )
    source_manifest = json.loads((source / "manifest.json").read_text())
    settings = json.loads((source / "settings.json").read_text())
    warmup_settings = settings.get("warmup_policy") or {
        "name": "impute-only",
        "max_train_missing_fraction": 0.05,
    }
    online_settings = settings.get("online_update", {"policy": "none"})
    update_event_path = source / "online_update_events.csv"
    weight_state_path = source / "online_residual_weights.json"
    update_events = (
        pd.read_csv(update_event_path)
        if update_event_path.is_file()
        else pd.DataFrame()
    )
    if settings.get("benchmark_mode") == "same_snapshot_features_targets_and_chronological_split":
        snapshot_dir = source.parent / "warehouse_snapshot"
        market_prices = pd.read_csv(
            snapshot_dir / "cleaned_market_prices.csv", parse_dates=["trade_date"]
        )
        benchmark = load_snapshot_benchmark(
            market_prices,
            base_features,
            dataset_path=source / "warehouse_snapshot_dataset",
            train_fraction=float(settings["split"]["train_fraction"]),
            validation_fraction=float(settings["split"]["validation_fraction"]),
            window_years=int(settings["split"]["window_years"]),
            common_source_start=settings["split"]["common_source_start"],
        )
        saved_timeline = pd.read_csv(source / "benchmark_timeline.csv")
        if not np.array_equal(saved_timeline.observation_date.astype(str), benchmark.dates) or not np.allclose(
            saved_timeline.gold_close.to_numpy(float), benchmark.closes, rtol=0, atol=0
        ):
            raise ValueError("reconstructed snapshot benchmark differs from saved timeline")
    else:
        benchmark = load_benchmark(feature_frame=base_features)
    predictions_path = source / "predictions.csv"
    if sha256_file(predictions_path) != source_manifest["artifacts"]["predictions.csv"]:
        raise ValueError("prediction file does not match source manifest")
    if (
        base_features_path.is_file()
        and sha256_file(base_features_path)
        != source_manifest["artifacts"]["base_feature_candidates.csv"]
    ):
        raise ValueError("rebuilt base features do not match source manifest")
    predictions = pd.read_csv(predictions_path)
    results = pd.read_csv(source / "results.csv")
    output.mkdir(parents=True, exist_ok=False)

    dates = benchmark.dates
    closes = benchmark.closes
    metric_rows, curve_rows, trade_rows, monthly_rows = [], [], [], []
    feature_rows = []
    diagnostics = output / "feature_selection"
    diagnostics.mkdir()
    if update_event_path.is_file():
        update_events.to_csv(output / "online_update_events.csv", index=False)
    if weight_state_path.is_file():
        (output / "online_residual_weights.json").write_bytes(
            weight_state_path.read_bytes()
        )
    catalog_dir = diagnostics / "catalogs"
    catalog_dir.mkdir()

    selected_json = json.loads((source / "selected_features.json").read_text())
    for horizon in (1, 5, 20):
        expected_ids, _, expected_y = benchmark.batch(horizon, "evaluation")
        macro_dir = source.parent / "warehouse_snapshot" if settings.get("benchmark_mode") else None
        prepared = (
            _load_expanded_batches(
                benchmark,
                horizon,
                macro_dir,
                warmup_policy=warmup_settings["name"],
                max_train_missing_fraction=warmup_settings[
                    "max_train_missing_fraction"
                ],
            )
            if macro_dir is not None
            else _load_expanded_batches(
                benchmark,
                horizon,
                warmup_policy=warmup_settings["name"],
                max_train_missing_fraction=warmup_settings[
                    "max_train_missing_fraction"
                ],
            )
        )
        names = prepared["candidate_ids"]
        ranking = pd.read_csv(
            source / f"permutation_importance_h{horizon}.csv"
        ).sort_values("rank")
        if "mean_fold_rank" not in ranking:
            # The legacy selector has one chronological permutation ranking,
            # not stability statistics across multiple ranking windows.
            ranking["mean_fold_rank"] = ranking["rank"].astype(float)
            ranking["rank_std"] = np.nan
            ranking["top_k_fold_frequency"] = np.nan
        selected = ranking.loc[ranking["selected"]].copy().sort_values("rank")
        selected_names = selected["feature_id"].tolist()
        if len(selected_names) != 30:
            raise ValueError(f"expected 30 selected features for H{horizon}")
        if selected_names != selected_json[str(horizon)]["feature_ids"]:
            raise ValueError(f"selected feature IDs disagree for H{horizon}")
        if set(ranking["feature_id"]) != set(names):
            raise ValueError(
                f"permutation ranking does not cover candidate set for H{horizon}"
            )

        for row in ranking.itertuples():
            feature_rows.append(
                {
                    "horizon": horizon,
                    "feature_id": row.feature_id,
                    "feature_group": "added_macro"
                    if row.feature_id.startswith("macro_")
                    or row.feature_id.startswith("yield_shock_")
                    else "base_117",
                    "candidate": True,
                    "selected": bool(row.selected),
                    "rank": int(row.rank),
                    "permutation_rmse_increase": float(row.permutation_rmse_increase),
                    "permutation_std": float(row.permutation_std),
                    "top_k_fold_frequency": getattr(
                        row, "top_k_fold_frequency", np.nan
                    ),
                }
            )

        selected_pos = [names.index(name) for name in selected_names]
        train_values = prepared["train"][1][:, -1, selected_pos]
        corr_values = np.nan_to_num(
            np.corrcoef(train_values, rowvar=False), nan=0.0, posinf=0.0, neginf=0.0
        )
        np.fill_diagonal(corr_values, 1.0)
        corr = pd.DataFrame(corr_values, index=selected_names, columns=selected_names)
        corr.to_csv(
            diagnostics / f"correlation_selected_h{horizon}.csv", float_format="%.10g"
        )
        candidate_values = prepared["train"][1][:, -1, :]
        candidate_corr_values = np.nan_to_num(
            np.corrcoef(candidate_values, rowvar=False), nan=0.0, posinf=0.0, neginf=0.0
        )
        np.fill_diagonal(candidate_corr_values, 1.0)
        candidate_corr = pd.DataFrame(candidate_corr_values, index=names, columns=names)
        candidate_corr.to_csv(
            diagnostics / f"correlation_candidates_h{horizon}.csv", float_format="%.10g"
        )

        # Full candidate catalog, split into readable pages with selection and score context.
        catalog = ranking[
            [
                "rank",
                "feature_id",
                "permutation_rmse_increase",
                "permutation_std",
                "mean_fold_rank",
                "rank_std",
                "top_k_fold_frequency",
                "selected",
            ]
        ].copy()
        catalog["group"] = np.where(
            catalog.feature_id.str.startswith(("macro_", "yield_shock_")),
            "added macro",
            "base 117",
        )
        catalog.to_csv(
            diagnostics / f"candidate_catalog_h{horizon}.csv",
            index=False,
            float_format="%.12g",
        )
        with PdfPages(catalog_dir / f"candidate_catalog_h{horizon}.pdf") as pdf:
            page_size = 35
            for start in range(0, len(catalog), page_size):
                part = catalog.iloc[start : start + page_size]
                fig, ax = plt.subplots(figsize=(12, max(7, len(part) * 0.24 + 1.5)))
                ax.axis("off")
                table = ax.table(
                    cellText=[
                        [
                            int(r.rank),
                            r.feature_id,
                            r.group,
                            f"{r.permutation_rmse_increase:.3g}",
                            f"{r.mean_fold_rank:.1f}",
                            (
                                f"{r.top_k_fold_frequency:.0%}"
                                if pd.notna(r.top_k_fold_frequency)
                                else "n/a"
                            ),
                            "yes" if r.selected else "",
                        ]
                        for r in part.itertuples()
                    ],
                    colLabels=[
                        "Rank",
                        "Feature",
                        "Group",
                        "Permutation ΔRMSE",
                        "Mean fold rank",
                        "Top 30 folds",
                        "Selected",
                    ],
                    colWidths=[0.07, 0.42, 0.12, 0.15, 0.12, 0.11, 0.09],
                    cellLoc="left",
                    loc="center",
                )
                table.auto_set_font_size(False)
                table.set_fontsize(8)
                table.scale(1, 1.25)
                ax.set_title(
                    f"H{horizon} complete feature candidate catalog · rows {start + 1}–{start + len(part)} of {len(catalog)}",
                    fontsize=13,
                    pad=14,
                )
                fig.tight_layout()
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)

        # All-feature ranking and stability plots, with selected features highlighted.
        fig, axes = plt.subplots(1, 2, figsize=(18, 8))
        macro = ranking.feature_id.str.startswith(("macro_", "yield_shock_")).to_numpy()
        selected_mask = ranking.selected.to_numpy(bool)
        axes[0].scatter(
            ranking["rank"],
            ranking.permutation_rmse_increase,
            c=np.where(macro, "#d97706", "#2563eb"),
            alpha=0.4,
            s=18,
        )
        axes[0].scatter(
            ranking.loc[selected_mask, "rank"],
            ranking.loc[selected_mask, "permutation_rmse_increase"],
            c=np.where(macro[selected_mask], "#d97706", "#2563eb"),
            edgecolors="black",
            linewidths=0.45,
            s=34,
        )
        axes[0].axhline(0, color="black", linewidth=0.7)
        axes[0].set(
            xlabel="Mean-fold-rank order",
            ylabel="Permutation increase in RMSE",
            title="All candidates · selected features outlined",
        )
        axes[0].grid(alpha=0.2)
        if ranking["rank_std"].notna().any():
            axes[1].scatter(
                ranking.mean_fold_rank,
                ranking.rank_std,
                c=np.where(
                    selected_mask, "#16a34a", np.where(macro, "#d97706", "#2563eb")
                ),
                s=24 + 70 * ranking.top_k_fold_frequency.fillna(0),
                alpha=0.75,
            )
            axes[1].set(
                xlabel="Mean rank across ranking folds",
                ylabel="Rank standard deviation",
                title="Ranking stability · marker size = top-k fold frequency",
            )
        else:
            axes[1].text(
                0.5,
                0.5,
                "Rank stability is not measured by the legacy selector",
                ha="center",
                va="center",
                transform=axes[1].transAxes,
            )
            axes[1].set_title("Ranking stability")
        axes[1].grid(alpha=0.2)
        fig.suptitle(
            f"H{horizon}: permutation selection across all {len(ranking)} candidates",
            fontsize=14,
        )
        fig.tight_layout()
        fig.savefig(
            diagnostics / f"permutation_all_candidates_h{horizon}.png",
            dpi=180,
            bbox_inches="tight",
        )
        plt.close(fig)

        # Full candidate correlation matrix. Axis positions follow the feature catalog rank.
        rank_order = ranking.feature_id.tolist()
        ordered_corr = candidate_corr.loc[rank_order, rank_order]
        fig, ax = plt.subplots(figsize=(14, 12))
        image = ax.imshow(
            ordered_corr.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1, aspect="auto"
        )
        ax.set_xticks(
            np.arange(0, len(rank_order), 10),
            np.arange(1, len(rank_order) + 1, 10),
            fontsize=7,
        )
        ax.set_yticks(
            np.arange(0, len(rank_order), 10),
            np.arange(1, len(rank_order) + 1, 10),
            fontsize=7,
        )
        ax.set(
            xlabel="Feature permutation rank",
            ylabel="Feature permutation rank",
            title=f"All candidate correlations H{horizon} · training rows only",
        )
        fig.colorbar(image, ax=ax, label="Pearson correlation")
        fig.tight_layout()
        fig.savefig(
            diagnostics / f"correlation_all_candidates_h{horizon}.png",
            dpi=170,
            bbox_inches="tight",
        )
        plt.close(fig)
        fig, axes = plt.subplots(
            1, 2, figsize=(23, 12), gridspec_kw={"width_ratios": [0.8, 1.25]}
        )
        y = np.arange(len(selected))
        colors = np.where(
            selected.feature_id.str.startswith("macro_").to_numpy(),
            "#d97706",
            "#2563eb",
        )
        axes[0].barh(y, selected.permutation_rmse_increase, color=colors)
        axes[0].errorbar(
            selected.permutation_rmse_increase,
            y,
            xerr=selected.permutation_std,
            fmt="none",
            ecolor="#263238",
            capsize=2,
            linewidth=0.8,
        )
        axes[0].axvline(0, color="black", linewidth=0.8)
        axes[0].set_yticks(y, selected.feature_id, fontsize=7)
        axes[0].invert_yaxis()
        axes[0].set_xlabel("Permutation increase in validation RMSE")
        axes[0].set_title(
            f"{settings.get('selection_method', 'stable-block')} permutation: selected top 30"
        )
        image = axes[1].imshow(
            corr.to_numpy(), vmin=-1, vmax=1, cmap="coolwarm", aspect="auto"
        )
        axes[1].set_xticks(np.arange(30), selected_names, rotation=90, fontsize=6)
        axes[1].set_yticks(np.arange(30), selected_names, fontsize=6)
        axes[1].set_title("Selected feature correlation (training rows only)")
        fig.colorbar(image, ax=axes[1], fraction=0.046, pad=0.03, label="Correlation")
        fig.suptitle(f"Gold H{horizon}: feature selection diagnostics", fontsize=15)
        fig.tight_layout()
        fig.savefig(
            diagnostics / f"permutation_selected_correlation_h{horizon}.png",
            dpi=170,
            bbox_inches="tight",
        )
        plt.close(fig)

        complete_models = set(
            results.loc[
                (results.horizon == horizon) & (results.status == "complete"), "model"
            ]
        )
        horizon_predictions = predictions.loc[predictions.horizon.eq(horizon)]
        if set(horizon_predictions.model) != complete_models:
            raise ValueError(
                f"prediction models do not match completed fits at H{horizon}"
            )
        for model, group in horizon_predictions.groupby("model", sort=True):
            group = group.sort_values("sample_id")
            ids = group.sample_id.to_numpy(dtype=int)
            if not np.array_equal(ids, expected_ids):
                raise ValueError(
                    f"sample IDs do not match snapshot evaluation rows for {model} H{horizon}"
                )
            if not np.allclose(
                group.actual.to_numpy(float), expected_y, rtol=1e-12, atol=1e-12
            ):
                raise ValueError(
                    f"actual targets do not match snapshot targets for {model} H{horizon}"
                )
            if not np.isfinite(group.prediction.to_numpy(float)).all():
                raise ValueError(f"non-finite predictions for {model} H{horizon}")
            forecast = group.prediction.to_numpy(float)
            score = forecasting_metrics(expected_y, forecast)
            fit_row = results.loc[
                (results.horizon.eq(horizon)) & (results.model.eq(model))
            ].iloc[0]
            base_rmse = float(fit_row.get("base_rmse", np.nan))
            start, end = int(ids[0]), int(ids[-1] + horizon)
            signal = np.zeros(end - start + 1, dtype=float)
            signal[ids - start] = np.sign(forecast)
            for cost in (0.0, 5.0, 10.0):
                curve, trades = simulate_strategy(
                    signal,
                    closes[start : end + 1],
                    pd.Index(dates[start : end + 1]),
                    BacktestConfig(horizon=horizon, cost_bps_per_side=cost),
                )
                trading = trading_metrics(curve, trades, annualization_periods=252)
                metric_rows.append(
                    {
                        "model": model,
                        "horizon": horizon,
                        "cost_bps_per_side": cost,
                        "base_rmse": base_rmse,
                        "base_mae": float(fit_row.get("base_mae", np.nan)),
                        "rmse_change_vs_base_pct": (
                            (score["return_rmse"] / base_rmse - 1.0) * 100.0
                            if np.isfinite(base_rmse) and base_rmse > 0
                            else np.nan
                        ),
                        "online_update_policy": fit_row.get(
                            "online_update_policy", "none"
                        ),
                        "online_update_count": int(
                            fit_row.get("online_update_count", 0)
                        ),
                        **score,
                        **trading,
                    }
                )
                if cost == 5.0:
                    curve_rows.append(curve.assign(model=model, horizon=horizon))
                    trade_rows.append(trades.assign(model=model, horizon=horizon))
                    valid_curve = curve.dropna(subset=["equity"]).copy()
                    valid_curve["date"] = pd.to_datetime(valid_curve.date)
                    growth = valid_curve.equity.div(valid_curve.equity.shift())
                    growth.iloc[0] = valid_curve.equity.iloc[0]
                    monthly = (
                        growth.groupby(valid_curve.date.dt.to_period("M")).prod() - 1
                    ).rename("monthly_return")
                    for month, monthly_return in monthly.items():
                        monthly_rows.append(
                            {
                                "model": model,
                                "horizon": horizon,
                                "month": str(month),
                                "monthly_return": float(monthly_return),
                            }
                        )

    feature_table = pd.DataFrame(feature_rows)
    feature_table.to_csv(
        output / "feature_selection.csv", index=False, float_format="%.12g"
    )
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(
        output / "test_and_backtest_metrics.csv", index=False, float_format="%.12g"
    )
    curves = pd.concat(curve_rows, ignore_index=True)
    curves.to_csv(output / "equity_curves_5bps.csv", index=False, float_format="%.12g")
    pd.concat(trade_rows, ignore_index=True).to_csv(
        output / "trades_5bps.csv", index=False, float_format="%.12g"
    )
    monthly = pd.DataFrame(monthly_rows)
    monthly.to_csv(
        output / "monthly_backtest_returns_5bps.csv", index=False, float_format="%.12g"
    )

    primary = metrics.loc[metrics.cost_bps_per_side.eq(5)].copy()
    primary["test_rmse_rank"] = primary.groupby("horizon").return_rmse.rank(
        method="min"
    )
    primary["net_return_rank"] = primary.groupby("horizon").net_cumulative_return.rank(
        ascending=False, method="min"
    )
    primary.sort_values(["horizon", "net_return_rank"]).to_csv(
        output / "tournament_5bps.csv", index=False, float_format="%.12g"
    )

    # Train / validation / evaluation timeline figure.
    split = source_manifest["split"]
    fig, ax = plt.subplots(figsize=(13, 3.8))
    boundaries = [
        split["train_start"],
        split["validation_start"],
        split["evaluation_start"],
        split["end_exclusive"],
    ]
    labels = ["Train", "Validation", "Evaluation test"]
    colors = ["#2563eb", "#f59e0b", "#16a34a"]
    for i, label in enumerate(labels):
        left, right = boundaries[i], boundaries[i + 1]
        ax.barh(0, right - left, left=left, height=0.45, color=colors[i], label=label)
        ax.text(
            (left + right) / 2,
            0,
            f"{label}\n{dates[left]} → {dates[right - 1]}",
            ha="center",
            va="center",
            color="white",
            fontsize=9,
            weight="bold",
        )
    ax.set_xlim(boundaries[0], boundaries[-1])
    ax.set_yticks([])
    ax.set_xlabel("Frozen timeline row")
    ax.set_title("Chronological split from this warehouse snapshot")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "evaluation_split_timeline.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    for horizon in (1, 5, 20):
        horizon_primary = primary.loc[primary.horizon.eq(horizon)]
        leaders = horizon_primary.nsmallest(8, "test_rmse_rank")
        fig, axes = plt.subplots(
            2, 1, figsize=(14, 11), gridspec_kw={"height_ratios": [1.5, 1]}
        )
        for row in leaders.itertuples():
            line = curves.loc[
                curves.horizon.eq(horizon) & curves.model.eq(row.model)
            ].dropna(subset=["equity"])
            axes[0].plot(
                line.date,
                line.equity,
                linewidth=1.1,
                label=f"{row.model} (RMSE {row.return_rmse:.4f})",
            )
        axes[0].axhline(1, color="black", linewidth=0.8, linestyle="--")
        axes[0].set_title(f"H{horizon} held-out test cumulative equity, 5 bps per side")
        axes[0].set_ylabel("Equity (start = 1)")
        axes[0].grid(alpha=0.25)
        axes[0].legend(fontsize=7, ncol=2)
        month_pivot = monthly.loc[
            monthly.horizon.eq(horizon) & monthly.model.isin(leaders.model)
        ].pivot(index="model", columns="month", values="monthly_return")
        image = axes[1].imshow(
            month_pivot.fillna(0).to_numpy(),
            aspect="auto",
            cmap="RdYlGn",
            vmin=-0.15,
            vmax=0.15,
        )
        axes[1].set_yticks(np.arange(len(month_pivot)), month_pivot.index, fontsize=8)
        axes[1].set_xticks(
            np.arange(len(month_pivot.columns)),
            month_pivot.columns,
            rotation=60,
            ha="right",
            fontsize=7,
        )
        axes[1].set_title("Monthly returns for the top test-RMSE models")
        fig.colorbar(
            image,
            ax=axes[1],
            fraction=0.025,
            pad=0.02,
            label="Monthly compounded return",
        )
        fig.tight_layout()
        fig.savefig(
            output / f"test_equity_monthly_h{horizon}.png", dpi=160, bbox_inches="tight"
        )
        plt.close(fig)

        # Return every metric for every model in compact, readable dashboards.
        forecast_metrics = [
            "return_rmse",
            "return_mae",
            "directional_accuracy",
            "prediction_bias",
        ]
        fig, axes = plt.subplots(2, 2, figsize=(18, 15))
        for ax, metric in zip(axes.flat, forecast_metrics):
            ordered = horizon_primary.sort_values(
                metric, ascending=(metric != "directional_accuracy")
            )
            ax.barh(ordered.model, ordered[metric], color="#2563eb", alpha=0.82)
            ax.set_title(metric.replace("_", " "))
            ax.tick_params(axis="y", labelsize=5)
            ax.grid(axis="x", alpha=0.2)
        fig.suptitle(
            f"H{horizon}: held-out forecast metrics · every completed model",
            fontsize=15,
        )
        fig.tight_layout()
        fig.savefig(
            output / f"forecast_metrics_all_models_h{horizon}.png",
            dpi=180,
            bbox_inches="tight",
        )
        plt.close(fig)

        trading_metrics_list = [
            "net_cumulative_return",
            "annualized_return",
            "sharpe_ratio",
            "sortino_ratio",
            "maximum_drawdown",
            "calmar_ratio",
            "profit_factor",
            "win_rate",
            "average_trade_return",
            "expectancy_per_trade",
            "trade_count",
            "turnover_per_observation",
            "exposure_fraction",
        ]
        fig, axes = plt.subplots(4, 4, figsize=(22, 21))
        for ax, metric in zip(axes.flat, trading_metrics_list):
            ascending = metric in {"maximum_drawdown"}
            ordered = horizon_primary.sort_values(metric, ascending=ascending)
            ax.barh(ordered.model, ordered[metric], color="#059669", alpha=0.82)
            ax.set_title(metric.replace("_", " "), fontsize=9)
            ax.tick_params(axis="y", labelsize=4.5)
            ax.grid(axis="x", alpha=0.2)
        for ax in axes.flat[len(trading_metrics_list) :]:
            ax.axis("off")
        fig.suptitle(
            f"H{horizon}: backtest metrics at 5 bps/side · every completed model",
            fontsize=15,
        )
        fig.tight_layout()
        fig.savefig(
            output / f"backtest_metrics_all_models_h{horizon}.png",
            dpi=180,
            bbox_inches="tight",
        )
        plt.close(fig)

        costs = metrics.loc[metrics.horizon.eq(horizon)]
        fig, ax = plt.subplots(figsize=(15, 9))
        for row in horizon_primary.itertuples():
            line = costs.loc[costs.model.eq(row.model)].sort_values("cost_bps_per_side")
            ax.plot(
                line.cost_bps_per_side,
                line.net_cumulative_return,
                marker="o",
                linewidth=0.8,
                alpha=0.6,
            )
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks([0, 5, 10])
        ax.set(
            xlabel="Transaction cost (bps per side)",
            ylabel="Net cumulative return",
            title=f"H{horizon}: cost sensitivity · every completed model",
        )
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(
            output / f"cost_sensitivity_all_models_h{horizon}.png",
            dpi=170,
            bbox_inches="tight",
        )
        plt.close(fig)

        # Monthly heatmap includes all models, not only the figure leaders.
        monthly_all = monthly.loc[monthly.horizon.eq(horizon)].pivot(
            index="model", columns="month", values="monthly_return"
        )
        ordered_models = horizon_primary.sort_values("return_rmse").model.tolist()
        monthly_all = monthly_all.reindex(ordered_models)
        fig, ax = plt.subplots(figsize=(17, max(10, len(monthly_all) * 0.24)))
        image = ax.imshow(
            monthly_all.fillna(0).to_numpy(),
            aspect="auto",
            cmap="RdYlGn",
            vmin=-0.15,
            vmax=0.15,
        )
        ax.set_yticks(np.arange(len(monthly_all)), monthly_all.index, fontsize=6)
        ax.set_xticks(
            np.arange(len(monthly_all.columns)),
            monthly_all.columns,
            rotation=60,
            ha="right",
            fontsize=7,
        )
        ax.set(
            xlabel="Calendar month",
            ylabel="Model sorted by test RMSE",
            title=f"H{horizon}: monthly backtest return at 5 bps/side · every completed model",
        )
        fig.colorbar(
            image, ax=ax, fraction=0.025, pad=0.02, label="Monthly compounded return"
        )
        fig.tight_layout()
        fig.savefig(
            output / f"monthly_returns_all_models_h{horizon}.png",
            dpi=170,
            bbox_inches="tight",
        )
        plt.close(fig)

    dates_eval = benchmark.dates
    split = source_manifest["split"]
    eval_start = int(split["evaluation_start"])
    eval_end = int(split["end_exclusive"])
    eval_dates = pd.to_datetime(dates_eval[eval_start:eval_end])
    warmup_policy = settings.get("warmup_policy", {})
    source_start_policy = settings.get("source_start_policy", "common")
    market_asof_max_age_days = settings.get("market_asof_max_age_days", 3)
    failed = results.loc[results.status.eq("failed")].copy()
    if "error" not in failed:
        failed["error"] = ""
    failed = failed[["model", "horizon", "error"]]
    model_roster = settings.get("models", sorted(results.model.dropna().unique()))
    autogluon_roster = [name for name in model_roster if name.startswith("autogluon_")]
    lines = [
        "# Gold macro feature final evaluation report",
        "",
        "## Status and protocol",
        "",
        "This report uses targets, features, and chronological split boundaries derived from one warehouse snapshot. Source-start policy is `" + source_start_policy + "`; earlier snapshot rows remain available to warm up rolling features. Validation and evaluation calendar boundaries are anchored to the full Gold window so policy variants compare the same held-out dates. Feature selection uses training data; model epochs are selected on validation data.",
        "The historical evaluation period has been inspected in prior experiments, so this is exploratory and not a blind confirmatory test.",
        "Macro feature timing remains PIT_CONSERVATIVE; backtest results are descriptive and not execution evidence.",
        "",
        f"- Evaluation window: {eval_dates.min().date()} through {eval_dates.max().date()} ({len(eval_dates)} timeline rows).",
        f"- Market as-of maximum age: {market_asof_max_age_days} calendar days; 0 means exact-date alignment only.",
        f"- Online residual policy: `{online_settings.get('policy', 'none')}`; base forecasts are frozen for paired comparison.",
        "- Residual update ledger: [online_update_events.csv](online_update_events.csv); final adapter weights: [online_residual_weights.json](online_residual_weights.json).",
        (
            f"- RMSE trigger: validation reference; {online_settings['rmse_window_observations']} matured observations; "
            f"threshold {online_settings['rmse_degradation_pct']:.1%}; check every "
            f"{online_settings['rmse_check_every_observations']} matured observations; "
            f"{online_settings['rmse_confirm_checks']} consecutive checks."
            if online_settings.get("policy") == "rmse-trigger"
            else f"- Online residual update events: {len(update_events)}."
        ),
        f"- Test origins by horizon: H1 {len(benchmark.batch(1, 'evaluation')[0])}; H5 {len(benchmark.batch(5, 'evaluation')[0])}; H20 {len(benchmark.batch(20, 'evaluation')[0])}.",
        (
            "- Warm-up eligibility: candidates with more than "
            f"{warmup_policy.get('max_train_missing_fraction', 'N/A'):.0%} missing in training "
            "are removed before permutation; the initial training samples are trimmed until "
            "the 8-observation windows of remaining candidates are complete. Other missing "
            "values use training-only medians."
            if warmup_policy.get("name") == "train-filter"
            else "- Warm-up eligibility: all candidates are retained; missing values use training-only medians."
        ),
        *(
            [
                f"- H{h}: warm-up starts {warmup_policy['per_horizon'][str(h)]['first_train_sample_date']}; "
                f"removed {warmup_policy['per_horizon'][str(h)]['dropped_train_samples']} initial train samples; "
                f"excluded {len(warmup_policy['per_horizon'][str(h)]['excluded_base_features'])} base and "
                f"{len(warmup_policy['per_horizon'][str(h)]['excluded_macro_features'])} macro candidates."
                for h in (1, 5, 20)
            ]
            if warmup_policy
            else []
        ),
        f"- Source model run: `{source.name}`; selection: stable-block permutation; 4 chronological train-only ranking windows; 5 block shifts per window; top 30 per horizon.",
        f"- Model fits complete: {int(results.status.eq('complete').sum())}/{len(results)} model/horizon fits; failed: {len(failed)}.",
        f"- Tournament roster: {len(model_roster)} models per horizon.",
        f"- Optional Delta-family models: {'skipped' if settings.get('skip_optional_delta_models', settings.get('skip_attention_delta')) else 'included'}.",
        f"- Skipped optional models: {', '.join(settings.get('skipped_optional_models', [])) or 'none'}.",
        f"- AutoGluon learners reported separately: {', '.join(autogluon_roster) if autogluon_roster else 'none in this run'}.",
        "- Backtest: sign(predicted log return), fixed horizon, ignore new signals while invested, 1x exposure, 0/5/10 bps per side; monthly returns compounded from daily equity.",
        "- Figures and artifacts are self-contained in this report directory.",
        "",
        "## Test metric leaders (forecast RMSE)",
        "",
            "| Horizon | Model | Base RMSE | Final RMSE | RMSE change | Test MAE | Net return at 5 bps | Sharpe | Max drawdown | Trades |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for horizon in (1, 5, 20):
        row = (
            primary.loc[primary.horizon.eq(horizon)].nsmallest(1, "return_rmse").iloc[0]
        )
        lines.append(
            f"| H{horizon} | {row.model} | {row.base_rmse:.6f} | {row.return_rmse:.6f} | {row.rmse_change_vs_base_pct:+.1f}% | {row.return_mae:.6f} | {row.net_cumulative_return:.2%} | {row.sharpe_ratio:.3f} | {row.maximum_drawdown:.2%} | {int(row.trade_count)} |"
        )
    lines.extend(
        [
            "",
            "## Selected feature counts",
            "",
            "| Horizon | Candidate features | Selected | Selected macro |",
            "|---:|---:|---:|---:|",
        ]
    )
    selected = feature_table.loc[feature_table.selected]
    for horizon in (1, 5, 20):
        all_h = feature_table.loc[feature_table.horizon.eq(horizon)]
        chosen_h = selected.loc[selected.horizon.eq(horizon)]
        macro_count = int(chosen_h.feature_group.eq("added_macro").sum())
        lines.append(f"| H{horizon} | {len(all_h)} | {len(chosen_h)} | {macro_count} |")
    lines.extend(
        [
            "",
            "## Selected features by horizon",
            "",
            "The CSV includes all candidates; the tables below show the 30 selected per horizon.",
            "",
        ]
    )
    for horizon in (1, 5, 20):
        chosen_h = selected.loc[selected.horizon.eq(horizon)].sort_values("rank")
        lines.extend(
            [
                f"### H{horizon}",
                "",
                "| Rank | Feature | Group | Permutation RMSE increase | Fold variation |",
                "|---:|---|---|---:|---:|",
            ]
        )
        for row in chosen_h.itertuples():
            lines.append(
                f"| {int(row.rank)} | `{row.feature_id}` | {row.feature_group} | {row.permutation_rmse_increase:.8g} | {row.permutation_std:.8g} |"
            )
    lines.extend(
        [
            "",
            "## Feature selection and correlations",
            "",
            "`feature_selection.csv` lists every candidate feature, its train-only permutation rank and score, and whether it was selected. Full candidate catalogs are available as paginated PDFs and CSVs. Correlation matrices are computed from training partition rows only.",
            "",
        ]
    )
    for horizon in (1, 5, 20):
        lines.append(
            f"- H{horizon}: [candidate catalog PDF](feature_selection/catalogs/candidate_catalog_h{horizon}.pdf) · [candidate CSV](feature_selection/candidate_catalog_h{horizon}.csv) · [all-candidate permutation](feature_selection/permutation_all_candidates_h{horizon}.png) · [selected permutation and correlation](feature_selection/permutation_selected_correlation_h{horizon}.png) · [full candidate correlation](feature_selection/correlation_all_candidates_h{horizon}.png) · [full matrix CSV](feature_selection/correlation_candidates_h{horizon}.csv) · [selected matrix CSV](feature_selection/correlation_selected_h{horizon}.csv)"
        )
    lines.extend(
        [
            "",
            "## Model results for every completed fit",
            "",
            "`test_and_backtest_metrics.csv` contains every forecasting and trading metric for every completed model at all three transaction costs. The figures below show every completed model at the primary 5 bps/side cost.",
            "",
            "- [Chronological split timeline](evaluation_split_timeline.png)",
        ]
    )
    for horizon in (1, 5, 20):
        lines.append(
            f"- H{horizon}: [forecast metrics](forecast_metrics_all_models_h{horizon}.png) · [backtest metrics](backtest_metrics_all_models_h{horizon}.png) · [cost sensitivity](cost_sensitivity_all_models_h{horizon}.png) · [monthly returns for every model](monthly_returns_all_models_h{horizon}.png)"
        )
    lines.extend(
        [
            "",
            "## Test equity and monthly backtest",
            "",
            "Monthly returns and daily equity curves are provided for every completed model at 5 bps per side. The first and last calendar months may be partial. Figures show the eight lowest test-RMSE models per horizon; ranking on this evaluation block is descriptive and must not be used for further model selection.",
            "",
        ]
    )
    for horizon in (1, 5, 20):
        lines.append(
            f"- [H{horizon} equity and monthly return figure](test_equity_monthly_h{horizon}.png)"
        )
    lines.extend(["", "## Failed fits", ""])
    if failed.empty:
        lines.append("None.")
    else:
        for row in failed.itertuples():
            lines.append(f"- H{row.horizon} `{row.model}`: {row.error}")
    lines.extend(
        [
            "",
            "## Tables",
            "",
            "- `test_and_backtest_metrics.csv`: forecast and strategy metrics at 0/5/10 bps per side.",
            "- `tournament_5bps.csv`: model leaderboard at the primary 5 bps cost.",
            "- `monthly_backtest_returns_5bps.csv`: per-model, per-horizon calendar-month compounded returns.",
            "- `equity_curves_5bps.csv`, `trades_5bps.csv`: daily equity and trade-level records.",
            "- `feature_selection.csv`: complete candidate list, permutation ranking, and selected flags.",
            "",
        ]
    )
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")

    inputs = [
        source / "manifest.json",
        predictions_path,
        source / "results.csv",
        *(source / f"permutation_importance_h{h}.csv" for h in (1, 5, 20)),
    ]
    if settings.get("benchmark_mode"):
        inputs.extend(
            [
                source / "benchmark_timeline.csv",
                source.parent / "warehouse_snapshot" / "cleaned_market_prices.csv",
            ]
        )
    else:
        inputs.append(Path(benchmark.contract["dataset"]["path"]) / "development_split.json")
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "protocol": "gold-macro-warehouse-snapshot-report-v1",
                "status": "RETROSPECTIVE_HOLDOUT_UNVERIFIED_PIT",
                "source_run": str(source),
                "source_hashes": {str(path): sha256_file(path) for path in inputs},
                "contract_sha256": benchmark.contract_sha256,
                "evaluation_start": str(eval_dates.min().date()),
                "evaluation_end": str(eval_dates.max().date()),
                "evaluation_rows": len(eval_dates),
                "completed_model_fits": int(results.status.eq("complete").sum()),
                "failed_model_fits": int(results.status.eq("failed").sum()),
                "cost_bps_per_side": [0, 5, 10],
                "primary_cost_bps_per_side": 5,
                "monthly_returns": "compounded daily equity changes grouped by calendar month",
                "artifacts": {
                    str(path.relative_to(output)): sha256_file(path)
                    for path in output.rglob("*")
                    if path.is_file() and path.name != "manifest.json"
                },
            },
            indent=2,
        )
        + "\n"
    )
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    print(run(args.source, args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
