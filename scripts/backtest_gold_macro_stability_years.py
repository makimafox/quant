"""Score a frozen selector run on separated test and one-year backtest blocks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from quant.models.backtest import BacktestConfig, simulate_strategy
from quant.models.gold_benchmark_data import load_benchmark, sha256_file
from quant.models.metrics import forecasting_metrics, trading_metrics


ROOT = Path(__file__).resolve().parents[1]
COSTS = (0.0, 5.0, 10.0)
BACKTEST_START = "2025-11-06"


def run(source: Path, output: Path) -> Path:
    if output.exists():
        raise ValueError("output exists; choose a new directory")
    benchmark = load_benchmark()
    predictions_path = source / "predictions.csv"
    results_path = source / "results.csv"
    predictions = pd.read_csv(predictions_path)
    results = pd.read_csv(results_path)
    output.mkdir(parents=True, exist_ok=False)
    timeline_dates = pd.to_datetime(benchmark.dates)
    backtest_start = int(np.searchsorted(timeline_dates, pd.Timestamp(BACKTEST_START)))
    if timeline_dates[backtest_start].strftime("%Y-%m-%d") != BACKTEST_START:
        raise ValueError("backtest boundary is not an observation in the canonical timeline")
    test_start = int(benchmark.contract["split"]["evaluation_start"])
    last = len(timeline_dates) - 1
    test_ids_by_h, backtest_ids_by_h = {}, {}
    for horizon in (1, 5, 20):
        eval_ids = benchmark.batch(horizon, "evaluation")[0]
        test_ids = eval_ids[(eval_ids >= test_start) & (eval_ids + horizon < backtest_start)]
        backtest_ids = eval_ids[(eval_ids >= backtest_start) & (eval_ids + horizon <= last)]
        if not len(test_ids) or not len(backtest_ids):
            raise ValueError(f"empty test or backtest partition at horizon {horizon}")
        backtest_calendar_days = int((timeline_dates[-1] - pd.Timestamp(BACKTEST_START)).days + 1)
        if backtest_calendar_days < 365:
            raise ValueError("backtest partition is shorter than one calendar year")
        test_ids_by_h[horizon], backtest_ids_by_h[horizon] = test_ids, backtest_ids

    metric_rows, curve_rows, trade_rows = [], [], []
    for horizon in (1, 5, 20):
        eval_ids, _, eval_y = benchmark.batch(horizon, "evaluation")
        # Canonical closes are read through the same frozen dataset interface.
        dataset = Path(benchmark.contract["dataset"]["path"])
        prices = pd.read_csv(dataset / "canonical_timeline.csv")["gold_close"].to_numpy(float)
        model_rows = results.loc[(results.horizon == horizon) & (results.status == "complete"), "model"]
        for model in sorted(model_rows.unique()):
            group = predictions.loc[
                predictions.horizon.eq(horizon) & predictions.model.eq(model)
            ].sort_values("sample_id")
            ids = group.sample_id.to_numpy(dtype=int)
            if not np.array_equal(ids, eval_ids):
                raise ValueError(f"evaluation IDs differ for {model}, H{horizon}")
            expected_y = benchmark.batch(horizon, "evaluation")[2]
            if not np.allclose(group.actual.to_numpy(float), expected_y, rtol=1e-12, atol=1e-12):
                raise ValueError(f"targets differ from frozen benchmark for {model}, H{horizon}")
            if not np.isfinite(group.prediction.to_numpy(float)).all():
                raise ValueError(f"nonfinite predictions for {model}, H{horizon}")

            for split, split_ids in (("test", test_ids_by_h[horizon]),
                                     ("backtest", backtest_ids_by_h[horizon])):
                positions = np.searchsorted(ids, split_ids)
                if not np.array_equal(ids[positions], split_ids):
                    raise ValueError("partition sample IDs missing from predictions")
                forecast = group.prediction.to_numpy(float)[positions]
                actual = group.actual.to_numpy(float)[positions]
                start = int(split_ids[0])
                end = int(split_ids[-1] + horizon)
                signal = np.zeros(end - start + 1, dtype=float)
                signal[split_ids - start] = np.sign(forecast)
                dates = pd.Index(benchmark.dates[start:end + 1])
                for cost in COSTS:
                    curve, trades = simulate_strategy(
                        signal, prices[start:end + 1], dates,
                        BacktestConfig(horizon=horizon, cost_bps_per_side=cost),
                    )
                    trading = trading_metrics(curve, trades, annualization_periods=252)
                    forecast_metrics = forecasting_metrics(actual, forecast)
                    metric_rows.append({"split": split, "model": model, "horizon": horizon,
                                        "sample_count": len(split_ids), "cost_bps_per_side": cost,
                                        **forecast_metrics, **trading})
                    if cost == 5.0:
                        curve_rows.append(curve.assign(split=split, model=model, horizon=horizon))
                        trade_rows.append(trades.assign(split=split, model=model, horizon=horizon))

        for split, split_ids in (("test", test_ids_by_h[horizon]),
                                 ("backtest", backtest_ids_by_h[horizon])):
            start, end = int(split_ids[0]), int(split_ids[-1] + horizon)
            dates = benchmark.dates[start:end + 1]
            buy_hold = prices[start:end + 1] / prices[start]
            curve_rows.append(pd.DataFrame({
                "date": dates, "equity": buy_hold, "position": 1.0,
                "cash_balance": 0.0, "position_notional": buy_hold,
                "split": split, "model": "gold_buy_and_hold", "horizon": horizon,
            }))
            curve_rows.append(pd.DataFrame({
                "date": dates, "equity": 1.0, "position": 0.0,
                "cash_balance": 1.0, "position_notional": 0.0,
                "split": split, "model": "cash_zero_return", "horizon": horizon,
            }))

    metric_frame = pd.DataFrame(metric_rows)
    metric_frame.to_csv(output / "metrics.csv", index=False, float_format="%.17g")
    curve_frame = pd.concat(curve_rows, ignore_index=True)
    curve_frame.to_csv(output / "equity_curves.csv", index=False, float_format="%.17g")
    if trade_rows:
        pd.concat(trade_rows, ignore_index=True).to_csv(output / "trades.csv", index=False,
                                                         float_format="%.17g")
    primary = metric_frame.loc[metric_frame.cost_bps_per_side.eq(5.0)].copy()
    primary["return_rank"] = primary.groupby(["split", "horizon"])["net_cumulative_return"].rank(
        ascending=False, method="min")
    primary["rmse_rank"] = primary.groupby(["split", "horizon"])["return_rmse"].rank(method="min")
    primary.sort_values(["split", "horizon", "return_rank", "rmse_rank"]).to_csv(
        output / "tournament.csv", index=False, float_format="%.17g")
    test_winners = (primary.loc[primary.split.eq("test")]
                    .sort_values(["horizon", "return_rank", "rmse_rank"])
                    .groupby("horizon", as_index=False).first())
    backtest_winners = primary.loc[primary.split.eq("backtest")].merge(
        test_winners[["horizon", "model"]], on=["horizon", "model"], how="inner",
        validate="one_to_one", suffixes=("", "_test_selected"))
    if len(backtest_winners) != 3:
        raise ValueError("could not carry each test-selected model into the backtest")
    backtest_winners.to_csv(output / "test_selected_backtest.csv", index=False, float_format="%.17g")

    summary = [
        "# Stability selector: separated test and one-year backtest", "",
        "Train ends before the frozen validation block. Feature selection uses only training data.",
        "Validation is used for existing model early stopping. Test is the first evaluation year; "
        "backtest is the final year, 2025-11-06 through 2026-11-05, with horizon-crossing test targets purged.",
        "The dataset and earlier evaluation forecasts have already been inspected in prior runs, so this is exploratory, not an untouched prospective backtest.",
        "Trading convention: prediction sign, 1x, hold H observations, ignore signals while invested, costs 0/5/10 bps per side; features' availability before execution remains unverified.", "",
        "## Test-selected models evaluated on the later backtest", "",
        "The model is selected only by the first test period's net return at 5 bps/side. "
        "Backtest metrics below are reported for that fixed model; do not use the full backtest leaderboard to select a winner.", "",
        "| Horizon | Test-selected model | Test net return | Backtest net return | Backtest Sharpe | Backtest max drawdown | Backtest RMSE | Backtest trades |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in backtest_winners.sort_values("horizon").itertuples():
        test_row = test_winners.loc[test_winners.horizon.eq(row.horizon)].iloc[0]
        summary.append(f"| H{row.horizon} | {row.model} | {test_row.net_cumulative_return:.2%} | "
                       f"{row.net_cumulative_return:.2%} | {row.sharpe_ratio:.3f} | "
                       f"{row.maximum_drawdown:.2%} | {row.return_rmse:.6f} | {row.trade_count} |")
    (output / "report.md").write_text("\n".join(summary) + "\n")

    for split in ("test", "backtest"):
        for horizon in (1, 5, 20):
            leaders = primary.loc[primary.split.eq(split) & primary.horizon.eq(horizon)].nsmallest(5, "return_rank")
            fig, ax = plt.subplots(figsize=(12, 6))
            for row in leaders.itertuples():
                curve = curve_frame.loc[curve_frame.split.eq(split) & curve_frame.horizon.eq(horizon)
                                        & curve_frame.model.eq(row.model)]
                ax.plot(curve.date, curve.equity, label=f"{row.model} ({row.net_cumulative_return:.1%})")
            for model in ("gold_buy_and_hold", "cash_zero_return"):
                curve = curve_frame.loc[curve_frame.split.eq(split) & curve_frame.horizon.eq(horizon)
                                        & curve_frame.model.eq(model)]
                ax.plot(curve.date, curve.equity, linestyle="--", label=model)
            ax.set(title=f"{split.title()} equity tournament H{horizon}, 5 bps/side",
                   xlabel="Observation date", ylabel="Equity (initial = 1.0)")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)
            fig.autofmt_xdate()
            fig.tight_layout()
            fig.savefig(output / f"{split}_equity_h{horizon}.png", dpi=150)
            plt.close(fig)

    metadata = {
        "protocol": "gold-stability-feature-test-backtest-v1",
        "status": "EXPLORATORY_PREVIOUSLY_INSPECTED_DATA_UNVERIFIED_FEATURE_TIMING",
        "source_run": str(source), "source_manifest_sha256": sha256_file(source / "manifest.json"),
        "source_predictions_sha256": sha256_file(predictions_path),
        "contract_sha256": benchmark.contract_sha256,
        "train_rows": benchmark.contract["split"]["validation_start"],
        "validation_rows": benchmark.contract["split"]["evaluation_start"] - benchmark.contract["split"]["validation_start"],
        "test_start": str(timeline_dates[test_ids_by_h[1][0]].date()),
        "backtest_start": BACKTEST_START,
        "backtest_end": str(timeline_dates[-1].date()),
        "backtest_calendar_days": int((timeline_dates[-1] - pd.Timestamp(BACKTEST_START)).days + 1),
        "costs_bps_per_side": list(COSTS),
    }
    (output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(run(args.source, args.output))
