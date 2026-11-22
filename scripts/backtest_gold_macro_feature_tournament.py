"""Backtest and rank the paired original-vs-macro Gold feature runs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from quant.models.backtest import BacktestConfig, simulate_strategy
from quant.models.gold_benchmark_data import sha256_file
from quant.models.metrics import forecasting_metrics, trading_metrics


ROOT = Path(__file__).resolve().parents[1]
CLEANED = ROOT / "src" / "quant" / "data" / "cleaned"
GOLD_RUNS = ROOT / "reports" / "models" / "gold"
RUNS = {
    "original": GOLD_RUNS / "macro-feature-40-original-permutation-20261122",
    "combined": GOLD_RUNS / "macro-feature-40-combined-permutation-20261122",
}
HORIZONS = (1, 5, 20)
COSTS = (0.0, 5.0, 10.0)


def run(output: Path) -> Path:
    if output.exists():
        raise ValueError("output exists; choose a new directory")
    predictions = {scope: pd.read_csv(path / "predictions.csv") for scope, path in RUNS.items()}
    results = {scope: pd.read_csv(path / "results.csv") for scope, path in RUNS.items()}
    output.mkdir(parents=True, exist_ok=False)
    metrics_rows, curves, trades_out = [], [], []
    references = {}

    for horizon in HORIZONS:
        frame = pd.read_csv(CLEANED / f"h{horizon}_feature.csv", parse_dates=["trade_date"])
        closes = frame["gold_close"].to_numpy(float)
        dates = frame["trade_date"]
        parts = {}
        for scope in RUNS:
            rows = predictions[scope].loc[predictions[scope].horizon.eq(horizon)]
            if rows.duplicated(["model", "sample_id"]).any():
                raise ValueError(f"duplicate predictions: {scope}, h={horizon}")
            parts[scope] = rows
        if not np.array_equal(
            parts["original"].sort_values(["model", "sample_id"])[["model", "sample_id"]].to_numpy(),
            parts["combined"].sort_values(["model", "sample_id"])[["model", "sample_id"]].to_numpy(),
        ):
            raise ValueError(f"paired forecast origins differ at h={horizon}")

        for scope, rows in parts.items():
            for model, group in rows.groupby("model", sort=True):
                group = group.sort_values("sample_id")
                ids = group["sample_id"].to_numpy(dtype=int)
                actual = group["actual"].to_numpy(float)
                forecast = group["prediction"].to_numpy(float)
                if not np.isfinite(forecast).all() or not np.isfinite(actual).all():
                    raise ValueError(f"non-finite prediction rows: {scope}, {model}, h={horizon}")
                expected = np.log(closes[ids + horizon] / closes[ids])
                if not np.allclose(actual, expected, rtol=1e-12, atol=1e-12):
                    raise ValueError(f"targets do not match Gold closes: {scope}, {model}, h={horizon}")
                start, end = int(ids[0]), int(ids[-1] + horizon)
                signal = np.zeros(end - start + 1, dtype=float)
                signal[ids - start] = np.sign(forecast)
                aligned_close = closes[start:end + 1]
                aligned_dates = pd.Index(dates.iloc[start:end + 1].astype(str))
                forecast_score = forecasting_metrics(actual, forecast)
                for cost in COSTS:
                    curve, trades = simulate_strategy(
                        signal, aligned_close, aligned_dates,
                        BacktestConfig(horizon=horizon, cost_bps_per_side=cost),
                    )
                    trading_score = trading_metrics(curve, trades, annualization_periods=252)
                    metrics_rows.append({
                        "feature_scope": scope, "model": model, "horizon": horizon,
                        "cost_bps_per_side": cost, **forecast_score, **trading_score,
                    })
                    if cost == 5.0:
                        curves.append(curve.assign(feature_scope=scope, model=model, horizon=horizon))
                        trades_out.append(trades.assign(feature_scope=scope, model=model, horizon=horizon))

        # Buy-and-hold and cash are visual reference lines, not tournament entries.
        first = int(parts["original"].sample_id.min())
        last = int(parts["original"].sample_id.max() + horizon)
        ref_dates = dates.iloc[first:last + 1].astype(str).to_numpy()
        ref_prices = closes[first:last + 1]
        references[horizon] = (ref_dates, ref_prices)
        ref_frame = pd.DataFrame({"date": ref_dates, "equity": ref_prices / ref_prices[0],
                                  "position": 1.0, "cash_balance": 0.0,
                                  "position_notional": ref_prices / ref_prices[0],
                                  "feature_scope": "benchmark", "model": "gold_buy_and_hold",
                                  "horizon": horizon})
        cash_frame = ref_frame.copy()
        cash_frame[["equity", "position_notional"]] = 1.0, 0.0
        cash_frame["position"] = 0.0
        cash_frame["cash_balance"] = 1.0
        curves.extend([ref_frame, cash_frame.assign(model="cash_zero_return")])

    metric_frame = pd.DataFrame(metrics_rows)
    metric_frame.to_csv(output / "trading_metrics.csv", index=False, float_format="%.17g")
    curve_frame = pd.concat(curves, ignore_index=True)
    curve_frame.to_csv(output / "equity_curves.csv", index=False, float_format="%.17g")
    pd.concat(trades_out, ignore_index=True).to_csv(output / "trades.csv", index=False, float_format="%.17g")

    primary = metric_frame.loc[metric_frame.cost_bps_per_side.eq(5.0)].copy()
    primary["forecast_rank"] = primary.groupby(["feature_scope", "horizon"])["return_rmse"].rank(method="min")
    primary["equity_rank"] = primary.groupby(["feature_scope", "horizon"])["net_cumulative_return"].rank(
        ascending=False, method="min"
    )
    primary = primary.sort_values(["horizon", "feature_scope", "equity_rank", "forecast_rank"])
    primary.to_csv(output / "tournament.csv", index=False, float_format="%.17g")
    pivot = primary.pivot(index=["model", "horizon"], columns="feature_scope",
                          values=["net_cumulative_return", "sharpe_ratio", "maximum_drawdown", "return_rmse"])
    pivot.columns = [f"{metric}_{scope}" for metric, scope in pivot.columns]
    paired = pivot.reset_index()
    for metric in ("net_cumulative_return", "sharpe_ratio", "maximum_drawdown", "return_rmse"):
        paired[f"{metric}_combined_minus_original"] = paired[f"{metric}_combined"] - paired[f"{metric}_original"]
    paired.to_csv(output / "paired_tournament_comparison.csv", index=False, float_format="%.17g")

    report = [
        "# Gold macro feature model tournaments", "",
        "Exploratory fold-3 validation simulation; it is not an untouched holdout.",
        "Signals use the sign of the predicted log return. The existing repository",
        "backtest convention enters at the origin close, holds up to H observed rows,",
        "ignores signals while invested, uses 1x exposure, zero financing, and charges",
        "0/5/10 bps per side. Feature availability before that close is unverified,",
        "so equity results are descriptive and not executable-performance evidence.",
        "Tournament rank is based on net cumulative return at 5 bps per side; forecast",
        "RMSE rank is reported separately. Sharpe annualizes using 252 observed rows.", "",
        "## Tournament leaders at 5 bps per side", "",
        "| Feature set | Horizon | Model | Net cumulative return | Sharpe | Max drawdown | RMSE |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for (scope, horizon), group in primary.groupby(["feature_scope", "horizon"]):
        row = group.sort_values(["equity_rank", "forecast_rank"]).iloc[0]
        report.append(
            f"| {scope} | H{horizon} | {row.model} | {row.net_cumulative_return:.2%} | "
            f"{row.sharpe_ratio:.3f} | {row.maximum_drawdown:.2%} | {row.return_rmse:.6f} |"
        )
    (output / "report.md").write_text("\n".join(report) + "\n")

    for horizon in HORIZONS:
        ref_dates, ref_prices = references[horizon]
        chosen = primary.loc[primary.horizon.eq(horizon)].sort_values("equity_rank").groupby(
            "feature_scope", sort=False
        ).head(5)
        fig, ax = plt.subplots(figsize=(12, 7))
        ax.plot(ref_dates, ref_prices / ref_prices[0], color="black", linewidth=1.5,
                linestyle="--", label="Gold buy and hold")
        ax.axhline(1.0, color="gray", linewidth=0.8, label="Cash")
        for row in chosen.itertuples():
            line = curve_frame.loc[
                curve_frame.feature_scope.eq(row.feature_scope)
                & curve_frame.model.eq(row.model) & curve_frame.horizon.eq(horizon)
            ].dropna(subset=["equity"])
            ax.plot(line.date, line.equity,
                    label=f"{row.feature_scope}: {row.model} ({row.net_cumulative_return:.1%})")
        ax.set(title=f"Fold-3 validation equity tournament, H{horizon}, 5 bps/side",
               xlabel="Gold observation date", ylabel="Equity (initial = 1.0)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, ncol=2)
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(output / f"equity_tournament_h{horizon}.png", dpi=160)
        plt.close(fig)

    input_paths = [path / filename for path in RUNS.values()
                   for filename in ("manifest.json", "predictions.csv")]
    artifacts = {path.name: sha256_file(path) for path in output.iterdir() if path.is_file()}
    metadata = {
        "protocol": "gold-macro-feature-fold3-equity-tournament-v1",
        "status": "EXPLORATORY_UNVERIFIED_TIMING",
        "input_run_hashes": {str(path): sha256_file(path) for path in input_paths},
        "backtest_engine_sha256": sha256_file(ROOT / "src/quant/models/backtest.py"),
        "metrics_sha256": sha256_file(ROOT / "src/quant/models/metrics.py"),
        "cost_scenarios_bps_per_side": list(COSTS), "primary_tournament_cost_bps_per_side": 5.0,
        "artifacts": artifacts,
    }
    (output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.output))


if __name__ == "__main__":
    main()
