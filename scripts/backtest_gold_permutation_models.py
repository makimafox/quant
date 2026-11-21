"""Backtest a completed controlled permutation-selected model run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quant.models.backtest import BacktestConfig, simulate_strategy
from quant.models.gold_benchmark_data import assert_contract_unchanged, load_benchmark, sha256_file
from quant.models.metrics import trading_metrics
from quant.models.unified_research_pipeline import _canonical_inputs


def run(source: Path) -> Path:
    manifest_path = source / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    predictions_path = source / "predictions.csv"
    if sha256_file(predictions_path) != manifest["artifacts"]["predictions.csv"]:
        raise ValueError("prediction file does not match the training manifest")
    benchmark = load_benchmark()
    _, timeline, _, _, closes, _ = _canonical_inputs(Path(benchmark.contract["dataset"]["path"]))
    predictions = pd.read_csv(predictions_path)
    models = manifest["settings"]["models"]
    horizons = manifest["settings"]["horizons"]
    if predictions.duplicated(["model", "horizon", "sample_id"]).any():
        raise ValueError("duplicate model predictions")
    if set(predictions.model) != set(models) or set(predictions.horizon) != set(horizons):
        raise ValueError("predictions do not cover all configured models and horizons")
    dates = timeline["observation_date"].astype(str).to_numpy()
    output = source / "trading_backtest"
    output.mkdir(exist_ok=False)
    metrics_rows, curves, trades_list = [], [], []
    for horizon in horizons:
        expected_ids, _, expected_targets = benchmark.batch(horizon, "evaluation")
        for model in models:
            rows = predictions[(predictions.horizon == horizon) & (predictions.model == model)].sort_values("sample_id")
            ids = rows.sample_id.to_numpy(dtype=int)
            if not np.array_equal(ids, expected_ids) or not np.allclose(rows.actual, expected_targets, rtol=1e-12, atol=1e-12):
                raise ValueError(f"unaligned predictions for {model} H{horizon}")
            if not np.isfinite(rows.prediction).all():
                raise ValueError("nonfinite predictions")
            start, end = int(ids[0]), int(ids[-1] + horizon)
            signals = np.zeros(end - start + 1)
            signals[ids - start] = np.sign(rows.prediction.to_numpy())
            for cost in (0.0, 5.0, 10.0):
                curve, trades = simulate_strategy(signals, closes[start:end + 1], pd.Index(dates[start:end + 1]),
                    BacktestConfig(horizon=horizon, cost_bps_per_side=cost))
                metrics = trading_metrics(curve, trades, annualization_periods=252)
                metrics_rows.append({"model": model, "horizon": horizon, "cost_bps_per_side": cost, **metrics})
                if cost == 5.0:
                    curves.append(curve.assign(model=model, horizon=horizon))
                    trades_list.append(trades.assign(model=model, horizon=horizon))
    frame = pd.DataFrame(metrics_rows)
    frame.to_csv(output / "trading_metrics.csv", index=False, float_format="%.17g")
    pd.concat(curves, ignore_index=True).to_csv(output / "equity_curves.csv", index=False, float_format="%.17g")
    pd.concat(trades_list, ignore_index=True).to_csv(output / "trades.csv", index=False, float_format="%.17g")
    lines = ["# Gold model trading backtest", "", "Exploratory simulation on the previously inspected evaluation period; source timing is unverified. All models share the frozen samples for each horizon. Forecasts are log returns; their sign determines the position.", "", "Enter at the origin close, long for a positive forecast and short for a negative forecast; hold H observed rows and ignore signals while invested. This assumes features are available before the origin close, which has not been verified. Exposure is 1x; financing is zero. Costs of 0, 5 and 10 bps per side are simulated. Sharpe uses 252 observed rows per year. Returns are compounded and are not annualized.", "", "## Results at 5 bps per side", "", "| Model | Horizon | Net return | Sharpe | Max drawdown | Trades |", "|---|---:|---:|---:|---:|---:|"]
    for row in frame[frame.cost_bps_per_side.eq(5)].itertuples():
        lines.append(f"| {row.model} | H{row.horizon} | {row.net_cumulative_return:.2%} | {row.sharpe_ratio:.3f} | {row.maximum_drawdown:.2%} | {row.trade_count} |")
    (output / "report.md").write_text("\n".join(lines) + "\n")
    assert_contract_unchanged(benchmark.contract)
    metadata = {"status": "EXPLORATORY_UNVERIFIED_TIMING", "training_manifest_sha256": sha256_file(manifest_path), "predictions_sha256": sha256_file(predictions_path), "contract_sha256": benchmark.contract_sha256, "backtest_script_sha256": sha256_file(Path(__file__)), "backtest_engine_sha256": sha256_file(Path("src/quant/models/backtest.py")), "metrics_code_sha256": sha256_file(Path("src/quant/models/metrics.py")), "artifacts": {p.name: sha256_file(p) for p in output.iterdir() if p.is_file()}}
    (output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    print(run(parser.parse_args().source))
