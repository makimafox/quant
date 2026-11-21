"""Backtest the stable-30 AutoGluon outer-fold forecasts on development rows only."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quant.eda.datasets import load_dataset
from quant.models.backtest import (
    BacktestConfig,
    simulate_strategy,
    technical_benchmark_signals,
)
from quant.models.metrics import trading_metrics


SOURCE_RUN = Path("reports/figures/gold_feature_importance/2026-11-19_stable30_autogluon_optimization")
DATASET = Path("data/processed/gold-model-dataset-all-features")
OUTPUT_ROOT = Path("reports/models/gold")
BOUNDARY = 2064
COST_SCENARIOS_BPS = (0.0, 5.0, 10.0)
HORIZONS = (1, 5, 20)


def _digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def _place_signals(
    rows: np.ndarray, values: np.ndarray, *, start: int, end: int,
) -> np.ndarray:
    result = np.zeros(end - start + 1, dtype=float)
    rows = np.asarray(rows, dtype=int)
    values = np.asarray(values, dtype=float)
    if rows.shape != values.shape or ((rows < start) | (rows > end)).any():
        raise ValueError("signal origins and values must be aligned inside the simulation interval")
    result[rows - start] = values
    return result


def _simulate(
    *,
    close: np.ndarray,
    dates: np.ndarray,
    start: int,
    end: int,
    origins: np.ndarray,
    signals: np.ndarray,
    horizon: int,
    cost_bps_per_side: float,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    dense = _place_signals(origins, signals, start=start, end=end)
    curve, trades = simulate_strategy(
        dense,
        close[start:end + 1],
        pd.Index(dates[start:end + 1]),
        BacktestConfig(
            horizon=horizon,
            cost_bps_per_side=cost_bps_per_side,
            financing_bps_per_observation=0.0,
            position_size=1.0,
            max_leverage=1.0,
        ),
    )
    metrics = trading_metrics(curve, trades, annualization_periods=252)
    return metrics, curve, trades


def run_backtest(
    source_run: Path = SOURCE_RUN,
    dataset_dir: Path = DATASET,
    output_root: Path = OUTPUT_ROOT,
) -> Path:
    source_manifest_path = source_run / "manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    if source_manifest.get("stable_feature_count") != 30:
        raise ValueError("source model run is not the stable-30 experiment")
    if source_manifest.get("validation_status", {}).get("all_prediction_targets_before_2064") is not True:
        raise ValueError("source run does not verify the strict development boundary")
    predictions_path = source_run / "outer_predictions.csv"
    expected_prediction_hash = source_manifest["output_sha256"]["outer_predictions.csv"]
    if _digest(predictions_path) != expected_prediction_hash:
        raise ValueError("source prediction artifact does not match its manifest hash")

    x, _, metadata, contract = load_dataset(dataset_dir, mode="exploratory_unverified")
    split_path = dataset_dir / contract["development_split"]["path"]
    split = json.loads(split_path.read_text(encoding="utf-8"))
    boundary = int(split["final_development_split"]["evaluation_row_indices"][0])
    if boundary != BOUNDARY:
        raise ValueError(f"unexpected inspected-period boundary: {boundary}")
    close = pd.to_numeric(metadata.origin_gold_close, errors="coerce").to_numpy(float)[:boundary]
    dates = pd.to_datetime(metadata.observation_date, errors="coerce").dt.strftime("%Y-%m-%d").to_numpy()[:boundary]
    if len(close) != boundary or not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError("invalid development-only canonical prices")

    predictions = pd.read_csv(predictions_path)
    if (predictions.target_end_index >= boundary).any():
        raise ValueError("a source forecast target reaches the inspected period")
    if predictions.feature_count.ne(30).any():
        raise ValueError("source predictions do not all use 30 features")
    if not predictions.model.isin(["autogluon", "ridge"]).all():
        raise ValueError("unexpected model in stable-30 prediction file")

    output_root.mkdir(parents=True, exist_ok=True)
    run_dir = output_root / f"stable30_autogluon_oof_backtest_{date.today().strftime('%Y%m%d')}"
    suffix = 2
    base = run_dir
    while run_dir.exists():
        run_dir = base.with_name(f"{base.name}_{suffix:02d}")
        suffix += 1
    run_dir.mkdir(parents=True)

    trade_rows: list[dict[str, Any]] = []
    curve_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    forecast_sources: list[dict[str, Any]] = []
    for horizon in HORIZONS:
        horizon_rows = predictions.loc[predictions.horizon.eq(horizon)]
        ag = horizon_rows.loc[horizon_rows.model.eq("autogluon")].sort_values("original_timeline_index")
        ridge = horizon_rows.loc[horizon_rows.model.eq("ridge")].sort_values("original_timeline_index")
        ag_origins = ag.original_timeline_index.to_numpy(dtype=int)
        ridge_origins = ridge.original_timeline_index.to_numpy(dtype=int)
        if not np.array_equal(ag_origins, ridge_origins):
            raise ValueError(f"AutoGluon and Ridge have different H{horizon} evaluation origins")
        origins = ag_origins
        if len(origins) == 0:
            raise ValueError(f"no H{horizon} outer-fold forecasts to backtest")
        start = int(origins.min())
        end = int(origins.max() + horizon)
        if end >= boundary:
            raise ValueError("a simulated trade would reach the inspected period")

        momentum_all = technical_benchmark_signals(close[:end + 1], momentum=True)
        mean_reversion_all = technical_benchmark_signals(close[:end + 1], momentum=False)
        raw_signals: dict[str, tuple[np.ndarray, np.ndarray]] = {
            "autogluon_stable30": (origins, np.sign(ag.predicted_return.to_numpy(float))),
            "ridge_stable30": (origins, np.sign(ridge.predicted_return.to_numpy(float))),
            "momentum_20": (origins, momentum_all[origins]),
            "mean_reversion_20": (origins, mean_reversion_all[origins]),
            "zero_signal": (origins, np.zeros(len(origins), dtype=float)),
        }
        for cost in COST_SCENARIOS_BPS:
            for model, (signal_origins, signal_values) in raw_signals.items():
                metrics, curve, trades = _simulate(
                    close=close,
                    dates=dates,
                    start=start,
                    end=end,
                    origins=signal_origins,
                    signals=signal_values,
                    horizon=horizon,
                    cost_bps_per_side=cost,
                )
                metric_rows.append({
                    "horizon": horizon,
                    "model": model,
                    "cost_bps_per_side": cost,
                    "signal_rule": "long if predicted arithmetic return > 0; short if < 0; otherwise flat",
                    "holding_rule": f"exit after {horizon} observed Gold rows; ignore signals while a trade is open",
                    "execution_rule": "signal uses prior feature-observation row; enter at origin Gold close",
                    "annualization_assumption": "252 observed Gold rows per year",
                    **metrics,
                })
                if cost == 5.0:
                    curve = curve.assign(horizon=horizon, model=model, cost_bps_per_side=cost)
                    curve_rows.extend(curve.to_dict(orient="records"))
                    if len(trades):
                        trades = trades.assign(horizon=horizon, model=model, cost_bps_per_side=cost)
                        trade_rows.extend(trades.to_dict(orient="records"))
        forecast_sources.append({
            "horizon": horizon,
            "evaluation_origins": len(origins),
            "first_origin_index": start,
            "last_origin_index": int(origins.max()),
            "last_trade_exit_index": end,
            "first_origin_date": dates[start],
            "last_exit_date": dates[end],
            "all_target_ends_before_boundary": bool((ag.target_end_index < boundary).all()),
        })

    metrics_frame = pd.DataFrame(metric_rows)
    metrics_frame.to_csv(run_dir / "trading_metrics.csv", index=False, float_format="%.17g")
    pd.DataFrame(trade_rows).to_csv(run_dir / "trades.csv", index=False, float_format="%.17g")
    pd.DataFrame(curve_rows).to_csv(run_dir / "equity_curves.csv", index=False, float_format="%.17g")
    metric_5bps = metrics_frame.loc[metrics_frame.cost_bps_per_side.eq(5.0)]
    summary_lines = [
        "# Stable-30 AutoGluon walk-forward backtest",
        "",
        "This backtest uses only the nine outer-fold development predictions from the stable-30 experiment. The inspected period beginning at row 2,064 was excluded. Feature observation timestamps precede the origin Gold close, so a signal is executed at that origin close; the backtest then holds for H observed rows and ignores new signals while the position is open.",
        "",
        "## Strategy assumptions",
        "",
        "- Long when predicted arithmetic return is positive; short when negative; flat at zero.",
        "- One-times exposure, no leverage above 1, no threshold tuning, no take-profit or stop-loss.",
        "- Exit at the forecast horizon. Five bps per side is the primary scenario; 0 and 10 bps per side are sensitivity cases.",
        "- Financing is set to zero because a funding schedule was unavailable. Annualized metrics assume 252 observed Gold rows per year.",
        "- Technical momentum, mean-reversion, and zero-signal strategies use the same forecast origins, holding period, and transaction-cost scenarios.",
        "",
        "## Net performance at 5 bps per side",
        "",
        "| Horizon | Strategy | Net cumulative return | Sharpe | Max drawdown | Trades |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in metric_5bps.itertuples():
        summary_lines.append(
            f"| H{row.horizon} | `{row.model}` | {row.net_cumulative_return:.2%} | "
            f"{row.sharpe_ratio if pd.notna(row.sharpe_ratio) else float('nan'):.3f} | "
            f"{row.maximum_drawdown:.2%} | {row.trade_count} |"
        )
    summary_lines.extend([
        "",
        "Complete risk, trade, and cost-sensitivity metrics are in `trading_metrics.csv`; individual closed trades are in `trades.csv`; equity histories at 5 bps per side are in `equity_curves.csv`.",
        "",
        "This is an exploratory backtest on development folds whose forecast results have already been inspected. Costs are scenario assumptions, source release/bar-completion times are unverified, and no live execution or economic profitability claim follows from this simulation.",
        "",
    ])
    (run_dir / "report.md").write_text("\n".join(summary_lines), encoding="utf-8")

    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (subprocess.CalledProcessError, OSError):
        commit = "unavailable"
    inputs = [
        predictions_path,
        source_manifest_path,
        dataset_dir / "X.csv",
        dataset_dir / "metadata.csv",
        dataset_dir / "contract.json",
        split_path,
        Path(__file__).resolve(),
        Path("src/quant/models/backtest.py"),
    ]
    artifacts = sorted(path for path in run_dir.rglob("*") if path.is_file() and path.name != "manifest.json")
    manifest = {
        "analysis": "stable30_autogluon_development_oof_backtest",
        "source_model_run": str(source_run),
        "source_model_manifest_sha256": _digest(source_manifest_path),
        "source_predictions_sha256": _digest(predictions_path),
        "dataset_path": str(dataset_dir),
        "input_sha256": {str(path): _digest(path) for path in inputs},
        "output_sha256": {str(path.relative_to(run_dir)): _digest(path) for path in artifacts},
        "development_boundary_exclusive": boundary,
        "holdout_rows_used": 0,
        "strategy_configuration": {
            "horizons": list(HORIZONS),
            "signal": "sign of predicted return; threshold 0; long-short",
            "position_size": 1.0,
            "max_leverage": 1.0,
            "execution": "next observed close, represented by origin Gold close because feature_observation_date precedes observation_date",
            "exit": "fixed H observed rows, no take-profit or stop-loss",
            "overlap": "ignore new signals while a trade is open",
            "cost_bps_per_side_scenarios": list(COST_SCENARIOS_BPS),
            "financing_bps_per_observation": 0.0,
            "annualization_observations_per_year": 252,
        },
        "evaluation_windows": forecast_sources,
        "validation_status": {
            "source_predictions_hash_verified": True,
            "all_forecast_targets_before_boundary": True,
            "all_simulated_trade_exits_before_boundary": all(row["last_trade_exit_index"] < boundary for row in forecast_sources),
            "autogluon_and_ridge_same_origins": True,
        },
        "code_version": {
            "git_commit": commit,
            "backtest_script_sha256": _digest(Path(__file__).resolve()),
            "backtest_module_sha256": _digest(Path("src/quant/models/backtest.py")),
        },
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, default=SOURCE_RUN)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()
    print(run_backtest(args.source_run, args.dataset, args.output_root))


if __name__ == "__main__":
    main()
