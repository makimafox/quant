"""Reconstruct Gold price metrics from the saved real-data return forecasts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "reports/models/gold/ab-suite-2026-11-23-skip-delta-capped-v1/runs/baseline"
OUT = ROOT / "reports/gold_close_rmse_audit"
HORIZONS = (1, 5, 20)
PRIMARY_MODEL = "autogluon"


def _scores(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float | int]:
    error = np.asarray(predicted, dtype=float) - np.asarray(actual, dtype=float)
    denominator = float(np.sum((actual - np.mean(actual)) ** 2))
    return {
        "rmse_usd_per_oz": float(np.sqrt(np.mean(error**2))),
        "mae_usd_per_oz": float(np.mean(np.abs(error))),
        "r2_price_level": float(1.0 - np.sum(error**2) / denominator),
        "n": int(len(actual)),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    timeline = pd.read_csv(RUN / "training/benchmark_timeline.csv", parse_dates=["observation_date"])
    saved = pd.read_csv(RUN / "training/predictions.csv")
    closes = timeline.gold_close.to_numpy(float)
    dates = pd.to_datetime(timeline.observation_date).to_numpy()
    settings = json.loads((RUN / "training/settings.json").read_text())
    train_end = int(settings["split"]["evaluation_start"])

    score_rows: list[dict] = []
    exports: list[pd.DataFrame] = []
    for horizon in HORIZONS:
        model_rows = saved.loc[saved.horizon.eq(horizon)]
        ids_all = np.sort(model_rows.sample_id.unique().astype(int))
        if len(ids_all) == 0 or ids_all.min() < 0 or ids_all.max() + horizon >= len(closes):
            raise ValueError(f"invalid canonical sample IDs at horizon {horizon}")
        origin = closes[ids_all]
        actual = closes[ids_all + horizon]
        eval_returns = np.log(actual / origin)
        mean_price = float(np.mean(closes[: max(1, train_end - horizon)]))
        baseline_predictions = {
            "last_close_persistence": origin,
            "zero_return": origin.copy(),
            "training_mean_price": np.full(len(ids_all), mean_price),
        }
        for baseline_name, prediction in baseline_predictions.items():
            score_rows.append({"model": baseline_name, "horizon": horizon,
                               **_scores(actual, prediction)})

        for model, group in model_rows.groupby("model", sort=True):
            group = group.set_index("sample_id").reindex(ids_all)
            if group.prediction.isna().any() or not np.array_equal(group.actual.to_numpy(float), eval_returns):
                raise ValueError(f"saved predictions do not align with canonical target for {model} h={horizon}")
            predicted_close = origin * np.exp(group.prediction.to_numpy(float))
            score_rows.append({"model": model, "horizon": horizon,
                               **_scores(actual, predicted_close),
                               "return_rmse": float(np.sqrt(np.mean((group.prediction.to_numpy(float) - eval_returns) ** 2)))})

        primary = model_rows.loc[model_rows.model.eq(PRIMARY_MODEL)].set_index("sample_id").reindex(ids_all)
        if primary.prediction.isna().any():
            raise ValueError(f"primary model {PRIMARY_MODEL} missing h={horizon}")
        predicted_close = origin * np.exp(primary.prediction.to_numpy(float))
        baseline = origin
        detail = pd.DataFrame({
            "input_date": pd.to_datetime(dates[ids_all]).strftime("%Y-%m-%d"),
            "target_date": pd.to_datetime(dates[ids_all + horizon]).strftime("%Y-%m-%d"),
            "horizon": horizon,
            "input_close_usd": origin,
            "actual_close_usd": actual,
            "predicted_close_usd": predicted_close,
            "absolute_error_usd": np.abs(predicted_close - actual),
            "squared_error_usd2": (predicted_close - actual) ** 2,
            "baseline_predicted_close_usd": baseline,
            "baseline_absolute_error_usd": np.abs(baseline - actual),
            "sample_id": ids_all,
            "predicted_log_return": primary.prediction.to_numpy(float),
            "actual_log_return": eval_returns,
        })
        exports.append(detail)
        detail.to_csv(OUT / f"predictions_h{horizon}_autogluon.csv", index=False, float_format="%.12g")
        detail.head(20).to_csv(OUT / f"first20_h{horizon}.csv", index=False)
        detail.tail(20).to_csv(OUT / f"last20_h{horizon}.csv", index=False)
        detail.nlargest(20, "absolute_error_usd").to_csv(OUT / f"largest_errors20_h{horizon}.csv", index=False)
        detail.nsmallest(20, "absolute_error_usd").to_csv(OUT / f"smallest_errors20_h{horizon}.csv", index=False)

        fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
        x = pd.to_datetime(detail.target_date)
        axes[0].plot(x, actual, label="Actual close", linewidth=1.0)
        axes[0].plot(x, predicted_close, label="Autogluon forecast", linewidth=1.0)
        axes[0].plot(x, baseline, label="Last close / zero return", linewidth=0.8, alpha=0.8)
        axes[0].set_ylabel("Gold close (USD/oz)")
        axes[0].legend()
        axes[0].grid(alpha=0.2)
        axes[1].axhline(0, color="black", linewidth=0.7)
        axes[1].plot(x, predicted_close - actual, linewidth=0.8)
        axes[1].set_ylabel("Residual (USD/oz)")
        axes[1].set_xlabel("Target date")
        axes[1].grid(alpha=0.2)
        fig.suptitle(f"Gold Close forecast audit · H{horizon} · held-out predictions")
        fig.tight_layout()
        fig.savefig(OUT / f"actual_vs_predicted_residual_h{horizon}.png", dpi=160)
        plt.close(fig)

    scores = pd.DataFrame(score_rows)
    scores.to_csv(OUT / "benchmark_metrics.csv", index=False, float_format="%.12g")
    pd.concat(exports, ignore_index=True).to_csv(OUT / "predictions_autogluon_all_horizons.csv", index=False, float_format="%.12g")
    print(scores.loc[scores.model.isin(["last_close_persistence", "training_mean_price", PRIMARY_MODEL])]
          .sort_values(["horizon", "model"]).to_string(index=False))
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
