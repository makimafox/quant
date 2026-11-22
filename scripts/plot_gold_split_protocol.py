"""Plot the frozen train/validation/test/backtest split and selector folds."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

from quant.models.gold_benchmark_data import load_benchmark, sha256_file


ROOT = Path(__file__).resolve().parents[1]
BACKTEST_START = pd.Timestamp("2025-11-06")


def run(output: Path) -> Path:
    if output.exists():
        raise ValueError("output exists; choose a new directory")
    benchmark = load_benchmark()
    output.mkdir(parents=True, exist_ok=False)
    dates = pd.to_datetime(benchmark.dates)
    backtest_row = int(np.searchsorted(dates, BACKTEST_START))
    if dates[backtest_row] != BACKTEST_START:
        raise ValueError("backtest boundary missing from canonical timeline")
    split = benchmark.contract["split"]
    selection_rows, partition_rows = [], []
    colors = {"fit": "#2563eb", "purge": "#dc2626", "rank": "#f59e0b",
              "train": "#2563eb", "validation": "#8b5cf6",
              "test": "#64748b", "backtest": "#16a34a"}

    fig, axes = plt.subplots(3, 1, figsize=(18, 12), sharex=True)
    for ax, horizon in zip(axes, (1, 5, 20)):
        train_ids = benchmark.batch(horizon, "train")[0]
        validation_ids = benchmark.batch(horizon, "validation")[0]
        evaluation_ids = benchmark.batch(horizon, "evaluation")[0]
        test_ids = evaluation_ids[(evaluation_ids >= split["evaluation_start"])
                                  & (evaluation_ids + horizon < backtest_row)]
        backtest_ids = evaluation_ids[(evaluation_ids >= backtest_row)
                                      & (evaluation_ids + horizon < len(dates))]
        if not len(test_ids) or not len(backtest_ids):
            raise ValueError(f"empty held-out partition for H{horizon}")

        partitions = [
            ("train", train_ids[0], train_ids[-1] + horizon, len(train_ids)),
            ("validation", validation_ids[0], validation_ids[-1] + horizon, len(validation_ids)),
            ("test", test_ids[0], test_ids[-1] + horizon, len(test_ids)),
            ("backtest", backtest_row, len(dates) - 1, len(backtest_ids)),
        ]
        for name, start, end, count in partitions:
            partition_rows.append({"horizon": horizon, "partition": name, "samples": count,
                                   "sample_start": str(dates[start].date()),
                                   "sample_end_or_target_end": str(dates[end].date())})

        # Upper row displays the actual sample/target split chronology.
        y_split = 5.0
        for name, start, end, _ in partitions:
            ax.barh(y_split, dates[end] - dates[start], left=dates[start], height=0.48,
                    color=colors[name], edgecolor="white", linewidth=0.8)
        ax.text(dates[train_ids[0]], y_split + 0.34,
                f"Train {len(train_ids)}", color=colors["train"], fontsize=8)
        ax.text(dates[validation_ids[0]], y_split + 0.34,
                f"Validation {len(validation_ids)}", color=colors["validation"], fontsize=8)
        ax.text(dates[test_ids[0]], y_split + 0.34,
                f"Test {len(test_ids)}", color=colors["test"], fontsize=8)
        ax.text(BACKTEST_START, y_split + 0.34,
                f"Backtest {len(backtest_ids)}; 365 days", color=colors["backtest"], fontsize=8)

        # Four ranking windows are all inside the train samples. Each fold fits
        # on the earlier prefix and leaves H labels out before the rank window.
        n = len(train_ids)
        edges = np.linspace(0.55, 0.95, 5)
        for fold, (left, right) in enumerate(zip(edges[:-1], edges[1:]), start=1):
            start, end = int(round(n * left)), int(round(n * right))
            fit_end = start - horizon
            fit_start_date = dates[train_ids[0]]
            fit_end_date = dates[train_ids[fit_end - 1] + horizon]
            purge_start = dates[train_ids[fit_end]]
            purge_end = dates[train_ids[start - 1]]
            rank_start = dates[train_ids[start]]
            rank_end = dates[train_ids[end - 1]]
            y = 4.05 - (fold - 1) * 0.82
            ax.barh(y, fit_end_date - fit_start_date, left=fit_start_date, height=0.34,
                    color=colors["fit"], alpha=0.28)
            ax.barh(y, max(rank_end - rank_start, pd.Timedelta(days=1)), left=rank_start,
                    height=0.34, color=colors["rank"], alpha=0.92)
            purge_width = max(purge_end - purge_start, pd.Timedelta(days=1))
            ax.barh(y, purge_width, left=purge_start, height=0.34,
                    color=colors["purge"], alpha=0.75, hatch="///")
            ax.text(dates[train_ids[0]], y + 0.22, f"Fold {fold}", fontsize=7,
                    color="#334155", va="bottom")
            selection_rows.append({
                "horizon": horizon, "fold": fold, "selector_fit_samples": fit_end,
                "purged_training_samples": horizon, "ranking_samples": end - start,
                "selector_fit_last_target_date": str(fit_end_date.date()),
                "purge_sample_origin_start": str(purge_start.date()),
                "purge_sample_origin_end": str(purge_end.date()),
                "ranking_origin_start": str(rank_start.date()),
                "ranking_origin_end": str(rank_end.date()),
            })

        ax.set_title(f"H{horizon}: train {len(train_ids)} / validation {len(validation_ids)} / "
                     f"test {len(test_ids)} / backtest {len(backtest_ids)} sample origins",
                     loc="left", fontsize=11, weight="bold")
        ax.set_yticks([1.59, 2.41, 3.23, 4.05, 4.87, 5.0])
        ax.set_yticklabels(["Fold 4", "Fold 3", "Fold 2", "Fold 1", "", "Outer split"], fontsize=8)
        ax.set_ylim(1.15, 5.72)
        ax.grid(axis="x", alpha=0.2)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)

    axes[-1].xaxis.set_major_locator(mdates.YearLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].set_xlim(pd.Timestamp("2016-07-01"), pd.Timestamp("2026-12-01"))
    axes[-1].set_xlabel("Observation date")
    legend = [
        mpatches.Patch(color=colors["train"], label="Train partition"),
        mpatches.Patch(color=colors["validation"], label="Validation (early stopping)"),
        mpatches.Patch(color=colors["test"], label="Test (first evaluation year)"),
        mpatches.Patch(color=colors["backtest"], label="Backtest (last 365 days)"),
        mpatches.Patch(color=colors["fit"], alpha=0.28, label="Selector fit prefix within train"),
        mpatches.Patch(color=colors["purge"], hatch="///", label="Purged H training samples"),
        mpatches.Patch(color=colors["rank"], label="Ranking window within train"),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.015), fontsize=8)
    fig.suptitle("Gold feature-selection and evaluation splits", fontsize=16, y=0.99)
    fig.text(0.5, 0.955,
             "All selector folds stay inside train; test targets crossing into backtest are purged. "
             "Backtest: 2025-11-06–2026-11-05. Each sample uses an 8-observation input window.",
             ha="center", fontsize=9, color="#334155")
    fig.tight_layout(rect=(0.03, 0.07, 0.99, 0.94))
    fig.savefig(output / "gold_train_test_backtest_folds.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    pd.DataFrame(partition_rows).to_csv(output / "partition_dates_and_counts.csv", index=False)
    pd.DataFrame(selection_rows).to_csv(output / "selector_fold_dates_and_counts.csv", index=False)
    manifest = {
        "protocol": "gold-stable-block-split-figure-v1",
        "contract_sha256": benchmark.contract_sha256,
        "backtest_start": BACKTEST_START.strftime("%Y-%m-%d"),
        "backtest_end": str(dates[-1].date()),
        "backtest_calendar_days_inclusive": int((dates[-1] - BACKTEST_START).days + 1),
        "ranking_windows": "55-65%, 65-75%, 75-85%, 85-95% of train sample origins",
        "selector_fit": "expanding chronological prefix; purge horizon labels before ranking window",
        "artifacts": {p.name: sha256_file(p) for p in output.iterdir() if p.is_file()},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(run(args.output))
