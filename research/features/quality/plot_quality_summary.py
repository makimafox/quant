"""Create the Phase 69 descriptive feature-quality figure from stored artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
MATRIX = ROOT / "research/features/matrices/2026-11-13_snapshot_783"
QUALITY = ROOT / "research/features/quality"
OUTPUT = ROOT / "reports/figures/phase69_feature_quality.png"


def main() -> None:
    registry = json.loads((QUALITY / "feature_quality_registry.json").read_text())
    redund = json.loads((QUALITY / "redundancy_analysis.json").read_text())
    counts = {}
    for feature in registry["features"]:
        disposition = feature["recommended_descriptive_library_disposition"]
        counts[disposition] = counts.get(disposition, 0) + 1

    pairs = []
    for group in redund["groups"]:
        for pair in group["pairs"]:
            a, b = pair["feature_a"].split("@", 1)[0], pair["feature_b"].split("@", 1)[0]
            if {a, b} == {"parkinson_volatility_20", "garman_klass_volatility_20"}:
                pairs.append((group["instrument"], pair["spearman_rho"], pair["paired_finite_n"]))
    pairs.sort()

    macro = pd.read_csv(MATRIX / "macro_indicators.csv")
    cpi = macro.loc[macro["instrument_id"].eq("CPIAUCSL")].copy()
    cpi["observation_timestamp"] = pd.to_datetime(cpi["observation_timestamp"], utc=True)
    cpi = cpi.sort_values("observation_timestamp", kind="mergesort").reset_index(drop=True)
    column = "macro_change_directional_balance_20@1.0.0"
    cpi[column] = pd.to_numeric(cpi[column], errors="coerce")
    midpoint = len(cpi) // 2
    first = cpi.iloc[:midpoint]
    second = cpi.iloc[midpoint:]

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 12, "axes.labelsize": 10,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "axes.edgecolor": "#394150",
        "axes.labelcolor": "#202633", "text.color": "#202633",
        "xtick.color": "#394150", "ytick.color": "#394150",
    })
    blue, orange, ink, muted = "#276FBF", "#D4772C", "#202633", "#667085"
    fig = plt.figure(figsize=(12, 8), constrained_layout=False)
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 1.25), left=.13, right=.98,
                            top=.88, bottom=.12, hspace=.40, wspace=.25)
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, :])
    fig.suptitle("Phase 69 | Descriptive feature quality", fontsize=17, fontweight="medium", color=ink, y=.97)

    # A. Curated library disposition.
    order = ["RETAIN", "RETAIN_WITH_WARNING", "DEPRIORITIZE_AS_REDUNDANT"]
    labels = ["Retain", "Retain with warning", "Deprioritize as redundant"]
    values = [counts.get(key, 0) for key in order]
    colors = [blue, orange, "#7C8798"]
    bars = ax_a.barh(labels, values, color=colors, height=.56)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 16)
    ax_a.set_xticks([0, 4, 8, 12, 16])
    ax_a.set_xlabel("Features")
    ax_a.set_title("A  Curated descriptive disposition", loc="left", pad=10, fontweight="medium")
    ax_a.grid(axis="x", color="#E6E9EF", linewidth=.8)
    ax_a.set_axisbelow(True)
    for bar, value in zip(bars, values):
        ax_a.text(value + .25, bar.get_y() + bar.get_height() / 2, str(value), va="center", color=ink)
    ax_a.spines[["top", "right", "left"]].set_visible(False)
    ax_a.spines["bottom"].set_color("#D7DCE4")
    ax_a.tick_params(axis="y", length=0)

    # B. Empirical overlap for the distinct Parkinson and Garman–Klass formulas.
    y = range(len(pairs))
    rho = [item[1] for item in pairs]
    ax_b.axvline(.98, color=muted, linewidth=1, linestyle=(0, (3, 3)))
    ax_b.scatter(rho, y, s=55, color=blue, zorder=3)
    ax_b.set_yticks(list(y), [item[0] for item in pairs])
    ax_b.set_xlim(.98, 1.001)
    ax_b.set_xticks([.98, .985, .99, .995, 1.0], [".980", ".985", ".990", ".995", "1.000"])
    ax_b.set_xlabel("Spearman rank correlation")
    ax_b.set_title("B  Parkinson–Garman–Klass overlap", loc="left", pad=10, fontweight="medium")
    ax_b.grid(axis="x", color="#E6E9EF", linewidth=.8)
    ax_b.set_axisbelow(True)
    ax_b.invert_yaxis()
    for i, (instrument, value, n) in enumerate(pairs):
        ax_b.annotate(f"{value:.3f}  ·  n={n:,}", (value, i), xytext=(7, 0),
                      textcoords="offset points", va="center", color=ink, fontsize=9)
    ax_b.text(.981, 2.1, "0.98 flag", rotation=90, va="center", color=muted, fontsize=8)
    ax_b.spines[["top", "right", "left"]].set_visible(False)
    ax_b.spines["bottom"].set_color("#D7DCE4")
    ax_b.tick_params(axis="y", length=0)

    # C. Stored CPIAUCSL feature values in chronological order; missing rows remain gaps.
    time = cpi["observation_timestamp"]
    feature_values = cpi[column]
    first_mask = pd.Series(range(len(cpi))) < midpoint
    second_mask = ~first_mask
    ax_c.scatter(time[first_mask & feature_values.notna()], feature_values[first_mask & feature_values.notna()],
                 s=25, color=blue, alpha=.82,
                 label=f"First half (n={first[column].count()}, mean={first[column].mean():.2f})")
    ax_c.scatter(time[second_mask & feature_values.notna()], feature_values[second_mask & feature_values.notna()],
                 s=27, marker="s", color=orange, alpha=.84,
                 label=f"Second half (n={second[column].count()}, mean={second[column].mean():.2f})")
    split = cpi.loc[midpoint, "observation_timestamp"]
    ax_c.axvline(split, color=muted, linewidth=1, linestyle=(0, (3, 3)))
    ax_c.axhline(0, color="#D7DCE4", linewidth=.8, zorder=0)
    mean_first, mean_second = first[column].mean(), second[column].mean()
    ax_c.hlines(mean_first, time.iloc[0], split, colors=blue, linewidth=2.3)
    ax_c.hlines(mean_second, split, time.iloc[-1], colors=orange, linewidth=2.3)
    ax_c.set_ylim(-1.08, 1.08)
    ax_c.set_ylabel("Directional balance (unitless)")
    ax_c.set_title("C  CPIAUCSL directional balance over time", loc="left", pad=10, fontweight="medium")
    ax_c.xaxis.set_major_locator(mdates.YearLocator(2))
    ax_c.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_c.grid(axis="y", color="#E6E9EF", linewidth=.8)
    ax_c.set_axisbelow(True)
    ax_c.legend(frameon=False, loc="lower left", ncol=1)
    ax_c.spines[["top", "right"]].set_visible(False)
    ax_c.spines["left"].set_color("#D7DCE4")
    ax_c.spines["bottom"].set_color("#D7DCE4")
    ax_c.text(.995, .08, "Half-sample SMD = 2.99 · variance ratio = 0.161 · 32 missing / 118 rows",
              transform=ax_c.transAxes, ha="right", va="bottom", color=muted, fontsize=9)
    fig.text(.5, .035, "19,608 observations · snapshot 783:783: · historical descriptive only · correlation is not predictive equivalence · no stability cutoff prespecified",
             ha="center", color=muted, fontsize=9)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=300, bbox_inches="tight")
    fig.savefig(OUTPUT.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
