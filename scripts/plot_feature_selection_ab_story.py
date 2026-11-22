"""Build evidence charts for the Gold feature-selection research story."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "reports/models/gold/ab-suite-2026-11-23-skip-delta-capped-v1/runs"
OUT = ROOT / "reports/figures/gold_feature_selection_story_20261123"
HORIZONS = (1, 5, 20)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rmse(case: str) -> pd.DataFrame:
    path = RUNS / case / "report/test_and_backtest_metrics.csv"
    frame = pd.read_csv(path)
    return frame.loc[
        frame.cost_bps_per_side.eq(0), ["model", "horizon", "base_rmse"]
    ].rename(columns={"base_rmse": case})


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    a = read_rmse("baseline")
    b = read_rmse("selection-alternative")
    paired = a.merge(b, on=["model", "horizon"], validate="one_to_one")
    paired["rmse_improvement_pct_b_vs_a"] = (
        (paired.baseline - paired["selection-alternative"]) / paired.baseline * 100
    )
    tolerance = 1e-10
    paired["winner"] = np.select(
        [
            paired.rmse_improvement_pct_b_vs_a.gt(tolerance),
            paired.rmse_improvement_pct_b_vs_a.lt(-tolerance),
        ],
        ["B: legacy", "A: stable-block"],
        default="Tie",
    )
    paired.to_csv(OUT / "selector_ab_model_horizon_results.csv", index=False)

    summary_rows = []
    for horizon in HORIZONS:
        part = paired.loc[paired.horizon.eq(horizon)]
        median_a = float(part.baseline.median())
        median_b = float(part["selection-alternative"].median())
        summary_rows.append(
            {
                "horizon": horizon,
                "models": len(part),
                "median_rmse_a_stable_block": median_a,
                "median_rmse_b_legacy": median_b,
                "median_rmse_improvement_pct_b_vs_a": (median_a - median_b)
                / median_a
                * 100,
                "b_wins": int(part.winner.eq("B: legacy").sum()),
                "a_wins": int(part.winner.eq("A: stable-block").sum()),
                "ties": int(part.winner.eq("Tie").sum()),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT / "selector_ab_horizon_summary.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
    for ax, row in zip(axes, summary.itertuples(index=False)):
        lo = min(row.median_rmse_a_stable_block, row.median_rmse_b_legacy)
        hi = max(row.median_rmse_a_stable_block, row.median_rmse_b_legacy)
        pad = max((hi - lo) * 12, lo * 0.002)
        y = [1, 0]
        vals = [row.median_rmse_a_stable_block, row.median_rmse_b_legacy]
        colors = ["#343F52", "#2864DC"]
        for ypos, val, color, label in zip(
            y, vals, colors, ["A · stable-block", "B · legacy"]
        ):
            ax.scatter([val], [ypos], s=80, color=color, zorder=3)
            ax.text(val + pad * 0.45, ypos, f"{val:.6f}", va="center", fontsize=9)
            ax.text(lo - pad * 0.45, ypos, label, ha="right", va="center", fontsize=9)
        ax.plot(vals, y, color="#9299A4", linewidth=1.5, zorder=1)
        ax.set_xlim(lo - pad, hi + pad * 2.4)
        ax.set_ylim(-0.65, 1.65)
        ax.set_yticks([])
        ax.set_xticks([])
        ax.set_title(f"h={row.horizon} · n={row.models}", fontsize=12)
        ax.set_xlabel("Evaluation RMSE (lower is better)", fontsize=9)
        result = row.median_rmse_improvement_pct_b_vs_a
        ax.text(
            0.5,
            -0.26,
            f"B improvement: {result:+.3f}%\nB/A wins: {row.b_wins}/{row.a_wins} · ties {row.ties}",
            ha="center",
            va="top",
            transform=ax.transAxes,
            fontsize=9,
        )
    fig.suptitle(
        "A/B: Stable-block (A) vs legacy selector (B)\nMedian RMSE across matched models",
        fontsize=14,
    )
    fig.subplots_adjust(left=0.16, right=0.98, top=0.78, bottom=0.30, wspace=0.28)
    fig.savefig(OUT / "selector_ab_median_rmse.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 8))
    for ax, horizon in zip(axes, HORIZONS):
        part = paired.loc[paired.horizon.eq(horizon)].sort_values(
            "rmse_improvement_pct_b_vs_a"
        )
        values = part.rmse_improvement_pct_b_vs_a.to_numpy()
        colors = ["#24804A" if value > tolerance else "#C4463A" if value < -tolerance else "#8A8F98" for value in values]
        labels = part.model.str.replace("autogluon_", "AG ", regex=False).tolist()
        y = np.arange(len(part))
        ax.barh(y, values, color=colors, height=0.72)
        ax.set_yticks(y, labels, fontsize=7.5)
        ax.axvline(0, color="#333333", linewidth=0.8)
        ax.set_title(f"h={horizon}", fontsize=12)
        ax.set_xlabel("RMSE improvement of B vs A (%)", fontsize=8)
        ax.grid(axis="x", alpha=0.2)
    fig.suptitle(
        "Per-model outcomes · positive means legacy B has lower RMSE",
        fontsize=14,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "selector_ab_model_deltas.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    overlap_rows = []
    feature_sets = {}
    for case in ("baseline", "selection-alternative"):
        path = RUNS / case / "training/selected_features.json"
        selected = json.loads(path.read_text())
        feature_sets[case] = {h: set(selected[str(h)]["feature_ids"]) for h in HORIZONS}
    for case, label in (("baseline", "A · stable-block"), ("selection-alternative", "B · legacy")):
        sets = feature_sets[case]
        for left, right in ((1, 5), (1, 20), (5, 20)):
            overlap_rows.append(
                {"selector": label, "comparison": f"h={left} ∩ h={right}", "shared": len(sets[left] & sets[right]), "out_of": 30}
            )
        overlap_rows.append(
            {"selector": label, "comparison": "h=1 ∩ h=5 ∩ h=20", "shared": len(set.intersection(*sets.values())), "out_of": 30}
        )
    overlap = pd.DataFrame(overlap_rows)
    overlap.to_csv(OUT / "feature_overlap_by_selector.csv", index=False)
    pivot = overlap.pivot(index="comparison", columns="selector", values="shared").loc[
        ["h=1 ∩ h=5", "h=1 ∩ h=20", "h=5 ∩ h=20", "h=1 ∩ h=5 ∩ h=20"]
    ]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(pivot))
    width = 0.34
    ax.bar(x - width / 2, pivot["A · stable-block"], width, label="A · stable-block", color="#343F52")
    ax.bar(x + width / 2, pivot["B · legacy"], width, label="B · legacy", color="#2864DC")
    ax.set_xticks(x, pivot.index, fontsize=9)
    ax.set_ylabel("Shared features out of 30")
    ax.set_ylim(0, 18)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)
    ax.set_title("Feature overlap changes with horizon and selector")
    for container in ax.containers:
        ax.bar_label(container, padding=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "feature_overlap_by_selector.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    correlation_rows = []
    correlation_root = RUNS / "baseline/report/feature_selection"
    for horizon in HORIZONS:
        full = pd.read_csv(
            correlation_root / f"correlation_candidates_h{horizon}.csv", index_col=0
        )
        features = [name for name in full.index if name in full.columns]
        full_pairs = sum(
            abs(float(full.loc[left, right])) >= 0.90
            for i, left in enumerate(features)
            for right in features[i + 1 :]
            if pd.notna(full.loc[left, right])
        )
        selected = pd.read_csv(
            correlation_root / f"correlation_selected_h{horizon}.csv", index_col=0
        )
        selected_features = [name for name in selected.index if name in selected.columns]
        selected_pairs = sum(
            abs(float(selected.loc[left, right])) >= 0.90
            for i, left in enumerate(selected_features)
            for right in selected_features[i + 1 :]
            if pd.notna(selected.loc[left, right])
        )
        correlation_rows.append(
            {
                "horizon": horizon,
                "candidate_features": len(features),
                "candidate_pairs_abs_r_ge_0_90": int(full_pairs),
                "selected_features": len(selected_features),
                "selected_pairs_abs_r_ge_0_90": int(selected_pairs),
            }
        )
    correlation_summary = pd.DataFrame(correlation_rows)
    correlation_summary.to_csv(OUT / "correlation_redundancy_summary.csv", index=False)
    x = np.arange(len(correlation_summary))
    width = 0.34
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    candidates = correlation_summary.candidate_pairs_abs_r_ge_0_90
    selected = correlation_summary.selected_pairs_abs_r_ge_0_90
    first = ax.bar(x - width / 2, candidates, width, label="All candidates", color="#343F52")
    second = ax.bar(x + width / 2, selected, width, label="Selected top 30", color="#2864DC")
    ax.set_xticks(x, [f"h={h}" for h in HORIZONS])
    ax.set_ylabel("Feature pairs with |Pearson r| ≥ 0.90")
    ax.set_ylim(0, max(candidates.max(), selected.max()) + 3)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)
    ax.set_title("Feature-to-feature correlation in training rows")
    ax.bar_label(first, padding=2, fontsize=9)
    ax.bar_label(second, padding=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "correlation_redundancy_by_horizon.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    candidates = {
        "baseline_report": RUNS / "baseline/report/report.md",
        "baseline_settings": RUNS / "baseline/training/settings.json",
        "baseline_selected": RUNS / "baseline/training/selected_features.json",
        "baseline_metrics": RUNS / "baseline/report/test_and_backtest_metrics.csv",
        "selection_alternative_report": RUNS / "selection-alternative/report/report.md",
        "selection_alternative_settings": RUNS / "selection-alternative/training/settings.json",
        "selection_alternative_selected": RUNS / "selection-alternative/training/selected_features.json",
        "selection_alternative_metrics": RUNS / "selection-alternative/report/test_and_backtest_metrics.csv",
        "plot_script": ROOT / "scripts/plot_feature_selection_ab_story.py",
    }
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        commit = None
    generated = sorted(p for p in OUT.iterdir() if p.is_file() and p.name != "manifest.json")
    manifest = {
        "protocol": "gold-feature-selection-story-charts-v1",
        "status": "derived_from_saved_experiment_artifacts",
        "git_commit": commit,
        "command": "python scripts/plot_feature_selection_ab_story.py",
        "a_configuration": "stable-block permutation selector",
        "b_configuration": "legacy grouped-window permutation selector",
        "rmse_source_field": "report/test_and_backtest_metrics.csv: base_rmse, cost_bps_per_side=0",
        "feature_overlap_source": "training/selected_features.json",
        "input_sha256": {label: sha256(path) for label, path in candidates.items()},
        "output_sha256": {path.name: sha256(path) for path in generated},
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(OUT)
    print(summary.to_string(index=False))
    print("wins", paired.winner.value_counts().to_dict())


if __name__ == "__main__":
    main()
