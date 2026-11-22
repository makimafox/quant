"""Build evidence tables and plain charts for all saved Gold A/B suite variants."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "reports/models/gold"
OUT = ROOT / "reports/figures/gold_feature_selection_story_20261123"
CASES = {
    "selection-alternative": "Selector: legacy",
    "warmup-alternative": "Warm-up: impute-only",
    "source-start-alternative": "Source start: gold",
    "market-asof-alternative": "Market as-of: 1 day",
    "online-every-matured": "Online: every matured",
    "online-rmse-trigger": "Online: RMSE trigger",
}
METRICS = ["return_rmse", "net_cumulative_return", "sharpe_ratio", "maximum_drawdown", "trade_count"]
HORIZONS = [1, 5, 20]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def rows_from_flat_v2() -> tuple[pd.DataFrame, list[Path]]:
    source = GOLD / "ab-suite-2026-11-23-skip-delta-v2"
    path = source / "ab_results.csv"
    frame = pd.read_csv(path)
    frame = frame.loc[frame.cost_bps_per_side.eq(5)]
    used = [path, source / "ab_matrix.json"]
    return frame, used


def rows_from_runs_v1() -> tuple[pd.DataFrame, list[Path]]:
    source = GOLD / "ab-suite-2026-11-23-skip-delta-capped-v1"
    out = []
    used = [source / "ab_matrix.json"]
    for case in ["baseline", *CASES]:
        path = source / f"runs/{case}/report/test_and_backtest_metrics.csv"
        frame = pd.read_csv(path)
        frame = frame.loc[frame.cost_bps_per_side.eq(5)].copy()
        frame["case"] = case
        out.append(frame)
        used.append(path)
    return pd.concat(out, ignore_index=True), used


def summarize(frame: pd.DataFrame, version: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = frame.loc[frame.case.isin(["baseline", *CASES])].copy()
    baseline = frame.loc[frame.case.eq("baseline"), ["model", "horizon", *METRICS]]
    all_pairs = []
    for case, label in CASES.items():
        variant = frame.loc[frame.case.eq(case), ["model", "horizon", *METRICS]]
        pair = baseline.merge(variant, on=["model", "horizon"], suffixes=("_baseline", "_variant"), validate="one_to_one")
        pair.insert(0, "version", version)
        pair.insert(1, "variant", case)
        pair.insert(2, "intervention", label)
        pair["rmse_improvement_pct_variant_vs_baseline"] = (
            (pair.return_rmse_baseline - pair.return_rmse_variant) / pair.return_rmse_baseline * 100
        )
        pair["net_return_delta_pp_variant_vs_baseline"] = (
            pair.net_cumulative_return_variant - pair.net_cumulative_return_baseline
        ) * 100
        tol = 1e-10
        pair["rmse_winner"] = np.select(
            [pair.rmse_improvement_pct_variant_vs_baseline.gt(tol), pair.rmse_improvement_pct_variant_vs_baseline.lt(-tol)],
            ["variant", "baseline"], default="tie"
        )
        pair["equity_winner"] = np.select(
            [pair.net_return_delta_pp_variant_vs_baseline.gt(tol), pair.net_return_delta_pp_variant_vs_baseline.lt(-tol)],
            ["variant", "baseline"], default="tie"
        )
        all_pairs.append(pair)
    pairs = pd.concat(all_pairs, ignore_index=True)
    summary_rows = []
    for (case, h), g in pairs.groupby(["variant", "horizon"], sort=False):
        rmse_a = g.return_rmse_baseline.median()
        rmse_b = g.return_rmse_variant.median()
        summary_rows.append({
            "version": version,
            "variant": case,
            "intervention": CASES[case],
            "horizon": int(h),
            "paired_models": len(g),
            "median_rmse_baseline": rmse_a,
            "median_rmse_variant": rmse_b,
            "median_rmse_improvement_pct_variant_vs_baseline": (rmse_a - rmse_b) / rmse_a * 100,
            "variant_rmse_wins": int(g.rmse_winner.eq("variant").sum()),
            "baseline_rmse_wins": int(g.rmse_winner.eq("baseline").sum()),
            "rmse_ties": int(g.rmse_winner.eq("tie").sum()),
            "median_paired_net_return_delta_pp": g.net_return_delta_pp_variant_vs_baseline.median(),
            "variant_equity_wins": int(g.equity_winner.eq("variant").sum()),
            "baseline_equity_wins": int(g.equity_winner.eq("baseline").sum()),
            "equity_ties": int(g.equity_winner.eq("tie").sum()),
            "median_sharpe_baseline": g.sharpe_ratio_baseline.median(),
            "median_sharpe_variant": g.sharpe_ratio_variant.median(),
            "median_maxdd_baseline_pct": g.maximum_drawdown_baseline.median() * 100,
            "median_maxdd_variant_pct": g.maximum_drawdown_variant.median() * 100,
        })
    return pairs, pd.DataFrame(summary_rows)


def heatmap(summary: pd.DataFrame, version: str, metric: str, title: str, filename: str, limit: float) -> None:
    order = list(CASES)
    labels = [CASES[k] for k in order]
    arr = np.vstack([
        summary.loc[summary.variant.eq(k)].set_index("horizon").reindex(HORIZONS)[metric].to_numpy()
        for k in order
    ])
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    im = ax.imshow(arr, cmap="RdYlGn", vmin=-limit, vmax=limit, aspect="auto")
    ax.set_xticks(range(3), [f"h={h}" for h in HORIZONS])
    ax.set_yticks(range(len(labels)), labels)
    ax.set_title(f"{title} · {version}")
    ax.set_xlabel("Positive = variant outperforms baseline")
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            value = arr[i, j]
            label = f"{value:+.2f}%" if metric == "median_rmse_improvement_pct_variant_vs_baseline" else f"{value:+.1f} pp"
            ax.text(j, i, label, ha="center", va="center", fontsize=8, color="black")
    unit = "median RMSE reduction (%)" if metric == "median_rmse_improvement_pct_variant_vs_baseline" else "median paired net-return change (percentage points)"
    fig.colorbar(im, ax=ax, label=unit)
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    v2, src2 = rows_from_flat_v2()
    v1, src1 = rows_from_runs_v1()
    p2, s2 = summarize(v2, "skip-delta-v2 · pre-cap online runs")
    p1, s1 = summarize(v1, "skip-delta-capped-v1 · capped rerun")
    pairs = pd.concat([p2, p1], ignore_index=True)
    summary = pd.concat([s2, s1], ignore_index=True)
    pairs.to_csv(OUT / "ab_suite_all_variants_model_metrics_5bps.csv", index=False)
    summary.to_csv(OUT / "ab_suite_all_variants_horizon_summary_5bps.csv", index=False)
    heatmap(s2, "v2 · pre-cap", "median_rmse_improvement_pct_variant_vs_baseline", "Median RMSE improvement vs baseline", "ab_suite_v2_rmse_heatmap.png", 8)
    heatmap(s2, "v2 · pre-cap", "median_paired_net_return_delta_pp", "Median paired equity change at 5 bps/side", "ab_suite_v2_equity_heatmap_5bps.png", 40)
    heatmap(s1, "capped v1", "median_rmse_improvement_pct_variant_vs_baseline", "Median RMSE improvement vs baseline", "ab_suite_capped_v1_rmse_heatmap.png", 8)
    heatmap(s1, "capped v1", "median_paired_net_return_delta_pp", "Median paired equity change at 5 bps/side", "ab_suite_capped_v1_equity_heatmap_5bps.png", 40)
    inputs = {str(p.relative_to(ROOT)): sha256(p) for p in [*src2, *src1]}
    image_files = [OUT/n for n in ["ab_suite_v2_rmse_heatmap.png","ab_suite_v2_equity_heatmap_5bps.png","ab_suite_capped_v1_rmse_heatmap.png","ab_suite_capped_v1_equity_heatmap_5bps.png"]]
    manifest = {
      "protocol":"paired-all-ab-suite-variants-5bps-v1",
      "status":"derived_from_saved_experiment_artifacts",
      "paired_metric":"same model and horizon, cost_bps_per_side=5",
      "rmse_improvement":"(baseline median return_rmse - variant median return_rmse) / baseline median * 100; positive means lower variant RMSE",
      "equity_delta":"median over paired models of (variant net_cumulative_return - baseline net_cumulative_return) * 100 percentage points",
      "inputs_sha256":inputs,
      "charts_sha256":{p.name:sha256(p) for p in image_files},
    }
    (OUT/"ab_suite_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(summary.to_string(index=False,float_format=lambda x:f"{x:.3f}"))
    print("paired rows",len(pairs))

if __name__ == "__main__":
    main()
