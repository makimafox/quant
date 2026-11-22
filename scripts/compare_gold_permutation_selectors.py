"""Compare legacy and stable-block permutation feature selectors."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from quant.models.gold_benchmark_data import sha256_file


def run(legacy: Path, stable: Path, output: Path) -> Path:
    if output.exists():
        raise ValueError("output exists; choose a new directory")
    output.mkdir(parents=True, exist_ok=False)
    runs = {"legacy": legacy / "yearly_tournament_v3",
            "stable_block": stable / "yearly_tournament_v3"}
    tables = {}
    for name, path in runs.items():
        tables[name] = pd.read_csv(path / "metrics.csv")
    left, right = (tables[name].loc[tables[name].cost_bps_per_side.eq(5.0)].copy()
                   for name in ("legacy", "stable_block"))
    keys = ["split", "model", "horizon"]
    paired = left.merge(right, on=keys, suffixes=("_legacy", "_stable"), validate="one_to_one")
    for metric in ("net_cumulative_return", "sharpe_ratio", "maximum_drawdown", "return_rmse", "trade_count"):
        paired[f"{metric}_stable_minus_legacy"] = paired[f"{metric}_stable"] - paired[f"{metric}_legacy"]
    paired.to_csv(output / "paired_metrics.csv", index=False, float_format="%.17g")

    old_selected = json.loads((legacy / "selected_features.json").read_text())
    new_selected = json.loads((stable / "selected_features.json").read_text())
    feature_rows = []
    for h in ("1", "5", "20"):
        old = set(old_selected[h]["feature_ids"])
        new = set(new_selected[h]["feature_ids"])
        feature_rows.append({
            "horizon": int(h), "legacy_selected_count": len(old), "stable_selected_count": len(new),
            "intersection_count": len(old & new), "jaccard": len(old & new) / len(old | new),
            "legacy_only": json.dumps(sorted(old - new)),
            "stable_only": json.dumps(sorted(new - old)),
            "stable_mean_top_k_fold_frequency": float(pd.read_csv(
                stable / f"permutation_importance_h{h}.csv").loc[
                    lambda df: df.selected, "top_k_fold_frequency"].mean()),
        })
    feature_frame = pd.DataFrame(feature_rows)
    feature_frame.to_csv(output / "selected_feature_overlap.csv", index=False)

    rows = ["# Permutation selector comparison", "",
            "Legacy uses one chronological training ranking window and row-wise grouped-window permutation. "
            "Stable-block averages ranks from four chronological training-only windows and circular block shifts. "
            "Both select 30 features per horizon and reuse the same model configurations and frozen train/validation/test/backtest chronology.",
            "The later backtest is 365 days but was previously inspected in this repository; results are exploratory. "
            "The compared metric rows include only models that completed in both selectors.", "",
            "## Feature-set stability", "",
            "| Horizon | Shared selected | Jaccard | Mean top-30 frequency across stable folds |",
            "|---:|---:|---:|---:|"]
    for r in feature_frame.itertuples():
        rows.append(f"| H{r.horizon} | {r.intersection_count}/30 | {r.jaccard:.3f} | "
                    f"{r.stable_mean_top_k_fold_frequency:.3f} |")
    rows += ["", "## Paired metrics at 5 bps per side", "",
             "| Split | Horizon | Common models | Stable higher net return | Median Δ net return | Median Δ RMSE |",
             "|---|---:|---:|---:|---:|---:|"]
    for (split, horizon), group in paired.groupby(["split", "horizon"]):
        rows.append(f"| {split} | H{horizon} | {len(group)} | "
                    f"{int((group.net_cumulative_return_stable_minus_legacy > 0).sum())}/{len(group)} | "
                    f"{group.net_cumulative_return_stable_minus_legacy.median():.2%} | "
                    f"{group.return_rmse_stable_minus_legacy.median():.6f} |")
    (output / "report.md").write_text("\n".join(rows) + "\n")
    sources = [legacy / "manifest.json", legacy / "predictions.csv", legacy / "selected_features.json",
               stable / "manifest.json", stable / "predictions.csv", stable / "selected_features.json"]
    metadata = {
        "protocol": "gold-legacy-vs-stable-block-permutation-v1",
        "status": "EXPLORATORY_PREVIOUSLY_INSPECTED_BACKTEST",
        "legacy_source": str(legacy), "stable_source": str(stable),
        "source_hashes": {str(p): sha256_file(p) for p in sources},
        "common_model_rows": len(paired),
        "test_and_backtest_metrics_at_bps_per_side": 5.0,
    }
    (output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("legacy", type=Path)
    parser.add_argument("stable", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(run(args.legacy, args.stable, args.output))
