"""Plot train-only permutation ranks and selected-feature correlations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from quant.models.gold_benchmark_data import load_benchmark, sha256_file
from quant.models.gold_macro_117_feature_run import _load_expanded_batches


ROOT = Path(__file__).resolve().parents[1]


def run(source: Path, output: Path) -> Path:
    if output.exists():
        raise ValueError("output exists; choose a new directory")
    benchmark = load_benchmark()
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "protocol": "gold-train-only-permutation-correlation-figures-v1",
        "source_run": str(source),
        "source_manifest_sha256": sha256_file(source / "manifest.json"),
        "contract_sha256": benchmark.contract_sha256,
        "correlation": "Pearson correlation of selected features at the last step of training windows only",
        "permutation": "four training-only chronological ranking windows; circular block shifts",
        "figures": {},
    }
    for horizon in (1, 5, 20):
        ranking_path = source / f"permutation_importance_h{horizon}.csv"
        ranking = pd.read_csv(ranking_path)
        ranking = ranking.sort_values("rank").reset_index(drop=True)
        selected = ranking.loc[ranking.selected].copy().sort_values("rank")
        if len(selected) != 30:
            raise ValueError(f"expected 30 selected features at H{horizon}")

        prepared = _load_expanded_batches(benchmark, horizon)
        feature_names = prepared["candidate_ids"]
        positions = [feature_names.index(name) for name in selected.feature_id]
        train_x = prepared["train"][1][:, -1, positions]
        corr = np.corrcoef(train_x, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
        np.fill_diagonal(corr, 1.0)

        fig, (ax_perm, ax_corr) = plt.subplots(
            1, 2, figsize=(24, 13), gridspec_kw={"width_ratios": [0.85, 1.35]}
        )
        y = np.arange(len(selected))
        macro = selected.feature_id.str.startswith("macro_").to_numpy()
        colors = np.where(macro, "#d97706", "#2563eb")
        ax_perm.barh(y, selected.permutation_rmse_increase, color=colors, alpha=0.88)
        ax_perm.errorbar(selected.permutation_rmse_increase, y,
                         xerr=selected.permutation_std, fmt="none", ecolor="#273449",
                         elinewidth=0.8, capsize=2)
        ax_perm.axvline(0.0, color="#334155", linewidth=0.9)
        ax_perm.set_yticks(y, selected.feature_id, fontsize=7)
        ax_perm.invert_yaxis()
        ax_perm.set_xlabel("Mean permutation increase in RMSE")
        ax_perm.set_title("Selected features ranked by mean fold rank\nerror bars: variation across ranking folds")
        ax_perm.grid(axis="x", alpha=0.22)
        ax_perm.legend(handles=[
            plt.Rectangle((0, 0), 1, 1, color="#2563eb", label="Original registered feature"),
            plt.Rectangle((0, 0), 1, 1, color="#d97706", label="Added macro feature"),
        ], loc="lower right", fontsize=8, frameon=True)

        image = ax_corr.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm", aspect="auto")
        labels = selected.feature_id.tolist()
        ax_corr.set_xticks(np.arange(len(labels)), labels, rotation=90, fontsize=6)
        ax_corr.set_yticks(np.arange(len(labels)), labels, fontsize=6)
        ax_corr.set_title("Pearson correlation of selected features\ntraining windows only; value at window end")
        colorbar = fig.colorbar(image, ax=ax_corr, fraction=0.046, pad=0.025)
        colorbar.set_label("Correlation")
        fig.suptitle(f"Gold H{horizon}: permutation importance and feature correlation", fontsize=16)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        path = output / f"feature_selection_diagnostics_h{horizon}.png"
        fig.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        manifest["figures"][path.name] = sha256_file(path)

    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(run(args.source, args.output))
