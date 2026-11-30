"""Plot held-out log-return RMSE and equity for every model in the capped-v1 Gold suite."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "reports/models/gold/ab-suite-2026-11-23-skip-delta-capped-v1/runs/baseline/report"
OUT = ROOT / "reports/figures/gold_all_models_equity_rmse_20261123"
HORIZONS = (1, 5, 20)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    curves = pd.read_csv(RUN / "equity_curves_5bps.csv", parse_dates=["date"])
    monthly = pd.read_csv(RUN / "monthly_backtest_returns_5bps.csv")
    metrics = pd.read_csv(RUN / "test_and_backtest_metrics.csv")
    metrics = metrics.loc[metrics.cost_bps_per_side.eq(5)]

    # This run's 17 model roster contains no attention or Delta models. Keep every
    # model in the report rather than selecting by test RMSE.
    forbidden = ("attention", "delta")
    models = sorted(m for m in metrics.model.unique()
                    if not any(term in m.lower() for term in forbidden))
    palette = plt.get_cmap("tab20", len(models))
    colors = {m: palette(i) for i, m in enumerate(models)}

    for horizon in HORIZONS:
        met = metrics.loc[metrics.horizon.eq(horizon)].set_index("model")
        cur = curves.loc[curves.horizon.eq(horizon) & curves.model.isin(models)]
        mon = monthly.loc[monthly.horizon.eq(horizon) & monthly.model.isin(models)]
        month_pivot = (mon.pivot(index="model", columns="month", values="monthly_return")
                       .reindex(models).sort_index(axis=1))
        curves_models = sorted(cur.model.unique())
        if set(models) != set(curves_models) or set(models) != set(month_pivot.index):
            raise ValueError(f"Incomplete model coverage for h={horizon}")

        fig, axes = plt.subplots(
            2, 1, figsize=(19, 13), gridspec_kw={"height_ratios": [1.55, 1.0]}
        )
        for model in models:
            line = cur.loc[cur.model.eq(model)].dropna(subset=["equity"]).sort_values("date")
            rmse = float(met.loc[model, "return_rmse"])
            axes[0].plot(
                line.date, line.equity, linewidth=1.05, alpha=0.88,
                color=colors[model], label=f"{model} (return RMSE {rmse:.4f})",
            )
        axes[0].axhline(1, color="#333333", linewidth=0.8, linestyle="--")
        axes[0].set_title(
            f"H{horizon} held-out test cumulative equity · all {len(models)} models · 5 bps per side",
            fontsize=14,
        )
        axes[0].set_ylabel("Equity (start = 1)")
        axes[0].grid(alpha=0.22)
        axes[0].legend(
            fontsize=7.2, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12),
            frameon=True, columnspacing=1.1, handlelength=1.7,
        )

        values = month_pivot.fillna(0).to_numpy() * 100
        image = axes[1].imshow(
            values, aspect="auto", cmap="RdYlGn", vmin=-15, vmax=15,
            interpolation="nearest",
        )
        axes[1].set_yticks(np.arange(len(models)), models, fontsize=8)
        axes[1].set_xticks(
            np.arange(len(month_pivot.columns)), month_pivot.columns,
            rotation=55, ha="right", fontsize=7.5,
        )
        axes[1].set_title("Monthly compounded return · every model", fontsize=13)
        axes[1].set_xlabel("Month")
        fig.colorbar(image, ax=axes[1], fraction=0.018, pad=0.012,
                     label="Monthly return (%)")
        fig.suptitle(
            "Gold forecasting benchmark · log-return RMSE and equity for every evaluated model\n"
            "15 feature-aware models + 2 no-feature baselines · attention/Delta excluded",
            fontsize=16, y=0.99,
        )
        fig.subplots_adjust(left=0.14, right=0.96, top=0.91, bottom=0.16, hspace=0.52)
        fig.savefig(OUT / f"all_models_equity_rmse_h{horizon}.png", dpi=180,
                    bbox_inches="tight")
        plt.close(fig)

    # One combined image for presentation: each row is a horizon; left is
    # cumulative equity with every model's RMSE in the legend; right is the
    # monthly-return heatmap for those same models.
    fig, axes = plt.subplots(
        3, 2, figsize=(25, 20), gridspec_kw={"width_ratios": [1.45, 1.0]}
    )
    heat_image = None
    for row, horizon in enumerate(HORIZONS):
        met = metrics.loc[metrics.horizon.eq(horizon)].set_index("model")
        cur = curves.loc[curves.horizon.eq(horizon) & curves.model.isin(models)]
        mon = monthly.loc[monthly.horizon.eq(horizon) & monthly.model.isin(models)]
        month_pivot = (mon.pivot(index="model", columns="month", values="monthly_return")
                       .reindex(models).sort_index(axis=1))
        curve_ax, heat_ax = axes[row]
        for model in models:
            line = cur.loc[cur.model.eq(model)].dropna(subset=["equity"]).sort_values("date")
            rmse = float(met.loc[model, "return_rmse"])
            curve_ax.plot(line.date, line.equity, linewidth=0.85, alpha=0.88,
                          color=colors[model], label=f"{model} (return RMSE {rmse:.4f})")
        curve_ax.axhline(1, color="#333333", linewidth=0.8, linestyle="--")
        curve_ax.set_title(f"H{horizon} · held-out cumulative equity · 5 bps/side", fontsize=12)
        curve_ax.set_ylabel("Equity (start = 1)")
        curve_ax.grid(alpha=0.2)
        curve_ax.tick_params(axis="x", labelrotation=35, labelsize=7)
        curve_ax.legend(fontsize=5.6, ncol=3, loc="upper center",
                        bbox_to_anchor=(0.5, -0.32), frameon=False,
                        columnspacing=0.8, handlelength=1.3)

        values = month_pivot.fillna(0).to_numpy() * 100
        heat_image = heat_ax.imshow(values, aspect="auto", cmap="RdYlGn", vmin=-15,
                                    vmax=15, interpolation="nearest")
        heat_ax.set_yticks(np.arange(len(models)), models, fontsize=6.7)
        heat_ax.set_xticks(np.arange(len(month_pivot.columns)), month_pivot.columns,
                           rotation=45, ha="right", fontsize=6.5)
        heat_ax.set_title(f"H{horizon} · monthly compounded return (%)", fontsize=12)
        heat_ax.set_xlabel("Month")

    fig.suptitle(
        "Gold benchmark · log-return RMSE and equity for every evaluated model\n"
        "H1 · H5 · H20 | 15 feature-aware models + 2 no-feature baselines | no attention/Delta models",
        fontsize=16, y=0.995,
    )
    fig.subplots_adjust(left=0.09, right=0.97, top=0.95, bottom=0.035,
                        hspace=0.9, wspace=0.14)
    fig.colorbar(heat_image, ax=axes[:, 1], fraction=0.025, pad=0.02,
                 label="Monthly return (%)")
    fig.savefig(OUT / "all_models_equity_rmse_h1_h5_h20.png", dpi=170,
                bbox_inches="tight")
    plt.close(fig)

    inputs = [RUN / "equity_curves_5bps.csv", RUN / "monthly_backtest_returns_5bps.csv",
              RUN / "test_and_backtest_metrics.csv"]
    manifest = {
        "protocol": "gold-all-models-equity-rmse-v1",
        "source_run": str(RUN.relative_to(ROOT)),
        "selection": "all models in saved capped-v1 baseline report; no RMSE ranking filter",
        "excluded_model_name_terms": list(forbidden),
        "included_model_count": len(models),
        "included_models": models,
        "horizons": list(HORIZONS),
        "equity_source": "equity_curves_5bps.csv and monthly_backtest_returns_5bps.csv",
        "rmse_source": "test_and_backtest_metrics.csv:return_rmse; selected at 5 bps per side row",
        "input_sha256": {p.name: sha256(p) for p in inputs},
        "output_sha256": {
            p.name: sha256(p)
            for p in sorted(OUT.glob("*.png"))
        },
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(OUT)
    print(f"Included {len(models)} models: {', '.join(models)}")


if __name__ == "__main__":
    main()
