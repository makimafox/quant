"""Run an explicitly unverified XAUUSD dataset and baseline diagnostic."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any

import numpy as np
import pandas as pd

from quant.eda.exploratory import build_exploratory_xauusd_dataset
from quant.eda.datasets import load_dataset
from quant.models.baseline import train_baseline


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _unique_run_dir(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")
    candidate = root / f"{stamp}_xauusd_exploratory"
    suffix = 1
    while candidate.exists():
        candidate = root / f"{stamp}_xauusd_exploratory_{suffix:02d}"
        suffix += 1
    candidate.mkdir()
    return candidate


def _write_diagnostic_figures(
    run_dir: Path, dataset_dir: Path, *, asset: str, horizon: int
) -> dict[str, Any]:
    """Write exploratory-only diagnostics without depicting labels as decision clocks."""
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    x, _, metadata, _ = load_dataset(dataset_dir, mode="exploratory_unverified")
    predictions = pd.read_csv(run_dir / "ridge_model" / "predictions.csv")
    zero_predictions = pd.read_csv(run_dir / "zero_model" / "predictions.csv")
    fold_report = json.loads(
        (run_dir / "ridge_model" / "walk_forward_metrics.json").read_text()
    )
    warning = "UNVERIFIED_EXPLORATORY_REAL / NOT VALIDATED / NOT FOR TRADING"
    artifacts: dict[str, Any] = {}

    feature_ids = list(x.columns)
    columns = 3
    rows = math.ceil(len(feature_ids) / columns)
    fig, axes = plt.subplots(
        rows, columns, figsize=(13, max(8, rows * 2.3)), squeeze=False
    )
    for ax, feature_id in zip(axes.flat, feature_ids):
        values = (
            pd.to_numeric(x[feature_id], errors="coerce").dropna().to_numpy(dtype=float)
        )
        ax.hist(
            values,
            bins=min(40, max(8, int(np.sqrt(len(values))))),
            color="#3b78a8",
            alpha=0.85,
        )
        ax.set_title(feature_id.replace("_", " "))
        ax.set_ylabel("Rows")
    for ax in list(axes.flat)[len(feature_ids) :]:
        ax.set_visible(False)
    fig.suptitle(
        f"{asset} close-derived feature distributions (h={horizon})\n{warning}",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = run_dir / "feature_diagnostics.png"
    fig.savefig(path, dpi=130, metadata={"Title": "Exploratory feature distributions"})
    plt.close(fig)
    artifacts[path.name] = {"bytes": path.stat().st_size, "sha256": _sha256(path)}

    fig, ax = plt.subplots(figsize=(12, 5))
    x_axis = np.arange(len(predictions))
    ax.plot(
        x_axis,
        predictions["actual"],
        label="Realized target",
        color="#202020",
        linewidth=1.1,
    )
    ax.plot(
        x_axis, predictions["predicted"], label="Ridge", color="#2c78b8", linewidth=1.0
    )
    ax.plot(
        x_axis,
        zero_predictions["predicted"],
        label="Zero return",
        color="#e58b2a",
        linewidth=0.9,
    )
    ax.set_title(
        f"{asset} final-segment predictions vs realized (h={horizon})\n{warning}"
    )
    ax.set_xlabel("Evaluation row order (internal diagnostic)")
    ax.set_ylabel("Forward log-return target")
    ax.legend(frameon=False)
    fig.tight_layout()
    path = run_dir / "prediction_vs_realized.png"
    fig.savefig(
        path, dpi=130, metadata={"Title": "Exploratory predictions vs realized"}
    )
    plt.close(fig)
    artifacts[path.name] = {"bytes": path.stat().st_size, "sha256": _sha256(path)}

    errors = predictions["actual"].to_numpy(dtype=float) - predictions[
        "predicted"
    ].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(
        errors,
        bins=min(50, max(10, int(np.sqrt(len(errors))))),
        color="#6d9b70",
        alpha=0.85,
    )
    ax.axvline(0.0, color="#333333", linewidth=1)
    ax.set_title(
        f"{asset} ridge residual distribution (internal diagnostic)\n{warning}"
    )
    ax.set_xlabel("Realized minus predicted forward log return")
    ax.set_ylabel("Rows")
    fig.tight_layout()
    path = run_dir / "error_distribution.png"
    fig.savefig(
        path, dpi=130, metadata={"Title": "Exploratory ridge error distribution"}
    )
    plt.close(fig)
    artifacts[path.name] = {"bytes": path.stat().st_size, "sha256": _sha256(path)}

    folds = fold_report.get("folds", [])
    fig, ax = plt.subplots(figsize=(9, 5))
    fold_ids = [str(item["fold"]) for item in folds]
    rmse = [float(item["rmse"]) for item in folds]
    mae = [float(item["mae"]) for item in folds]
    positions = np.arange(len(folds), dtype=float)
    width = 0.36
    ax.bar(positions - width / 2, rmse, width, label="RMSE", color="#3b78a8")
    ax.bar(positions + width / 2, mae, width, label="MAE", color="#e58b2a")
    ax.set_xticks(positions, fold_ids)
    ax.set_xlabel("Expanding row-order fold")
    ax.set_ylabel("Error (forward log-return units)")
    ax.set_title(f"{asset} fold-to-fold error stability\n{warning}")
    ax.legend(frameon=False)
    fig.tight_layout()
    path = run_dir / "fold_stability.png"
    fig.savefig(path, dpi=130, metadata={"Title": "Exploratory fold stability"})
    plt.close(fig)
    artifacts[path.name] = {"bytes": path.stat().st_size, "sha256": _sha256(path)}

    source_labels = sorted(set(metadata["source_id"].astype(str)))
    audit = {
        "status": "EXPLORATORY_UNVERIFIED",
        "source_status": "UNVERIFIED",
        "pit_status": "BLOCKED_PIT",
        "row_count": int(len(metadata)),
        "source_labels": source_labels,
        "observation_label_column": "observation_date; not asserted to be a decision or bar-close time",
        "decision_time": "UNKNOWN_NOT_INFERRED",
        "feature_known_at": "ASSUMED_UNKNOWN",
        "bar_completion_time": "UNKNOWN",
        "label_available_at": "UNKNOWN",
        "target": f"log(close[t+{horizon}] / close[t]) from ordered observations",
        "limitation": "Row-order diagnostics only; the plot provides no point-in-time or availability evidence.",
    }
    audit_path = run_dir / "availability_audit.json"
    audit_path.write_text(
        json.dumps(audit, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.axis("off")
    lines = [
        f"DATA CLASS: {warning}",
        f"Source label(s): {', '.join(source_labels)} (unverified)",
        "Decision time: unknown; observation date is not treated as a decision time",
        "Feature known_at: unknown / assumed; no availability clock inferred",
        "Bar completion and label availability: unknown",
        "PIT status: BLOCKED_PIT",
        audit["limitation"],
    ]
    ax.text(
        0.03,
        0.96,
        "Timing and availability audit",
        fontsize=16,
        weight="bold",
        va="top",
    )
    ax.text(0.03, 0.83, "\n\n".join(lines), fontsize=11, va="top", wrap=True)
    fig.tight_layout()
    path = run_dir / "availability_audit.png"
    fig.savefig(
        path, dpi=130, metadata={"Title": "Unverified timing and availability audit"}
    )
    plt.close(fig)
    artifacts[path.name] = {"bytes": path.stat().st_size, "sha256": _sha256(path)}
    artifacts[audit_path.name] = {
        "bytes": audit_path.stat().st_size,
        "sha256": _sha256(audit_path),
    }
    return artifacts


def run_exploratory_xauusd(
    input_path: str | Path,
    output_root: str | Path,
    *,
    asset: str = "XAUUSD",
    horizon: int = 1,
    train_fraction: float = 0.8,
    seed: int = 2718,
) -> Path:
    """Build, train two fixed baselines, and inventory a non-PIT exploratory run."""
    source = Path(input_path)
    if not source.is_file():
        raise FileNotFoundError(source)
    run_dir = _unique_run_dir(Path(output_root))
    dataset_dir = run_dir / "dataset"
    contract = build_exploratory_xauusd_dataset(
        source,
        dataset_dir,
        asset=asset,
        horizon=horizon,
        train_fraction=train_fraction,
        run_id=run_dir.name,
    )
    ridge = train_baseline(
        dataset_dir,
        run_dir / "ridge_model",
        model="ridge",
        mode="exploratory_unverified",
        seed=seed,
    )
    zero = train_baseline(
        dataset_dir,
        run_dir / "zero_model",
        model="zero",
        mode="exploratory_unverified",
        seed=seed,
    )
    diagnostic_artifacts = _write_diagnostic_figures(
        run_dir, dataset_dir, asset=asset, horizon=horizon
    )
    summary = {
        "status": "EXPLORATORY_UNVERIFIED",
        "warning": contract["warning"],
        "research_classification": contract["research_classification"],
        "dataset_status": contract["status"],
        "source_status": "UNVERIFIED",
        "pit_status": "BLOCKED_PIT",
        "rows": contract["rows"],
        "feature_columns": contract["feature_columns"],
        "target_horizon_observations": horizon,
        "ridge_metrics": ridge["metrics"],
        "zero_return_metrics": zero["metrics"],
        "diagnostics": diagnostic_artifacts,
        "validated_training": False,
        "trading_ready": False,
        "interpretation": "Row-order diagnostics only; observation labels do not establish decision or feature availability times.",
    }
    (run_dir / "exploratory_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    code_files = (
        Path(__file__),
        Path(__file__).with_name("exploratory.py"),
        Path(__file__).with_name("features") / "registry.py",
        Path(__file__).with_name("datasets") / "contract.py",
        Path(__file__).parents[1] / "models" / "baseline.py",
    )
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        revision = None
    artifacts = {}
    for path in sorted(item for item in run_dir.rglob("*") if item.is_file()):
        relative = str(path.relative_to(run_dir))
        artifacts[relative] = {"bytes": path.stat().st_size, "sha256": _sha256(path)}
    manifest = {
        "schema_version": "1.0.0",
        "status": "EXPLORATORY_UNVERIFIED",
        "research_classification": contract["research_classification"],
        "warning": "UNVERIFIED_EXPLORATORY_REAL / NOT VALIDATED / NOT FOR TRADING",
        "execution_path": "research_sandbox",
        "config": {
            "asset": asset,
            "horizon_observations": horizon,
            "train_fraction": train_fraction,
            "seed": seed,
            "models": ["ridge_fixed_alpha_1", "zero_return"],
        },
        "source": {
            "path": str(source),
            "sha256": _sha256(source),
            "observed_source_label": contract["provenance"]["evidence"]["evidence"][
                "source_label"
            ],
            "identity_verified": False,
            "timing_status": "UNVERIFIED",
        },
        "dataset_status": "EXPLORATORY_ONLY",
        "pit_status": "BLOCKED_PIT",
        "validated_training": False,
        "trading_ready": False,
        "git_revision": revision,
        "code_sha256": {str(path): _sha256(path) for path in code_files},
        "runtime": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "packages": {
                name: importlib.metadata.version(name)
                for name in ("numpy", "pandas", "scipy")
            },
        },
        "artifacts": artifacts,
    }
    (run_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return run_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("reports/figures"))
    parser.add_argument("--asset", default="XAUUSD")
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument(
        "--seed", type=int, default=2718, help="Fixed bootstrap seed (default: 2718)"
    )
    args = parser.parse_args()
    run_dir = run_exploratory_xauusd(
        args.input,
        args.output_root,
        asset=args.asset,
        horizon=args.horizon,
        train_fraction=args.train_fraction,
        seed=args.seed,
    )
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    print(
        json.dumps(
            {
                "run": str(run_dir),
                "status": manifest["status"],
                "warning": manifest["warning"],
                "artifacts": len(manifest["artifacts"]),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
