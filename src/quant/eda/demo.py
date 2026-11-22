"""Reproducible synthetic feature-to-baseline lifecycle for engineering checks.

This demo generates synthetic prices solely to exercise code paths. It is not
market data, does not estimate alpha, and is never accepted in validated mode.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
from datetime import datetime, timezone
from pathlib import Path
import platform
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from quant.eda.datasets import export_dataset
from quant.eda.features import (
    FEATURE_REGISTRY,
    FEATURE_REGISTRY_VERSION,
    build_candidate_features,
    feature_catalog,
)
from quant.eda.features.readiness import build_feature_readiness
from quant.eda.acquisition.contracts import BarBatch, BarRequest, audit_bar_batch
from quant.eda.validation import (
    create_purged_walk_forward_splits,
    screen_feature_family,
)
from quant.models.baseline import (
    _hac_mse_improvement_sensitivity,
    _maximum_target_overlap_span,
    train_baseline,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_fingerprints() -> dict[str, str]:
    root = Path.cwd().resolve()
    paths = (
        Path(__file__),
        Path(__file__).with_name("features") / "registry.py",
        Path(__file__).with_name("features") / "readiness.py",
        Path(__file__).with_name("datasets") / "contract.py",
        Path(__file__).with_name("datasets") / "readiness.py",
        Path(__file__).with_name("validation") / "chronological.py",
        Path(__file__).with_name("validation") / "screening.py",
        Path(__file__).parents[1] / "models" / "baseline.py",
    )
    result = {}
    for path in paths:
        resolved = path.resolve()
        key = (
            str(resolved.relative_to(root))
            if resolved.is_relative_to(root)
            else str(resolved)
        )
        result[key] = _sha256(resolved)
    return result


def _git_revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _new_run_dir(root: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")
    candidate = root / stamp
    suffix = 1
    while candidate.exists():
        candidate = root / f"{stamp}_{suffix:02d}"
        suffix += 1
    candidate.mkdir(parents=True)
    return candidate


def _paired_model_comparisons(
    run_dir: Path, *, target_overlap_span: int
) -> dict[str, object]:
    """Compare model forecasts against naive baselines on identical evaluation rows."""
    prediction_paths = {
        "fixed_ridge": run_dir / "model" / "predictions.csv",
        "nested_ridge": run_dir / "nested_ridge_model" / "predictions.csv",
        "zero_return": run_dir / "zero_baseline" / "predictions.csv",
        "persistence": run_dir / "persistence_baseline" / "predictions.csv",
    }
    predictions = {name: pd.read_csv(path) for name, path in prediction_paths.items()}
    reference = predictions["zero_return"]
    aligned_columns = ["actual", "decision_time"]
    for name, frame in predictions.items():
        if not set(aligned_columns).issubset(frame.columns):
            raise RuntimeError(f"{name} predictions lack common target/time columns")
        if (
            len(frame) != len(reference)
            or not np.array_equal(
                frame["actual"].to_numpy(), reference["actual"].to_numpy()
            )
            or not frame["decision_time"].equals(reference["decision_time"])
        ):
            raise RuntimeError(
                f"{name} predictions do not align on the same evaluation observations"
            )
    actual = reference["actual"].to_numpy(dtype=float)
    comparisons = []
    for candidate_name in ("fixed_ridge", "nested_ridge"):
        candidate = predictions[candidate_name]["predicted"].to_numpy(dtype=float)
        for baseline_name in ("zero_return", "persistence"):
            baseline = predictions[baseline_name]["predicted"].to_numpy(dtype=float)
            paired_improvement = (actual - baseline) ** 2 - (actual - candidate) ** 2
            comparisons.append(
                {
                    "candidate_model": candidate_name,
                    "baseline_model": baseline_name,
                    "evaluation_rows": len(actual),
                    "baseline_minus_candidate_mean_squared_error": float(
                        np.mean(paired_improvement)
                    ),
                    "baseline_minus_candidate_mean_absolute_error": float(
                        np.mean(np.abs(actual - baseline))
                        - np.mean(np.abs(actual - candidate))
                    ),
                    "baseline_rmse": float(np.sqrt(np.mean((actual - baseline) ** 2))),
                    "candidate_rmse": float(
                        np.sqrt(np.mean((actual - candidate) ** 2))
                    ),
                    "hac_mse_improvement_sensitivity": _hac_mse_improvement_sensitivity(
                        paired_improvement, target_overlap_span=target_overlap_span
                    ),
                }
            )
    return {
        "schema_version": "1.0.0",
        "status": "ILLUSTRATIVE_SYNTHETIC_EVALUATION_COMPARISON",
        "research_classification": "SYNTHETIC_TEST",
        "target_overlap_span_observations": target_overlap_span,
        "evaluation_split": "the same final chronological segment used by all four model runs",
        "comparisons": comparisons,
        "warning": "Synthetic-only paired error comparisons; no source evidence, validated inference, or trading claim.",
    }


def run_engineering_demo(
    output_root: str | Path = "reports/figures", *, rows: int = 600, seed: int = 1729
) -> dict[str, object]:
    """Run seeded synthetic bars through causal features, dataset and ridge baseline."""
    if rows < 100:
        raise ValueError(
            "rows must be at least 100 to support warmup and chronological evaluation"
        )
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2010-01-01", periods=rows, freq="B", tz="UTC")
    # Clearly synthetic random process; no observed price is imported or claimed.
    close = 2000.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.01, rows)))
    bars = pd.DataFrame({"close": close}, index=dates)
    synthetic_batch = BarBatch(
        request=BarRequest(
            feed_id="seeded_synthetic_fixture",
            instrument_id="SYNTHETIC_XAUUSD_LIKE",
            bar_interval="1D",
            price_basis="close",
            timezone="UTC",
        ),
        bars=bars,
        adapter_id="engineering_demo_generator",
        observed_metadata={
            "source_id": "seeded_synthetic_fixture",
            "instrument_id": "SYNTHETIC_XAUUSD_LIKE",
        },
    )
    acquisition_audit = audit_bar_batch(
        synthetic_batch,
        decision_time=pd.Series(dates, index=dates),
    )
    synthetic_input_payload = json.dumps(
        {
            "timestamps": [stamp.isoformat() for stamp in dates],
            "close": [format(float(value), ".17g") for value in close],
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    synthetic_input_sha256 = hashlib.sha256(synthetic_input_payload).hexdigest()
    features = build_candidate_features(bars)
    screenable_columns = [
        column
        for column in features.columns
        if column in FEATURE_REGISTRY
        and FEATURE_REGISTRY[column].eligible_for_predictive_screening
    ]
    features = features.loc[:, screenable_columns]
    target = pd.Series(np.log(close).copy(), index=dates).shift(-1) - np.log(
        pd.Series(close, index=dates)
    )
    feature_complete = features.notna().all(axis=1)
    target_available = target.notna()
    valid = feature_complete & target_available
    x = features.loc[valid].copy()
    y = target.loc[valid].rename("forward_log_return_1")
    decision_times = pd.Series(x.index, index=x.index)
    # Forward target interval must end no earlier than decision; the next business
    # observation may be beyond one calendar day, so use observed next-row times.
    row_positions = dates.get_indexer(x.index)
    target_end_times = pd.Series(dates[row_positions + 1], index=x.index)
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    run_dir = _new_run_dir(root)
    metadata = pd.DataFrame(
        {
            "instrument_id": "SYNTHETIC_XAUUSD_LIKE",
            "source_id": "seeded_synthetic_fixture",
            "event_start_time": pd.Series(dates[row_positions - 1], index=x.index).map(
                lambda t: t.isoformat()
            ),
            "event_end_time": decision_times.map(lambda t: t.isoformat()),
            "decision_time": decision_times.map(lambda t: t.isoformat()),
            "feature_available_at": decision_times.map(lambda t: t.isoformat()),
            "target_end_time": target_end_times.map(lambda t: t.isoformat()),
            "label_available_at": target_end_times.map(
                lambda t: (t + pd.Timedelta(minutes=1)).isoformat()
            ),
            "target_horizon_observations": 1,
            "run_id": run_dir.name,
            "config_version": "synthetic_feature_model_v1",
            "run_mode": "engineering_demo",
        },
        index=x.index,
    )
    availability_audit = {
        "schema_version": "1.0.0",
        "features": {
            feature_id: {
                "dependency_row_offsets": list(
                    FEATURE_REGISTRY[feature_id].dependency_offsets
                ),
                "rows": [
                    {
                        "status": "BLOCKED",
                        "decision_time": stamp.isoformat(),
                        "reason": "synthetic observations have no authenticated availability clocks",
                    }
                    for stamp in decision_times
                ],
            }
            for feature_id in x.columns
        },
    }
    feature_readiness = build_feature_readiness(
        x,
        selected_features=list(x.columns),
        source_rows=bars.loc[x.index],
        decision_times=decision_times,
        source_audit=acquisition_audit,
        availability_audit=availability_audit,
        availability_evidence={},
    )
    # Exercise purged chronological partitioning independent of the model's
    # final one-time chronological train/evaluation split.
    splits = create_purged_walk_forward_splits(
        decision_times.tolist(),
        target_end_times.tolist(),
        n_splits=3,
        min_train_size=max(30, len(x) // 3),
        embargo_observations=1,
    )
    dataset_dir = run_dir / "dataset"
    registry_records = feature_catalog()
    registry_payload = json.dumps(
        registry_records, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    processing_config = {
        "rows": rows,
        "seed": seed,
        "prediction_horizon_observations": 1,
        "walk_forward_splits": 3,
        "final_train_fraction": 0.8,
        "nested_alpha_grid": [0.01, 0.1, 1.0, 10.0],
        "feature_ids": list(x.columns),
        "warmup_policy": "exclude rows until every frozen candidate feature has its full trailing history; do not fill warmup NaNs",
        "input_rows": len(bars),
        "rows_excluded_for_feature_warmup": int((~feature_complete).sum()),
        "rows_excluded_for_unavailable_target": int(
            (feature_complete & ~target_available).sum()
        ),
        "exported_rows": len(x),
    }
    dataset_provenance = {
        "source": {
            "status": "SYNTHETIC_ONLY",
            "source_id": "seeded_synthetic_fixture",
            "input_sha256": synthetic_input_sha256,
        },
        "feature_registry": {
            "version": FEATURE_REGISTRY_VERSION,
            "catalog_sha256": hashlib.sha256(registry_payload).hexdigest(),
            "feature_ids": list(x.columns),
        },
        "code": {
            "git_revision": _git_revision(),
            "source_sha256": _source_fingerprints(),
        },
        "processing_config": processing_config,
        "runtime": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "packages": {
                name: importlib.metadata.version(name)
                for name in ("numpy", "pandas", "scipy", "matplotlib")
            },
        },
    }
    export_dataset(
        x,
        y,
        metadata,
        dataset_dir,
        mode="engineering_demo",
        provenance=dataset_provenance,
    )
    (run_dir / "feature_registry.json").write_text(
        json.dumps(registry_records, indent=2, sort_keys=True) + "\n"
    )
    source_audit = {
        "status": "SYNTHETIC_ONLY",
        "research_classification": "SYNTHETIC_TEST",
        "source_identity": "seeded synthetic fixture",
        "source_verified": False,
        "pit_status": "BLOCKED",
        "reason": "Synthetic observations exercise interfaces and provide no source or market evidence.",
        "acquisition_audit": acquisition_audit,
        "feature_readiness_status": feature_readiness["status"],
        "feature_readiness_blocked_count": sum(
            item["status"] == "BLOCKED"
            for item in feature_readiness["features"].values()
        ),
    }
    (run_dir / "source_pit_audit.json").write_text(
        json.dumps(source_audit, indent=2, sort_keys=True) + "\n"
    )
    (run_dir / "feature_readiness.json").write_text(
        json.dumps(feature_readiness, indent=2, sort_keys=True) + "\n"
    )
    split_report = [
        {
            "fold": fold.fold,
            "train_indices": list(fold.train_indices),
            "validation_indices": list(fold.validation_indices),
            "purged_indices": list(fold.purged_indices),
            "embargoed_indices": list(fold.embargoed_indices),
            "validation_start": fold.validation_start,
            "validation_end": fold.validation_end,
        }
        for fold in splits
    ]
    (run_dir / "chronological_splits.json").write_text(
        json.dumps(
            {
                "method": "expanding_walk_forward_with_label_overlap_purge_and_embargo",
                "embargo_observations": 1,
                "folds": split_report,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    screening = screen_feature_family(
        x,
        {1: y},
        decision_times.tolist(),
        {1: target_end_times.tolist()},
        family_id="engineering_demo_registry_v1_h1",
        mode="engineering_demo",
        n_splits=3,
        embargo_observations=0,
        negative_control_shift=5,
    )
    (run_dir / "feature_screening.json").write_text(
        json.dumps(screening, indent=2, sort_keys=True) + "\n"
    )
    model_dir = run_dir / "model"
    model_card = train_baseline(
        dataset_dir, model_dir, model="ridge", mode="engineering_demo"
    )
    tuned_model_dir = run_dir / "nested_ridge_model"
    tuned_model_card = train_baseline(
        dataset_dir,
        tuned_model_dir,
        model="ridge",
        mode="engineering_demo",
        alpha_grid=[0.01, 0.1, 1.0, 10.0],
    )
    zero_dir = run_dir / "zero_baseline"
    zero_card = train_baseline(
        dataset_dir, zero_dir, model="zero", mode="engineering_demo"
    )
    persistence_dir = run_dir / "persistence_baseline"
    persistence_card = train_baseline(
        dataset_dir, persistence_dir, model="persistence", mode="engineering_demo"
    )
    target_overlap_span = _maximum_target_overlap_span(
        metadata["decision_time"],
        metadata["target_end_time"],
        start_index=int(len(x) * 0.8),
    )
    model_comparisons = _paired_model_comparisons(
        run_dir, target_overlap_span=target_overlap_span
    )
    (run_dir / "model_comparisons.json").write_text(
        json.dumps(model_comparisons, indent=2, sort_keys=True) + "\n"
    )

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), constrained_layout=True)
    axes[0].plot(bars.index, bars["close"], color="#336699", linewidth=1)
    axes[0].set_title("Synthetic fixture (not market data)")
    axes[0].set_ylabel("synthetic level")
    axes[1].plot(x.index, x["realized_volatility_20"], color="#b45f06", linewidth=1)
    axes[1].set_title("Trailing 20 observation realized volatility")
    axes[1].set_ylabel("synthetic feature")
    fig.savefig(run_dir / "synthetic_diagnostics.png", dpi=120)
    plt.close(fig)

    inventory = {}
    for path in sorted(run_dir.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            inventory[str(path.relative_to(run_dir))] = {
                "sha256": _sha256(path),
                "bytes": path.stat().st_size,
            }
    manifest = {
        "schema_version": "1.0.0",
        "run_status": "RESEARCH_SANDBOX",
        "research_classification": "SYNTHETIC_TEST",
        "mode": "engineering_demo",
        "warning": "NOT VALIDATED / NOT FOR TRADING",
        "seed": seed,
        "synthetic_input_rows": rows,
        "dataset_rows": len(x),
        "git_revision": _git_revision(),
        "runtime": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "packages": {
                name: importlib.metadata.version(name)
                for name in ("numpy", "pandas", "scipy", "matplotlib")
            },
        },
        "run_config": {
            **processing_config,
            "models": [
                "ridge_fixed",
                "ridge_nested_alpha",
                "zero",
                "persistence_log_return_1",
            ],
            "feature_registry_version": FEATURE_REGISTRY_VERSION,
        },
        "input_fingerprints": {"synthetic_bars_sha256": synthetic_input_sha256},
        "feature_registry_sha256": hashlib.sha256(registry_payload).hexdigest(),
        "code_fingerprints": _source_fingerprints(),
        "dataset_contract_sha256": _sha256(dataset_dir / "contract.json"),
        "model_card_sha256": _sha256(model_dir / "model_card.json"),
        "nested_model_card_sha256": _sha256(tuned_model_dir / "model_card.json"),
        "nested_selected_alpha": tuned_model_card["selected_alpha"],
        "artifacts": inventory,
    }
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    # Verify every recorded output before returning the run path.
    for relative, details in inventory.items():
        path = run_dir / relative
        if (
            path.stat().st_size != details["bytes"]
            or _sha256(path) != details["sha256"]
        ):
            raise RuntimeError(f"artifact verification failed: {relative}")
    return {
        "run_dir": str(run_dir),
        "run_status": manifest["run_status"],
        "research_classification": manifest["research_classification"],
        "warning": manifest["warning"],
        "dataset_rows": len(x),
        "fold_count": len(splits),
        "ridge_metrics": model_card["metrics"],
        "zero_baseline_metrics": zero_card["metrics"],
        "nested_ridge_metrics": tuned_model_card["metrics"],
        "persistence_metrics": persistence_card["metrics"],
        "model_comparisons": model_comparisons,
        "nested_selected_alpha": tuned_model_card["selected_alpha"],
        "manifest": str(run_dir / "manifest.json"),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default="reports/figures")
    parser.add_argument("--rows", type=int, default=600)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    print(
        json.dumps(
            run_engineering_demo(args.output_root, rows=args.rows, seed=args.seed),
            indent=2,
            sort_keys=True,
        )
    )
