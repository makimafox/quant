"""End-to-end integration checks on deterministic synthetic series only."""

import hashlib
import runpy
from pathlib import Path

import numpy as np
import pandas as pd

from quant.models.research_pipeline import _fit_predict


def test_synthetic_demo_writes_complete_hashed_bundle_without_holdout(tmp_path):
    runner = Path(__file__).parents[2] / "scripts" / "run_gold_target_synthetic_demo.py"
    run = runpy.run_path(str(runner))["run_synthetic_demo"](
        tmp_path / "synthetic_run", n_rows=1200, boundary=1200,
        seed=29, include_autogluon=False,
    )
    output = run["output_dir"]
    manifest = run["manifest"]
    assert manifest["classification"] == "SOFTWARE_VALIDATION_ONLY"
    assert manifest["dataset_type"].startswith("deterministic_synthetic")
    assert manifest["temporal_protocol"]["holdout_used"] is False
    assert manifest["temporal_protocol"]["point_in_time_validation_performed"] is False
    assert manifest["temporal_protocol"]["source_timing_status"] == "SOURCE_TIMING_UNVERIFIED"

    required = {
        "target_comparison.csv", "target_distribution_summary.csv", "target_autocorrelation.csv",
        "forecast_calibration.csv", "prediction_dispersion.csv",
        "direction_classification_metrics.csv", "volatility_forecast_metrics.csv",
        "probabilistic_forecast_metrics.csv", "regime_performance.csv",
        "walk_forward_target_comparison.csv", "prediction_outputs.csv", "report.md", "manifest.json",
        "paired_target_comparison.csv",
    }
    assert required.issubset({p.name for p in output.iterdir()})
    predictions = pd.read_csv(output / "prediction_outputs.csv")
    assert {"return", "direction", "volatility", "probabilistic"}.issubset(set(predictions.task))
    assert ((predictions.origin_index + predictions.horizon) < 1200).all()
    assert len(run["figure_paths"]) == 36
    assert {p.suffix for p in run["figure_paths"]} == {".png", ".svg", ".pdf"}

    for relative, expected_hash in manifest["files_sha256"].items():
        path = output / relative
        assert path.exists()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected_hash


def test_existing_autogluon_adapter_runs_on_synthetic_fold(tmp_path):
    rng = np.random.default_rng(19)
    features = pd.DataFrame(rng.normal(size=(220, 5)), columns=list("abcde"))
    target = features.a.to_numpy() * .01 + rng.normal(scale=.01, size=len(features))
    fit = np.arange(0, 120)
    tune = np.arange(130, 175)
    test = np.arange(180, 220)
    tune_prediction, test_prediction, details = _fit_predict(
        "autogluon", features, target, fit, tune, test,
        model_dir=tmp_path / "autogluon_smoke", time_limit=5,
    )
    assert tune_prediction.shape == tune.shape
    assert test_prediction.shape == test.shape
    assert np.isfinite(tune_prediction).all() and np.isfinite(test_prediction).all()
    assert details["model"] == "autogluon"
    assert details["best_model"]

