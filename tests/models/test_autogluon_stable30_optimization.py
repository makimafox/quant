import hashlib
import json
from pathlib import Path

import pandas as pd


RUN = Path("reports/figures/gold_feature_importance/2026-11-19_stable30_autogluon_optimization")


def test_nested_stable30_lists_and_predictions_use_original_timeline():
    manifest = json.loads((RUN / "manifest.json").read_text())
    selections = pd.read_csv(RUN / "stable30_feature_selection.csv")
    predictions = pd.read_csv(RUN / "outer_predictions.csv")
    assert manifest["stable_feature_count"] == 30
    assert selections.groupby(["horizon", "fold"]).feature.nunique().eq(30).all()
    assert selections.dataset_fingerprint.notna().all()
    assert selections.configuration_id.notna().all()
    assert selections.positive_inner_folds.between(0, 2).all()
    assert (predictions.target_end_index < 2064).all()
    assert predictions.original_timeline_index.notna().all()
    assert predictions.feature_count.eq(30).all()
    assert predictions.dataset_fingerprint.notna().all()
    assert predictions.configuration_id.notna().all()


def test_autogluon_tuning_and_refit_are_horizon_purged():
    manifest = json.loads((RUN / "manifest.json").read_text())
    assert manifest["fit_counts"] == {"autogluon_fits": 9, "autogluon_failures": 0, "ridge_fits": 9}
    for config in manifest["model_configurations"].values():
        assert config["status"] == "FIT"
        fit = set(config["fit_indices_before_refit"])
        tune = set(config["tuning_indices"])
        final_train = set(config["training_indices_after_refit"])
        assert fit.isdisjoint(tune)
        assert final_train == fit | tune
        assert set(config["purged_fit_tune_embargo_indices"]).isdisjoint(final_train)
        assert config["target_end_before_validation"]
        assert config["training_rows_after_refit"] == len(final_train)


def test_autogluon_meets_ridge_on_each_stable30_outer_fold():
    metrics = pd.read_csv(RUN / "paired_metrics_by_fold.csv")
    summary = pd.read_csv(RUN / "paired_metrics_by_horizon.csv")
    assert len(metrics) == 9
    assert metrics.autogluon_rmse.le(metrics.ridge_rmse).all()
    assert summary.folds_assessed.eq(3).all()
    assert summary.mean_autogluon_rmse.le(summary.mean_ridge_rmse).all()
    assert summary.folds_autogluon_better.eq(3).all()


def test_stable30_run_artifact_hashes_match():
    manifest = json.loads((RUN / "manifest.json").read_text())
    for relative, expected in manifest["output_sha256"].items():
        path = RUN / relative
        assert path.is_file()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
