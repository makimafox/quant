import hashlib
import json
from pathlib import Path

import pandas as pd


RUN = Path("reports/figures/gold_feature_importance/2026-11-18_phase_feature_importance_02")


def test_saved_run_preserves_timeline_and_selection_audit():
    manifest = json.loads((RUN / "manifest.json").read_text())
    predictions = pd.read_csv(RUN / "outer_predictions.csv")
    selection = pd.read_csv(RUN / "feature_selection_audit.csv")
    assert manifest["holdout_rows_used_for_selection_or_modeling"] == 0
    assert (predictions.target_end_index < 2064).all()
    assert predictions.original_timeline_index.notna().all()
    assert predictions.dataset_fingerprint.notna().all()
    assert predictions.configuration_id.notna().all()
    assert len(selection) == 3 * 3 * 117
    assert selection.groupby(["horizon", "outer_fold"]).size().eq(117).all()
    assert selection.selection_frozen_before_outer_prediction.all()
    assert selection.original_timeline_index.notna().all()
    assert selection.dataset_fingerprint.notna().all()
    assert selection.configuration_id.notna().all()


def test_saved_ablation_windows_and_autogluon_tuning_are_isolated():
    predictions = pd.read_csv(RUN / "outer_predictions.csv")
    for (horizon, fold), part in predictions.groupby(["horizon", "fold"]):
        expected = set(part.loc[part.model.eq("ridge") & part.feature_set.eq("all_features"),
                                "original_timeline_index"])
        assert expected
        for model in ("ridge", "autogluon"):
            modeled = part.loc[part.model.eq(model)]
            for _, subset in modeled.groupby("feature_set"):
                assert set(subset.original_timeline_index) == expected

    nested = json.loads((RUN / "nested_split_manifest.json").read_text())
    configs = nested["models"]["autogluon_configurations"]
    assert len(configs) == 63
    for config in configs.values():
        fit = config["fit_indices"]
        tuning = config["tuning_indices"]
        evaluation = config["evaluation_indices"]
        assert set(fit).isdisjoint(tuning)
        assert max(fit) + config["horizon"] < min(tuning) < min(evaluation)
        assert max(tuning) + config["horizon"] < min(evaluation)
        assert config["target_end_before_validation"]
        assert config["status"] == "FIT"


def test_figure_exports_match_declared_artifacts_and_hashes():
    manifest = json.loads((RUN / "manifest.json").read_text())
    assert len(manifest["figure_files"]) == 12
    exported = [name for names in manifest["figure_files"].values() for name in names]
    assert len(exported) == 36
    for extension in (".png", ".svg", ".pdf"):
        assert sum(name.endswith(extension) for name in exported) == 12
    for relative, expected_hash in manifest["output_sha256"].items():
        path = RUN / relative
        assert path.is_file()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected_hash


def test_figure_source_tables_match_saved_research_data():
    ablation = pd.read_csv(RUN / "feature_group_ablation.csv")
    metrics = pd.read_csv(RUN / "forecast_metrics_by_fold.csv")
    expected_corr = ablation.loc[ablation.model.eq("ridge")].pivot_table(
        index="feature_set", columns="horizon", values="mean_forecast_correlation"
    ).sort_index().sort_index(axis=1)
    expected_from_folds = metrics.loc[metrics.model.eq("ridge")].groupby(
        ["feature_set", "horizon"]
    ).forecast_correlation.mean().unstack("horizon").sort_index().sort_index(axis=1)
    pairwise_corr = pd.read_csv(RUN / "forecast_correlation_by_feature_set.csv")
    saved_corr = pairwise_corr.loc[pairwise_corr.model.eq("ridge")]
    assert (saved_corr.common_timestamps > 0).all()
    assert expected_corr.index.equals(expected_from_folds.index)
    pd.testing.assert_frame_equal(expected_corr, expected_from_folds, check_freq=False)
    assert saved_corr.feature_set_a.notna().all() and saved_corr.feature_set_b.notna().all()
    assert metrics.same_validation_timestamps_within_fold.all()
    assert set(pd.read_csv(RUN / "stable_feature_selection_frequency.csv").feature) == set(
        pd.read_csv(RUN / "feature_selection_audit.csv").feature
    )
    assert set(pd.read_csv(RUN / "cluster_importance_stability.csv").members).issubset(
        set(pd.read_csv(RUN / "cluster_importance_by_fold.csv").members)
    )
