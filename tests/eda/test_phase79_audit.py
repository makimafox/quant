from __future__ import annotations

from research.quant.phase79.independent_audit import audit_phase79


def _artifacts(tmp_path):
    (tmp_path / "spec.json").write_text("spec")
    return {
        "experiment_specification": {"horizons": [1, 5, 20], "models": ["training_mean", "persistence", "ewma", "ridge"]},
        "execution_results": {
            "dataset_classification": "SYNTHETIC_SOFTWARE_TEST",
            "empirical_execution": "NOT_PERFORMED",
            "target_oracle": {"synthetic_closes": [10, 11, 10], "targets": [
                {"horizon": 1, "origin_index": 0, "target": 0.09531017980432493}]},
            "temporal_rows": [{"feature_available_at": "2020-01-01T00:00:00Z", "prediction_cutoff": "2020-01-01T00:00:00Z",
                               "target_interval_start": "2020-01-02T00:00:00Z", "target_realization": "2020-01-03T00:00:00Z",
                               "label_available_at": "2020-01-03T00:00:00Z"}],
            "folds": [{"train_indices": [0, 1], "evaluation_indices": [4, 5], "purge_embargo_rows": 2}],
        },
        "model_comparison": {"horizons": {}},
        "feature_ablation": {"feature_families": ["market", "macro"], "comparisons": [
            {"removed_family": "market", "origin_ids": [10, 11]}, {"removed_family": "macro", "origin_ids": [10, 11]}]},
        "software_verification": {"checks": {k: "PASS" for k in ["unauthorized_empirical_execution_rejected", "deterministic_replay", "train_only_preprocessing", "ewma_update_timing"]}},
        "reproducibility_manifest": {"artifact_sha256": {"spec.json": __import__("hashlib").sha256(b"spec").hexdigest()}},
    }


def test_audit_recomputes_target_and_rejects_missing_model_metric_evidence(tmp_path):
    result = audit_phase79(tmp_path, _artifacts(tmp_path))
    assert result["checks"]["target_alignment_oracle"]["status"] == "PASS"
    assert result["checks"]["synthetic_empirical_separation"]["status"] == "PASS"
    assert result["checks"]["models_and_metric_oracle"]["status"] == "FAIL"
    assert result["verdict"] == "DEFECTS_FOUND"


def test_audit_rejects_empirical_label_for_synthetic_run(tmp_path):
    artifacts = _artifacts(tmp_path)
    artifacts["execution_results"]["dataset_classification"] = "SYNTHETIC"
    artifacts["execution_results"]["empirical_execution"] = "COMPLETED"
    result = audit_phase79(tmp_path, artifacts)
    assert result["checks"]["synthetic_empirical_separation"]["status"] == "FAIL"
