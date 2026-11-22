import json

import numpy as np
import pandas as pd

from quant.models.gold_macro.online_update import adapt_residuals
from quant.models.gold_macro import pipeline


def test_online_correction_is_capped_by_validation_rmse():
    ids = np.arange(100, 150)
    features = np.full((len(ids), 2), 10.0)
    targets = np.full(len(ids), 0.2)
    base = np.zeros(len(ids))

    forecasts, corrections, _, events, _ = adapt_residuals(
        ids,
        features,
        targets,
        base,
        horizon=1,
        policy="rmse-trigger",
        learning_rate=1.0,
        validation_rmse=0.01,
        rmse_window_observations=5,
        rmse_check_every_observations=1,
        rmse_confirm_checks=1,
    )

    assert events
    assert max(np.abs(corrections)) <= 0.01
    np.testing.assert_allclose(forecasts, base + corrections)


def test_ab_suite_marks_model_fit_failures_as_partial(tmp_path, monkeypatch):
    def fake_run(output, **options):
        output.mkdir(parents=True)
        training = output / "training"
        report = output / "report"
        snapshot = output / "warehouse_snapshot"
        training.mkdir()
        report.mkdir()
        snapshot.mkdir()
        status = "failed" if options.get("warmup_policy") == "impute-only" else "complete"
        pd.DataFrame(
            [{"model": "hmm", "horizon": 5, "status": status}]
        ).to_csv(training / "results.csv", index=False)
        pd.DataFrame(
            [{"model": "hmm", "horizon": 5, "cost_bps_per_side": 5, "return_rmse": 0.1}]
        ).to_csv(report / "test_and_backtest_metrics.csv", index=False)
        return {"output": output, "training": training, "report": report}

    monkeypatch.setattr(pipeline, "run_pipeline", fake_run)
    monkeypatch.setattr(pipeline, "_write_ab_figures", lambda *_: [])
    suite = tmp_path / "suite"

    pipeline.run_ab_suite(suite, warmup_policy="train-filter")

    manifest = json.loads((suite / "ab_matrix.json").read_text())
    warmup = next(run for run in manifest["runs"] if run["case"] == "warmup-alternative")
    assert warmup["status"] == "partial"
    assert warmup["failed_model_fits"] == [
        {"model": "hmm", "horizon": 5, "status": "failed"}
    ]
    assert (suite / warmup["output"]).is_dir()
