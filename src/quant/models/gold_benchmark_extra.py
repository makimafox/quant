"""Additional native-model adapters for the frozen Gold 117 benchmark."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from quant.models.gold_benchmark_data import (
    assert_contract_unchanged,
    load_benchmark,
    sha256_file,
    validate_predictions,
)
from quant.models.kernel.nadaraya_watson import GaussianNadarayaWatsonRegressor
from quant.evaluation.metrics import forecasting_metrics


def run(output: Path, *, time_limit: int = 20):
    if output.exists() or time_limit < 1:
        raise ValueError("output must be new and time_limit positive")
    b = load_benchmark()
    names = [
        f"lag{lag}__{name}" for lag in range(7, -1, -1) for name in b.feature_names
    ]
    if len(names) != 936 or len(set(names)) != 936:
        raise ValueError(
            "flattened feature names do not preserve the entire registered window"
        )
    # Validate every horizon before starting any expensive model.
    for h in (1, 5, 20):
        for partition in ("train", "validation", "evaluation"):
            ids, windows, y = b.batch(h, partition)
            if (
                windows.shape != (len(ids), 8, 117)
                or not np.isfinite(windows).all()
                or not np.isfinite(y).all()
            ):
                raise ValueError("invalid canonical windows or targets")
    from autogluon.features.generators import IdentityFeatureGenerator
    from autogluon.tabular import TabularPredictor

    output.mkdir(parents=True, exist_ok=False)
    predictions, metrics, timings = [], [], {}
    with threadpool_limits(limits=1):
        for h in (1, 5, 20):
            train_id, tx, ty = b.batch(h, "train")
            val_id, vx, vy = b.batch(h, "validation")
            test_id, ex, ey = b.batch(h, "evaluation")

            def flat(z):
                return z.reshape(len(z), 936)

            # Bandwidth is selected using validation labels alone, before holdout predictions.
            started = time.perf_counter()
            candidates = (8.0, 16.0, 32.0, 64.0)
            scores = []
            for bandwidth in candidates:
                estimator = GaussianNadarayaWatsonRegressor(
                    bandwidth, standardize=False
                ).fit(flat(tx), ty)
                estimate = estimator.predict(flat(vx))
                scores.append(float(np.sqrt(np.mean((estimate - vy) ** 2))))
            best = candidates[int(np.argmin(scores))]
            estimator = GaussianNadarayaWatsonRegressor(best, standardize=False).fit(
                flat(tx), ty
            )
            nw = estimator.predict(flat(ex))
            timings[f"nadaraya_watson_h{h}"] = {
                "seconds": time.perf_counter() - started,
                "bandwidth_candidates": list(candidates),
                "validation_rmse": scores,
                "selected_bandwidth": best,
            }
            # Use the identity generator, then verify that AutoGluon did not remove or reorder any input.
            train_frame = pd.DataFrame(flat(tx), columns=names)
            train_frame["__target"] = ty
            val_frame = pd.DataFrame(flat(vx), columns=names)
            val_frame["__target"] = vy
            eval_frame = pd.DataFrame(flat(ex), columns=names)
            started = time.perf_counter()
            predictor = TabularPredictor(
                label="__target",
                problem_type="regression",
                eval_metric="root_mean_squared_error",
                path=str(output / f"autogluon_h{h}"),
                verbosity=0,
                learner_kwargs={"random_state": 1729},
            )
            predictor.fit(
                train_data=train_frame,
                tuning_data=val_frame,
                time_limit=time_limit,
                hyperparameters={"GBM": {}},
                feature_generator=IdentityFeatureGenerator(random_state=1729),
                fit_weighted_ensemble=False,
                num_cpus=1,
                num_gpus=0,
            )
            if predictor.features() != names:
                raise ValueError(
                    "AutoGluon removed or reordered controlled input features"
                )
            ag = predictor.predict(eval_frame).to_numpy(float)
            timings[f"autogluon_h{h}"] = {
                "seconds": time.perf_counter() - started,
                "time_limit_seconds": time_limit,
                "best_model": predictor.model_best,
                "generator": "identity",
                "input_columns_verified": len(names),
            }
            for model, prediction in (("nadaraya_watson", nw), ("autogluon", ag)):
                frame = pd.DataFrame(
                    {"sample_id": test_id, "actual": ey, "prediction": prediction}
                )
                validate_predictions(test_id, ey, frame)
                frame.insert(0, "horizon", h)
                frame.insert(0, "model", model)
                frame["observation_date"] = b.dates[test_id]
                predictions.append(frame)
                score = forecasting_metrics(ey, prediction)
                metrics.append(
                    {
                        "model": model,
                        "model_version": "controlled-v1",
                        "benchmark_version": b.contract["protocol_version"],
                        "registry_sha256": b.contract["feature_registry"]["sha256"],
                        "feature_count": 117,
                        "lookback": 8,
                        "horizon": h,
                        "train_count": len(train_id),
                        "validation_count": len(val_id),
                        "evaluation_count": len(test_id),
                        "rmse": score["return_rmse"],
                        "mae": score["return_mae"],
                        "parameter_count": None,
                        "seed": 1729,
                        "update_policy": "offline_fixed",
                        "training_configuration": json.dumps(timings[f"{model}_h{h}"]),
                    }
                )
    assert_contract_unchanged(b.contract)
    pd.concat(predictions).to_csv(
        output / "predictions.csv", index=False, float_format="%.17g"
    )
    prediction_sha = sha256_file(output / "predictions.csv")
    for r in metrics:
        r["prediction_artifact_sha256"] = prediction_sha
    pd.DataFrame(metrics).to_csv(
        output / "results.csv", index=False, float_format="%.17g"
    )
    manifest = {
        "mode": "CONTROLLED_ARCHITECTURE",
        "status": "EXPLORATORY_UNVERIFIED_TIMING",
        "contract_sha256": b.contract_sha256,
        "registry_sha256": b.contract["feature_registry"]["sha256"],
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "autogluon_tabular": __import__(
                "importlib.metadata", fromlist=["version"]
            ).version("autogluon.tabular"),
        },
        "source_sha256": {
            str(p): sha256_file(p)
            for p in (
                Path(__file__),
                Path("src/quant/models/gold_benchmark_data.py"),
                Path("src/quant/models/kernel_regression.py"),
                Path("src/quant/models/unified_research_pipeline.py"),
                Path("src/quant/eda/datasets/contract.py"),
                Path("src/quant/models/metrics.py"),
            )
        },
        "timings": timings,
        "artifacts": {
            p.relative_to(output).as_posix(): sha256_file(p)
            for p in sorted(output.rglob("*"))
            if p.is_file()
        },
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--time-limit", type=int, default=20)
    args = p.parse_args()
    print(json.dumps(run(args.output, time_limit=args.time_limit), indent=2))


if __name__ == "__main__":
    main()
