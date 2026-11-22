"""Fit and decompose AutoGluon candidate models on the frozen Gold benchmark.

This run uses the existing horizon-specific top-30 feature sets and chronological
train/validation/evaluation partitions. AutoGluon trains its full ``default``
tabular portfolio; each leaderboard model is scored separately on evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from autogluon.features.generators import IdentityFeatureGenerator
from autogluon.tabular import TabularPredictor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from quant.models.gold_benchmark_data import assert_contract_unchanged, load_benchmark


DEFAULT_OUTPUT = Path("reports/figures/gold_autogluon_candidates_v1")
SOURCE = Path("src/quant/models/gold_autogluon_candidates.py")
FEATURE_SELECTION = Path(
    "reports/figures/gold_permutation_top30_v4/selected_features.json"
)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _frame(windows: np.ndarray, names: tuple[str, ...]) -> pd.DataFrame:
    columns = [f"lag{lag}__{name}" for lag in range(7, -1, -1) for name in names]
    return pd.DataFrame(windows.reshape(len(windows), -1), columns=columns)


def run(output: Path = DEFAULT_OUTPUT, *, time_limit: int = 300) -> dict:
    if output.exists():
        raise ValueError(
            f"output already exists: {output}; choose a new output directory"
        )
    if time_limit < 1:
        raise ValueError("time_limit must be positive")

    benchmark = load_benchmark()
    assert_contract_unchanged(benchmark.contract)
    selection = json.loads(FEATURE_SELECTION.read_text())
    output.mkdir(parents=True)
    all_predictions: list[pd.DataFrame] = []
    all_metrics: list[dict] = []
    all_leaderboards: list[pd.DataFrame] = []
    fit_summary: dict[str, dict] = {}

    for horizon in (1, 5, 20):
        selected_ids = set(selection[str(horizon)]["feature_ids"])
        mask = np.asarray([name in selected_ids for name in benchmark.feature_names])
        names = benchmark.feature_names
        train_ids, train_x, train_y = benchmark.batch(horizon, "train")
        valid_ids, valid_x, valid_y = benchmark.batch(horizon, "validation")
        eval_ids, eval_x, eval_y = benchmark.batch(horizon, "evaluation")
        train_x, valid_x, eval_x = (
            np.array(x, copy=True) for x in (train_x, valid_x, eval_x)
        )
        for x in (train_x, valid_x, eval_x):
            x[:, :, ~mask] = 0.0

        train = _frame(train_x, names)
        train["__target"] = train_y
        valid = _frame(valid_x, names)
        valid["__target"] = valid_y
        evaluation = _frame(eval_x, names)
        model_path = output / f"h{horizon}"
        predictor = TabularPredictor(
            label="__target",
            problem_type="regression",
            eval_metric="root_mean_squared_error",
            path=str(model_path),
            verbosity=1,
            learner_kwargs={"random_state": 1729},
        )
        predictor.fit(
            train_data=train,
            tuning_data=valid,
            time_limit=time_limit,
            hyperparameters="default",
            feature_generator=IdentityFeatureGenerator(random_state=1729),
            fit_weighted_ensemble=True,
            num_cpus=1,
            num_gpus=0,
        )

        leaderboard = predictor.leaderboard(silent=True)
        leaderboard.insert(0, "horizon", horizon)
        leaderboard["role"] = leaderboard["model"].map(
            lambda name: "ensemble"
            if "WeightedEnsemble" in name
            else "individual_candidate"
        )
        all_leaderboards.append(leaderboard)
        model_names = predictor.model_names()
        fit_summary[str(horizon)] = {
            "train_samples": len(train_ids),
            "validation_samples": len(valid_ids),
            "evaluation_samples": len(eval_ids),
            "selected_feature_count": int(mask.sum()),
            "model_names": model_names,
            "leaderboard_models": leaderboard["model"].tolist(),
            "best_model": predictor.model_best,
        }

        for model_name in model_names:
            predicted = predictor.predict(evaluation, model=model_name).to_numpy(
                dtype=float
            )
            if predicted.shape != eval_y.shape or not np.isfinite(predicted).all():
                raise ValueError(
                    f"invalid evaluation predictions for {model_name}, h={horizon}"
                )
            mse = float(mean_squared_error(eval_y, predicted))
            role = (
                "ensemble"
                if "WeightedEnsemble" in model_name
                else "individual_candidate"
            )
            all_metrics.append(
                {
                    "model": model_name,
                    "role": role,
                    "horizon": horizon,
                    "evaluation_count": len(eval_y),
                    "rmse": float(np.sqrt(mse)),
                    "mae": float(mean_absolute_error(eval_y, predicted)),
                    "mse": mse,
                    "prediction_variance": float(np.var(predicted)),
                    "prediction_target_correlation": float(
                        np.corrcoef(predicted, eval_y)[0, 1]
                    ),
                }
            )
            all_predictions.append(
                pd.DataFrame(
                    {
                        "model": model_name,
                        "role": role,
                        "horizon": horizon,
                        "sample_id": eval_ids,
                        "observation_date": benchmark.dates[eval_ids],
                        "actual": eval_y,
                        "prediction": predicted,
                    }
                )
            )

    metrics = pd.DataFrame(all_metrics)
    metrics.to_csv(output / "candidate_metrics.csv", index=False, float_format="%.17g")
    pd.concat(all_predictions, ignore_index=True).to_csv(
        output / "candidate_predictions.csv", index=False, float_format="%.17g"
    )
    pd.concat(all_leaderboards, ignore_index=True).to_csv(
        output / "leaderboards.csv", index=False, float_format="%.17g"
    )
    (output / "fit_summary.json").write_text(json.dumps(fit_summary, indent=2) + "\n")
    assert_contract_unchanged(benchmark.contract)
    manifest = {
        "protocol": "gold-117-controlled-v1",
        "feature_selection": str(FEATURE_SELECTION),
        "feature_selection_sha256": _digest(FEATURE_SELECTION),
        "benchmark_sha256": benchmark.contract_sha256,
        "source_sha256": _digest(SOURCE),
        "autogluon_version": __import__(
            "importlib.metadata", fromlist=["version"]
        ).version("autogluon.tabular"),
        "hyperparameters": "AutoGluon default portfolio",
        "time_limit_seconds_per_horizon": time_limit,
        "evaluation_policy": "individual leaderboard candidates and weighted ensembles scored on frozen evaluation partition",
        "fit_summary": fit_summary,
        "artifacts_sha256": {
            path.name: _digest(path)
            for path in output.iterdir()
            if path.is_file() and path.name != "manifest.json"
        },
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--time-limit", type=int, default=300, help="seconds per horizon"
    )
    args = parser.parse_args()
    print(json.dumps(run(args.output, time_limit=args.time_limit), indent=2))


if __name__ == "__main__":
    main()
