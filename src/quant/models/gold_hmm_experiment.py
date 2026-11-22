"""Validation-selected HMM-only return forecasts on the frozen Gold benchmark."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import hmmlearn
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from quant.models.gold_benchmark_data import (
    assert_contract_unchanged,
    load_benchmark,
    sha256_file,
    validate_predictions,
)
from quant.models.state_space.gold_hmm import HMMReturnForecaster
from quant.evaluation.metrics import forecasting_metrics


def run(output: Path):
    if output.exists():
        raise ValueError("output directory must be new")
    benchmark = load_benchmark()
    search, selected = [], {}
    # HMM parameters and state-conditional training means are fit on training
    # data only; validation targets select state count before evaluation.
    with threadpool_limits(limits=1):
        for horizon in (1, 5, 20):
            _, tx, ty = benchmark.batch(horizon, "train")
            _, vx, vy = benchmark.batch(horizon, "validation")
            candidates = []
            for states in (2, 3):
                model = HMMReturnForecaster(n_states=states).fit(tx, ty)
                forecast = model.predict(vx)
                score = float(np.sqrt(np.mean((forecast - vy) ** 2)))
                trace = list(map(float, model.hmm.monitor_.history))
                search.append(
                    {
                        "horizon": horizon,
                        "states": states,
                        "validation_rmse": score,
                        "iterations": model.hmm.monitor_.iter,
                        "converged_by_tolerance": bool(
                            len(trace) >= 2
                            and 0 <= trace[-1] - trace[-2] < model.hmm.tol
                        ),
                        "reached_iteration_limit": model.hmm.monitor_.iter
                        >= model.n_iter,
                        "log_likelihood_decreased": bool(
                            len(trace) >= 2 and trace[-1] < trace[-2]
                        ),
                        "log_likelihood_trace": json.dumps(trace),
                    }
                )
                converged = (
                    len(trace) >= 2 and 0 <= trace[-1] - trace[-2] < model.hmm.tol
                )
                if converged:
                    candidates.append((score, states, model))
            if not candidates:
                raise ValueError(f"no HMM candidate converged for horizon {horizon}")
            selected[horizon] = min(candidates, key=lambda item: (item[0], item[1]))
        predictions, results = [], []
        for horizon in (1, 5, 20):
            ti, _, _ = benchmark.batch(horizon, "train")
            vi, _, _ = benchmark.batch(horizon, "validation")
            ids, x, actual = benchmark.batch(horizon, "evaluation")
            _, states, model = selected[horizon]
            predicted = model.predict(x)
            frame = pd.DataFrame(
                {"sample_id": ids, "actual": actual, "prediction": predicted}
            )
            validate_predictions(ids, actual, frame)
            frame.insert(0, "horizon", horizon)
            frame.insert(0, "model", "hmm")
            frame["observation_date"] = benchmark.dates[ids]
            predictions.append(frame)
            metrics = forecasting_metrics(actual, predicted)
            parameters = states - 1 + states * (states - 1) + 2 * states * 117 + states
            results.append(
                {
                    "model": "hmm",
                    "model_version": "gaussian-hmm-v1",
                    "benchmark_version": benchmark.contract["protocol_version"],
                    "registry_sha256": benchmark.contract["feature_registry"]["sha256"],
                    "feature_count": 117,
                    "lookback": 8,
                    "horizon": horizon,
                    "train_count": len(ti),
                    "validation_count": len(vi),
                    "evaluation_count": len(ids),
                    "rmse": metrics["return_rmse"],
                    "mae": metrics["return_mae"],
                    "parameter_count": parameters,
                    "seed": 1729,
                    "update_policy": "offline_fixed",
                    "training_configuration": json.dumps(
                        {
                            "states": states,
                            "covariance": "diagonal",
                            "max_iterations": 80,
                            "selected_on": "validation_rmse",
                        },
                        sort_keys=True,
                    ),
                }
            )
    assert_contract_unchanged(benchmark.contract)
    output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(search).to_csv(
        output / "validation_search.csv", index=False, float_format="%.17g"
    )
    pd.concat(predictions, ignore_index=True).to_csv(
        output / "predictions.csv", index=False, float_format="%.17g"
    )
    for row in results:
        row["prediction_artifact_sha256"] = sha256_file(output / "predictions.csv")
    pd.DataFrame(results).to_csv(
        output / "results.csv", index=False, float_format="%.17g"
    )
    for h, (_, _, model) in selected.items():
        np.savez_compressed(
            output / f"hmm_h{h}.npz",
            startprob=model.hmm.startprob_,
            transmat=model.hmm.transmat_,
            means=model.hmm.means_,
            covars=model.hmm._covars_,
            state_means=model.state_means_,
        )
    manifest = {
        "status": "EXPLORATORY_UNVERIFIED_TIMING",
        "mode": "CONTROLLED_ARCHITECTURE",
        "contract_sha256": benchmark.contract_sha256,
        "registry_sha256": benchmark.contract["feature_registry"]["sha256"],
        "selection": "minimum validation RMSE among tolerance-converged two- or three-state candidates before evaluation labels",
        "seed": 1729,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "hmmlearn": hmmlearn.__version__,
        },
        "source_sha256": {
            str(p): sha256_file(p)
            for p in (
                Path(__file__),
                Path("src/quant/models/gold_hmm.py"),
                Path("src/quant/models/gold_benchmark_data.py"),
                Path("src/quant/models/unified_research_pipeline.py"),
                Path("src/quant/eda/datasets/contract.py"),
            )
        },
        "artifacts": {
            p.name: sha256_file(p) for p in sorted(output.iterdir()) if p.is_file()
        },
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.output), indent=2))


if __name__ == "__main__":
    main()
