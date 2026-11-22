"""Validation-selected HMM + online delta on the frozen Gold benchmark."""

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
from quant.models.state_space.hmm_delta import regime_delta_forecast
from quant.evaluation.metrics import forecasting_metrics

GRID = tuple(
    {"learning_rate": rate, "l2": l2}
    for rate in (0.01, 0.1, 0.5)
    for l2 in (0.0, 0.001)
)


def run(output: Path):
    if output.exists():
        raise ValueError("output directory must be new")
    b = load_benchmark()
    selected, search = {}, []
    with threadpool_limits(limits=1):
        # All selections are finalized before evaluation labels are accessed.
        for h in (1, 5, 20):
            _, tx, ty = b.batch(h, "train")
            vi, vx, vy = b.batch(h, "validation")
            hmm = HMMReturnForecaster(n_states=2).fit(tx, ty)
            history = list(map(float, hmm.hmm.monitor_.history))
            if len(history) < 2 or not 0 <= history[-1] - history[-2] < hmm.hmm.tol:
                raise ValueError(f"HMM did not converge by tolerance for horizon {h}")
            tp, vp = hmm.state_probabilities(tx), hmm.state_probabilities(vx)
            train_flat, val_flat = tx.reshape(len(tx), -1), vx.reshape(len(vx), -1)
            choices = []
            for number, config in enumerate(GRID):
                prediction, _, _ = regime_delta_forecast(
                    train_flat, ty, tp, val_flat, vy, vp, vi, h, **config
                )
                score = float(np.sqrt(np.mean((prediction - vy) ** 2)))
                search.append(
                    {
                        "horizon": h,
                        "candidate": number,
                        "config": json.dumps(config, sort_keys=True),
                        "validation_rmse": score,
                        "hmm_states": 2,
                        "hmm_iterations": hmm.hmm.monitor_.iter,
                        "hmm_log_likelihood": json.dumps(history),
                    }
                )
                choices.append((score, number, config))
            _, _, best = min(choices, key=lambda item: (item[0], item[1]))
            selected[h] = (hmm, tp, best)
        predictions, results, artifacts = [], [], {}
        for h in (1, 5, 20):
            ti, tx, ty = b.batch(h, "train")
            vi, _, _ = b.batch(h, "validation")
            ids, x, actual = b.batch(h, "evaluation")
            hmm, tp, config = selected[h]
            ep = hmm.state_probabilities(x)
            pred, initial, final = regime_delta_forecast(
                tx.reshape(len(tx), -1),
                ty,
                tp,
                x.reshape(len(x), -1),
                actual,
                ep,
                ids,
                h,
                **config,
            )
            frame = pd.DataFrame(
                {"sample_id": ids, "actual": actual, "prediction": pred}
            )
            validate_predictions(ids, actual, frame)
            frame.insert(0, "horizon", h)
            frame.insert(0, "model", "hmm_delta")
            frame["observation_date"] = b.dates[ids]
            predictions.append(frame)
            scores = forecasting_metrics(actual, pred)
            results.append(
                {
                    "model": "hmm_delta",
                    "model_version": "hmm-delta-v1",
                    "benchmark_version": b.contract["protocol_version"],
                    "registry_sha256": b.contract["feature_registry"]["sha256"],
                    "feature_count": 117,
                    "lookback": 8,
                    "horizon": h,
                    "train_count": len(ti),
                    "validation_count": len(vi),
                    "evaluation_count": len(ids),
                    "rmse": scores["return_rmse"],
                    "mae": scores["return_mae"],
                    "parameter_count": 2 * 937 + (1 + 2 + 2 * 2 * 117),
                    "seed": 1729,
                    "update_policy": "online_matured_labels",
                    "training_configuration": json.dumps(
                        {**config, "hmm_states": 2, "covariance": "diagonal"},
                        sort_keys=True,
                    ),
                }
            )
            artifacts[h] = {
                "startprob": hmm.hmm.startprob_,
                "transmat": hmm.hmm.transmat_,
                "means": hmm.hmm.means_,
                "covars": hmm.hmm._covars_,
                "initial_delta_weights": initial,
                "final_delta_weights": final,
                "evaluation_state_probabilities": ep,
            }
    assert_contract_unchanged(b.contract)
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
    for h, state in artifacts.items():
        np.savez_compressed(output / f"hmm_delta_h{h}.npz", **state)
    manifest = {
        "status": "EXPLORATORY_UNVERIFIED_TIMING",
        "mode": "CONTROLLED_ARCHITECTURE",
        "contract_sha256": b.contract_sha256,
        "registry_sha256": b.contract["feature_registry"]["sha256"],
        "selection": "two-state training-only HMM; delta settings chosen by validation RMSE before evaluation",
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
                Path("src/quant/models/hmm_delta.py"),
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
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(run(args.output), indent=2))


if __name__ == "__main__":
    main()
