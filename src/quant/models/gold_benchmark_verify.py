"""Independently verify controlled prediction alignment before reporting results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quant.models.gold_benchmark import MODELS
from quant.models.gold_benchmark_data import (
    load_benchmark,
    sha256_file,
    validate_predictions,
)


def verify_run(output: Path, models=MODELS, horizons=(1, 5, 20)) -> None:
    benchmark = load_benchmark()
    manifest = json.loads((output / "manifest.json").read_text())
    if (
        manifest["mode"] != "CONTROLLED_ARCHITECTURE"
        or manifest["contract_sha256"] != benchmark.contract_sha256
        or manifest["registry_sha256"]
        != benchmark.contract["feature_registry"]["sha256"]
    ):
        raise ValueError("run does not match frozen benchmark")
    for name, digest in manifest["artifacts"].items():
        if sha256_file(output / name) != digest:
            raise ValueError(f"artifact hash mismatch: {name}")
    predictions = pd.read_csv(output / "predictions.csv", float_precision="round_trip")
    results = pd.read_csv(output / "results.csv", float_precision="round_trip")
    expected = {(model, horizon) for model in models for horizon in horizons}
    if (
        set(zip(predictions.model, predictions.horizon)) != expected
        or set(zip(results.model, results.horizon)) != expected
        or len(results) != len(expected)
    ):
        raise ValueError(
            "run contains missing, duplicate or unregistered model/horizon results"
        )
    prediction_hash = sha256_file(output / "predictions.csv")
    for model, h in expected:
        ids, _, actual = benchmark.batch(h, "evaluation")
        group = predictions[(predictions.model == model) & (predictions.horizon == h)]
        validate_predictions(ids, actual, group)
        if not np.array_equal(group.observation_date.to_numpy(), benchmark.dates[ids]):
            raise ValueError("prediction dates do not match canonical timeline")
        result = results[(results.model == model) & (results.horizon == h)].iloc[0]
        residual = group.prediction.to_numpy() - actual
        if (
            result.benchmark_version != benchmark.contract["protocol_version"]
            or result.registry_sha256
            != benchmark.contract["feature_registry"]["sha256"]
            or result.lookback != 8
            or result.feature_count != (0 if model == "zero_return" else 117)
            or result.train_count != len(benchmark.batch(h, "train")[0])
            or result.validation_count != len(benchmark.batch(h, "validation")[0])
            or result.evaluation_count != len(ids)
            or result.prediction_artifact_sha256 != prediction_hash
            or not np.isclose(result.rmse, np.sqrt(np.mean(residual**2)), rtol=1e-14)
            or not np.isclose(result.mae, np.mean(np.abs(residual)), rtol=1e-14)
        ):
            raise ValueError(
                "result metadata or metrics do not match verified predictions"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--model-set", choices=["core", "extra", "early"], default="core"
    )
    args = parser.parse_args()
    if args.model_set == "early":
        settings = json.loads((args.output / "settings.json").read_text())
        verify_run(args.output, tuple(settings["models"]), tuple(settings["horizons"]))
    else:
        verify_run(
            args.output,
            MODELS if args.model_set == "core" else ("nadaraya_watson", "autogluon"),
        )
    print(
        "Controlled run verified: contract, hashes, samples, targets, dates and scores"
    )


if __name__ == "__main__":
    main()
