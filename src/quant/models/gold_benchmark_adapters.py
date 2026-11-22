"""Registration boundary for future controlled Gold forecasting models."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from quant.models.gold_benchmark_data import (
    BenchmarkData,
    assert_contract_unchanged,
    sha256_file,
    validate_predictions,
)
from quant.evaluation.metrics import forecasting_metrics


class ControlledAdapter(Protocol):
    """Implement fit/predict on the shared representation; evaluation labels are withheld."""

    feature_ids: tuple[str, ...]
    lookback: int
    representation: str  # 'sequence' or 'flattened'
    model_version: str
    parameter_count: int | None
    training_configuration: dict
    seed: int
    update_policy: str

    def fit(
        self,
        train_x: np.ndarray,
        train_y: np.ndarray,
        validation_x: np.ndarray,
        validation_y: np.ndarray,
    ) -> None: ...
    def predict(
        self, evaluation_x: np.ndarray, sample_ids: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]: ...


@dataclass
class ModelRegistry:
    """Register compatible adapters without modifying the frozen dataset or contract."""

    benchmark: BenchmarkData

    def __post_init__(self):
        self._adapters: dict[str, ControlledAdapter] = {}

    def register(self, name: str, adapter: ControlledAdapter) -> None:
        if not name or name in self._adapters:
            raise ValueError("model name must be non-empty and unique")
        if tuple(adapter.feature_ids) != self.benchmark.feature_names:
            raise ValueError("adapter must declare all registered feature IDs in order")
        if adapter.lookback != self.benchmark.contract["lookback"]:
            raise ValueError("adapter lookback differs from frozen benchmark")
        if adapter.representation not in ("sequence", "flattened"):
            raise ValueError("adapter representation must be sequence or flattened")
        if (
            not adapter.model_version
            or not isinstance(adapter.training_configuration, dict)
            or not adapter.update_policy
        ):
            raise ValueError(
                "adapter must declare version, training configuration, and update policy"
            )
        self._adapters[name] = adapter

    def evaluate(self, name: str, horizon: int) -> tuple[pd.DataFrame, dict]:
        adapter = self._adapters[name]
        train_ids, train_x, train_y = self.benchmark.batch(horizon, "train")
        val_ids, val_x, val_y = self.benchmark.batch(horizon, "validation")
        test_ids, test_x, test_y = self.benchmark.batch(horizon, "evaluation")
        # Revalidate declarations, because an adapter might have been modified after registration.
        if (
            tuple(adapter.feature_ids) != self.benchmark.feature_names
            or adapter.lookback != self.benchmark.contract["lookback"]
            or adapter.representation not in ("sequence", "flattened")
        ):
            raise ValueError("adapter input declaration changed after registration")

        def prepare(x):
            if x.shape[1:] != (8, 117):
                raise ValueError("invalid benchmark input shape")
            return x if adapter.representation == "sequence" else x.reshape(len(x), -1)

        adapter.fit(prepare(train_x), train_y, prepare(val_x), val_y)
        predicted_ids, prediction = adapter.predict(prepare(test_x), test_ids.copy())
        frame = pd.DataFrame(
            {"sample_id": predicted_ids, "actual": test_y, "prediction": prediction}
        )
        validate_predictions(test_ids, test_y, frame)
        assert_contract_unchanged(self.benchmark.contract)
        score = forecasting_metrics(test_y, frame.prediction.to_numpy())
        return frame, {
            "mode": "CONTROLLED_ARCHITECTURE",
            "model": name,
            "horizon": horizon,
            "benchmark_version": self.benchmark.contract["protocol_version"],
            "registry_sha256": self.benchmark.contract["feature_registry"]["sha256"],
            "feature_count": 117,
            "lookback": 8,
            "train_count": len(train_ids),
            "validation_count": len(val_ids),
            "evaluation_count": len(test_ids),
            "rmse": score["return_rmse"],
            "mae": score["return_mae"],
            "model_version": adapter.model_version,
            "parameter_count": adapter.parameter_count,
            "training_configuration": adapter.training_configuration,
            "seed": adapter.seed,
            "update_policy": adapter.update_policy,
        }

    def save_result(self, name: str, horizon: int, output: Path) -> dict:
        if output.exists():
            raise ValueError("output directory already exists")
        frame, metadata = self.evaluate(name, horizon)
        output.mkdir(parents=True, exist_ok=False)
        frame.to_csv(output / "predictions.csv", index=False, float_format="%.17g")
        metadata["prediction_artifact_sha256"] = sha256_file(output / "predictions.csv")
        metadata["contract_sha256"] = self.benchmark.contract_sha256
        (output / "result.json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n"
        )
        return metadata
