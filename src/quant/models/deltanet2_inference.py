"""Reproduce a saved Gated DeltaNet-2 forecast on the frozen Gold benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from quant.models.neural.gated_deltanet2 import GatedDeltaNet2
from quant.models.gold_benchmark_data import (
    assert_contract_unchanged,
    load_benchmark,
    sha256_file,
    validate_predictions,
)
from quant.evaluation.metrics import forecasting_metrics


def predict_checkpoint(
    checkpoint: Path, horizon: int, output: Path, *, device: str = "cpu"
) -> dict:
    """Run a previously trained checkpoint on its frozen evaluation windows."""
    if horizon not in (1, 5, 20):
        raise ValueError("horizon must be one of 1, 5, or 20")
    if output.exists():
        raise ValueError("output directory already exists")
    benchmark = load_benchmark()
    # The run manifest binds each checkpoint to this horizon and contract.
    manifest = json.loads(
        (checkpoint.parent / "manifest.json").read_text(encoding="utf-8")
    )
    if manifest.get("contract_sha256") != benchmark.contract_sha256:
        raise ValueError(
            "checkpoint benchmark contract does not match the frozen contract"
        )
    if checkpoint.name != f"neural_deltanet2_h{horizon}.pt":
        raise ValueError("checkpoint filename does not match requested horizon")
    if manifest.get("artifacts", {}).get(checkpoint.name) != sha256_file(checkpoint):
        raise ValueError("checkpoint hash does not match its run manifest")
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    config = saved["config"]
    model = GatedDeltaNet2(
        117, config["hidden_dim"], config["key_dim"], config["value_dim"]
    ).to(device)
    model.load_state_dict(saved["state_dict"], strict=True)
    scale = float(saved["target_scale"])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("checkpoint target scale must be finite and positive")
    ids, windows, actual = benchmark.batch(horizon, "evaluation")
    model.eval()
    torch.set_num_threads(1)
    with torch.inference_mode():
        predicted, _ = model(torch.tensor(windows, dtype=torch.float32, device=device))
    predicted = predicted[:, -1].cpu().numpy() * scale
    frame = pd.DataFrame({"sample_id": ids, "actual": actual, "prediction": predicted})
    validate_predictions(ids, actual, frame)
    frame.insert(1, "observation_date", benchmark.dates[ids])
    assert_contract_unchanged(benchmark.contract)
    output.mkdir(parents=True, exist_ok=False)
    frame.to_csv(output / "predictions.csv", index=False, float_format="%.17g")
    result = {
        "model": "neural_gated_deltanet2",
        "horizon": horizon,
        "benchmark_version": benchmark.contract["protocol_version"],
        "contract_sha256": benchmark.contract_sha256,
        "checkpoint_sha256": sha256_file(checkpoint),
        "predictions_sha256": sha256_file(output / "predictions.csv"),
        "config": config,
        "device": device,
        "status": "EXPLORATORY_UNVERIFIED_TIMING",
        "metrics": forecasting_metrics(actual, predicted),
    }
    (output / "metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--horizon", type=int, choices=(1, 5, 20), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(
        json.dumps(
            predict_checkpoint(
                args.checkpoint, args.horizon, args.output, device=args.device
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
