"""Rebuild and verify selected Optuna neural checkpoints without retuning."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from quant.models.gold_benchmark_data import (
    assert_contract_unchanged,
    load_benchmark,
    sha256_file,
)
from quant.models.gold_benchmark_verify import verify_run
from quant.models.state_space.gold_hmm import HMMReturnForecaster
from quant.models.gold_optuna import MODELS
from quant.models.state_space.hmm_deltanet2 import filtered_regime_paths
from quant.models.hmm_deltanet2_experiment import fit_candidate as fit_hmm_neural
from quant.models.kernel_deltanet2_experiment import fit_candidate as fit_kernel_neural
from quant.models.linear_deltanet2_experiment import fit_candidate as fit_linear_neural
from quant.models.tune_gold_delta import fit_neural

NAMES = ("neural_deltanet2", "kernel_deltanet2", "linear_deltanet2", "hmm_deltanet2")


def run(source: Path, output: Path):
    if output.exists():
        raise ValueError("output directory must be new")
    verify_run(source, MODELS)
    b = load_benchmark()
    results = pd.read_csv(source / "results.csv")
    original = pd.read_csv(source / "predictions.csv")
    run_manifest = json.loads((source / "manifest.json").read_text())
    epochs = run_manifest["neural_epochs"]
    device = "cpu"
    checkpoints = {}
    metadata = []
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for h in (1, 5, 20):
            _, tx, ty = b.batch(h, "train")
            _, vx, vy = b.batch(h, "validation")
            ids, x, _ = b.batch(h, "evaluation")
            hmm = None
            for name in NAMES:
                rows = results[(results.model == name) & (results.horizon == h)]
                if len(rows) != 1:
                    raise ValueError(f"missing selected Optuna result: {name} h{h}")
                config = json.loads(rows.iloc[0].training_configuration)
                if name == "neural_deltanet2":
                    model, scale, epoch, history = fit_neural(
                        tx, ty, vx, vy, config, epochs=epochs, device=device
                    )

                    def predict():
                        return model(torch.tensor(x, dtype=torch.float32))[0][:, -1]
                elif name == "kernel_deltanet2":
                    cfg = {
                        k: config[k]
                        for k in (
                            "rff_features",
                            "bandwidth",
                            "hidden_dim",
                            "key_dim",
                            "value_dim",
                        )
                    }
                    model, scale, epoch, history = fit_kernel_neural(
                        tx, ty, vx, vy, cfg, epochs, device
                    )

                    def predict():
                        return model(torch.tensor(x, dtype=torch.float32))[0][:, -1]
                elif name == "linear_deltanet2":
                    cfg = {k: config[k] for k in ("hidden_dim", "key_dim", "value_dim")}
                    model, scale, epoch, history = fit_linear_neural(
                        tx, ty, vx, vy, cfg, epochs, device
                    )

                    def predict():
                        return model(torch.tensor(x, dtype=torch.float32))
                else:
                    if hmm is None:
                        hmm = HMMReturnForecaster(n_states=2).fit(tx, ty)
                    tp, vp, ep = (filtered_regime_paths(hmm, z) for z in (tx, vx, x))
                    model, scale, epoch, history = fit_hmm_neural(
                        tx, tp, ty, vx, vp, vy, config, epochs, device
                    )

                    def predict():
                        return model(
                            torch.tensor(x, dtype=torch.float32),
                            torch.tensor(ep, dtype=torch.float32),
                        )[0][:, -1]

                model.eval()
                with torch.inference_mode():
                    reconstructed = predict().cpu().numpy() * scale
                expected = original[(original.model == name) & (original.horizon == h)]
                np.testing.assert_array_equal(expected.sample_id.to_numpy(), ids)
                np.testing.assert_allclose(
                    reconstructed, expected.prediction.to_numpy(), rtol=1e-7, atol=1e-10
                )
                checkpoints[(h, name)] = {
                    "state_dict": model.state_dict(),
                    "target_scale": scale,
                    "configuration": config,
                    "selected_epoch": epoch,
                }
                metadata.append(
                    {
                        "horizon": h,
                        "model": name,
                        "selected_epoch": epoch,
                        "validation_loss_scaled": history,
                        "predictions_reproduced": len(ids),
                    }
                )
            checkpoints[(h, "hmm")] = {
                "startprob": hmm.hmm.startprob_,
                "transmat": hmm.hmm.transmat_,
                "means": hmm.hmm.means_,
                "covars": hmm.hmm._covars_,
            }
    assert_contract_unchanged(b.contract)
    output.mkdir(parents=True, exist_ok=False)
    for (h, name), state in checkpoints.items():
        if name == "hmm":
            np.savez_compressed(output / f"hmm_h{h}.npz", **state)
        else:
            torch.save(state, output / f"{name}_h{h}.pt")
    manifest = {
        "contract_sha256": b.contract_sha256,
        "source_predictions_sha256": sha256_file(source / "predictions.csv"),
        "source_results_sha256": sha256_file(source / "results.csv"),
        "source_run_manifest_sha256": sha256_file(source / "manifest.json"),
        "method": "deterministic CPU refit on same train and validation; reproduce original predictions before writing",
        "selected_epochs": metadata,
        "artifacts": {p.name: sha256_file(p) for p in output.iterdir() if p.is_file()},
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    )
    return metadata


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(run(a.source, a.output), indent=2))


if __name__ == "__main__":
    main()
