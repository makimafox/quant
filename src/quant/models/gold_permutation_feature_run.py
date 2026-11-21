"""Retrain all Gold models after training-only permutation feature selection."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from torch import nn

from quant.models.gold_attention_classical_optuna import MODELS as ATTENTION_HYBRIDS
from quant.models.gold_attention_classical_optuna import fit as fit_attention_hybrid
from quant.models.gold_benchmark_data import (
    assert_contract_unchanged, load_benchmark, sha256_file, validate_predictions,
)
from quant.models.gold_full_attention_optuna import MODELS as ATTENTION_MODELS
from quant.models.gold_full_attention_optuna import fit as fit_attention
from quant.models.gold_optuna_early import (
    CLASSICAL, HMM_NEURAL, MODELS as EARLY_MODELS, SEED, fit_model as fit_classical,
    make_neural, neural_fit, runtime_versions,
)
from quant.models.gold_hmm import HMMReturnForecaster
from quant.models.hmm_delta import regime_delta_forecast
from quant.models.hmm_deltanet2 import filtered_regime_paths
from quant.models.metrics import forecasting_metrics

EARLY_RUN = Path("reports/figures/gold_optuna_early_v1")
ATTENTION_RUN = Path("reports/figures/gold_full_attention_delta_v1")
HYBRID_RUN = Path("reports/figures/gold_attention_kernel_linear_hmm_v1")
ALL_MODELS = tuple(EARLY_MODELS) + tuple(ATTENTION_MODELS) + tuple(ATTENTION_HYBRIDS)
ONLINE_MODELS = {"online_rls", "linear_delta", "kernel_delta", "hmm_delta"}
SOURCE_FILES = tuple(Path(p) for p in (
    "src/quant/models/gold_permutation_feature_run.py",
    "src/quant/models/gold_optuna.py",
    "src/quant/models/gold_optuna_early.py",
    "src/quant/models/gold_full_attention_optuna.py",
    "src/quant/models/gold_attention_classical_optuna.py",
    "src/quant/models/full_attention_delta.py",
    "src/quant/models/attention_classical_delta.py",
    "src/quant/models/gold_benchmark_data.py",
    "src/quant/models/hmm_deltanet2.py",
    "src/quant/models/metrics.py",
))


def permutation_ranking(train, names, *, horizon, selected_count=30, repeats=5):
    """Rank features by grouped window permutation on a chronological train-only split."""
    ids, x, y = train
    if len(x) < 10 or not 1 <= selected_count <= len(names):
        raise ValueError("training partition is too small or selected_count is invalid")
    split = max(2, min(len(x) - 2, int(len(x) * .8)))
    # Purge selector-fit labels whose forward targets overlap the ranking period.
    fit_end = max(2, split - horizon)
    fit_x, fit_y = x[:fit_end], y[:fit_end]
    inner_x, inner_y = x[split:], y[split:]
    fit_flat = fit_x.reshape(len(fit_x), -1)
    inner_flat = inner_x.reshape(len(inner_x), -1)
    selector = Ridge(alpha=100.0).fit(fit_flat, fit_y)
    baseline = float(np.sqrt(np.mean((selector.predict(inner_flat) - inner_y) ** 2)))
    rng = np.random.default_rng(SEED)
    importance = np.empty((len(names), repeats), dtype=float)
    for feature in range(len(names)):
        columns = np.arange(x.shape[1]) * x.shape[2] + feature
        for repeat in range(repeats):
            order = rng.permutation(len(inner_x))
            perturbed = inner_flat.copy()
            perturbed[:, columns] = inner_flat[order][:, columns]
            score = np.sqrt(np.mean((selector.predict(perturbed) - inner_y) ** 2))
            importance[feature, repeat] = score - baseline
    table = pd.DataFrame({"feature_id": list(names), "permutation_rmse_increase": importance.mean(axis=1),
        "permutation_std": importance.std(axis=1, ddof=1) if repeats > 1 else np.zeros(len(names))})
    table = table.sort_values(["permutation_rmse_increase", "feature_id"], ascending=[False, True]).reset_index(drop=True)
    table.insert(0, "rank", np.arange(1, len(table) + 1))
    chosen = table.head(selected_count).feature_id.tolist()
    selected = set(chosen)
    mask = np.asarray([name in selected for name in names], dtype=bool)
    table["selected"] = table.feature_id.isin(chosen)
    return table, chosen, mask, {"selector": "Ridge(alpha=100)", "train_rows": int(fit_end),
        "purged_rows": int(split - fit_end),
        "ranking_rows": int(len(inner_x)), "ranking_baseline_rmse": baseline,
        "permutation_repeats": repeats, "selected_count": selected_count,
        "selection_policy": "top-k per horizon; common set for all models"}


def apply_mask(batch, mask):
    ids, x, y = batch
    # Zero is the training-fitted standardized mean, so excluded features carry no signal.
    x_selected = np.array(x, copy=True)
    x_selected[:, :, ~mask] = 0.0
    return ids, x_selected, y


def get_trial(run, name, horizon):
    storage = f"sqlite:///{(run / 'optuna.sqlite3').resolve()}"
    return optuna.load_study(study_name=f"{name}_h{horizon}", storage=storage).best_trial


def parameters_for(name, horizon):
    if name in EARLY_MODELS:
        return get_trial(EARLY_RUN, name, horizon)
    if name in ATTENTION_MODELS:
        return get_trial(ATTENTION_RUN, name, horizon)
    return get_trial(HYBRID_RUN, name, horizon)


def selected_hmm(horizon, states, train, mask, cache):
    key = ("permutation_selected", horizon, states)
    if key not in cache:
        compact = train[1][:, :, mask]
        candidates = []
        for seed in range(SEED, SEED + 10):
            model = HMMReturnForecaster(n_states=states, seed=seed).fit(compact, train[2])
            trace = list(model.hmm.monitor_.history)
            if len(trace) >= 2 and abs(trace[-1] - trace[-2]) < model.hmm.tol:
                candidates.append((trace[-1], model, seed))
                break
        if not candidates:
            raise ValueError(f"selected-feature HMM failed convergence for h={horizon}, states={states}")
        _, model, seed = max(candidates, key=lambda row: row[0])
        model.selected_initialization_seed_ = seed
        cache[key] = model
    return cache[key]


def fit_selected_hmm_delta(name, params, horizon, train, valid, evaluation, mask, cache):
    states = params.get("states", 2)
    hmm = selected_hmm(horizon, states, train, mask, cache)
    tx, vx = train[1][:, :, mask], valid[1][:, :, mask]
    train_prob = hmm.state_probabilities(tx)
    if name == "hmm":
        return lambda batch: hmm.predict(batch[1][:, :, mask]), None, None, None
    def predict(batch):
        ids, x, y = batch
        x = x[:, :, mask]
        probs = hmm.state_probabilities(x)
        return regime_delta_forecast(tx.reshape(len(tx), -1), train[2], train_prob,
            x.reshape(len(x), -1), y, probs, ids, horizon,
            learning_rate=params["learning_rate"], l2=params["l2"])[0]
    return predict, None, None, None


def fit_hmm_neural_selected(name, params, horizon, train, valid, mask, cache,
                            *, epochs, patience, device):
    hmm = selected_hmm(horizon, 2, train, mask, cache)
    train_x, valid_x = train[1], valid[1]
    train_prob = torch.as_tensor(filtered_regime_paths(hmm, train_x[:, :, mask]), dtype=torch.float32, device=device)
    valid_prob = torch.as_tensor(filtered_regime_paths(hmm, valid_x[:, :, mask]), dtype=torch.float32, device=device)
    torch.manual_seed(SEED)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(SEED)
    model = make_neural(name, params).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=params["learning_rate"])
    scale = float(np.std(train[2])) or 1.0
    as_tensor = lambda v: torch.tensor(np.array(v, copy=True), dtype=torch.float32, device=device)
    x, y, vx, vy = as_tensor(train_x), as_tensor(train[2] / scale), as_tensor(valid_x), as_tensor(valid[2] / scale)
    generator = torch.Generator().manual_seed(SEED)
    best_score, best_epoch, stale, best_state = float("inf"), 0, 0, None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        for indices in torch.randperm(len(x), generator=generator).split(64):
            indices = indices.to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(x[indices], train_prob[indices])
            prediction = output[0][:, -1] if isinstance(output, tuple) else output[:, -1]
            loss = nn.functional.mse_loss(prediction, y[indices])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            output = model(vx, valid_prob)
            prediction = output[0][:, -1] if isinstance(output, tuple) else output[:, -1]
            score = float(torch.sqrt(nn.functional.mse_loss(prediction, vy))) * scale
        history.append(score)
        if score < best_score:
            best_score, best_epoch, stale = score, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if stale >= patience:
            break
    if best_state is None:
        raise ValueError("HMM neural fit did not produce a finite checkpoint")
    model.load_state_dict(best_state)
    return model, scale, best_epoch, history


def fit_one(name, params, horizon, train, valid, mask, cache, output, *, epochs, patience, device):
    if name in ("hmm", "hmm_delta"):
        return fit_selected_hmm_delta(name, params, horizon, train, valid, None, mask, cache)
    if name in CLASSICAL:
        predictor = fit_classical(name, params, horizon, train, valid, cache, output,
                                  700000 + horizon, epochs, device)
        return predictor, None, None, None
    if name in EARLY_MODELS:
        if name in HMM_NEURAL:
            return fit_hmm_neural_selected(name, params, horizon, train, valid, mask, cache,
                                           epochs=epochs, patience=patience, device=device)
        model, scale, epoch, history = neural_fit(name, params, horizon, train, valid, cache,
            epochs=epochs, patience=patience, trial=None, device=device)
        return model, scale, epoch, history
    if name in ATTENTION_MODELS:
        model, scale, epoch, history = fit_attention(name, params, train, valid,
            epochs=epochs, patience=patience, device=device)
        return model, scale, epoch, history
    mode = name.split("_")[1]
    if mode == "hmm":
        hmm = selected_hmm(horizon, 2, train, mask, cache)
        train_regimes = filtered_regime_paths(hmm, train[1][:, :, mask])
        valid_regimes = filtered_regime_paths(hmm, valid[1][:, :, mask])
    else:
        train_regimes = valid_regimes = None
    model, scale, epoch, history = fit_attention_hybrid(name, params, train, valid,
        train_regimes, valid_regimes, epochs=epochs, patience=patience, device=device)
    return model, scale, epoch, history


def predict_one(name, fitted, horizon, train, valid, evaluation, mask, cache, device):
    model, scale, _, _ = fitted
    if name in ("hmm", "hmm_delta") or name in CLASSICAL:
        return model(evaluation)
    x = torch.tensor(np.array(evaluation[1], copy=True), dtype=torch.float32, device=device)
    model.eval()
    with torch.inference_mode():
        if name in EARLY_MODELS:
            if name in HMM_NEURAL:
                hmm = selected_hmm(horizon, 2, train, mask, cache)
                regimes = torch.tensor(filtered_regime_paths(hmm, evaluation[1][:, :, mask]),
                                       dtype=torch.float32, device=device)
                result = model(x, regimes)
            else:
                result = model(x)
            values = result[0][:, -1] if isinstance(result, tuple) else result
            return values.cpu().numpy() * scale
        if name in ATTENTION_MODELS:
            result = model(x)
            values = result[0][:, -1] if isinstance(result, tuple) else result
            return values.cpu().numpy() * scale
        mode = name.split("_")[1]
        regimes = None
        if mode == "hmm":
            hmm = selected_hmm(horizon, 2, train, mask, cache)
            regimes = torch.tensor(filtered_regime_paths(hmm, evaluation[1][:, :, mask]),
                                    dtype=torch.float32, device=device)
        return model(x, regimes)[0].cpu().numpy() * scale


def run(output: Path, *, selected_count=30, repeats=5, epochs=50, patience=5, device="cpu"):
    if output.exists():
        raise ValueError("output exists; use a new directory for this feature-selection run")
    for run_dir in (EARLY_RUN, ATTENTION_RUN, HYBRID_RUN):
        if not (run_dir / "manifest.json").is_file():
            raise ValueError(f"required tuned source run is missing or unevaluated: {run_dir}")
    benchmark = load_benchmark()
    assert_contract_unchanged(benchmark.contract)
    output.mkdir(parents=True)
    settings = {"protocol": "gold-train-only-permutation-topk-v1",
        "benchmark_sha256": benchmark.contract_sha256, "models": list(ALL_MODELS),
        "horizons": [1, 5, 20], "feature_count_registered": len(benchmark.feature_names),
        "selected_count_per_horizon": selected_count, "permutation_repeats": repeats,
        "selector": "Ridge(alpha=100) fit on first 80% of train; feature-block permutations on last 20%",
        "tuning_policy": "reuse each model's completed full-feature Optuna best trial; refit on selected features",
        "epochs": epochs, "patience": patience, "seed": SEED, "device": device,
        "runtime": runtime_versions(), "source_sha256": {str(p): sha256_file(p) for p in SOURCE_FILES},
        "source_run_manifests": {str(p): sha256_file(p / "manifest.json") for p in
            (EARLY_RUN, ATTENTION_RUN, HYBRID_RUN)}}
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    masks, selected_names, rank_info = {}, {}, {}
    for horizon in settings["horizons"]:
        table, chosen, mask, info = permutation_ranking(
            benchmark.batch(horizon, "train"), benchmark.feature_names,
            horizon=horizon, selected_count=selected_count, repeats=repeats)
        table.to_csv(output / f"permutation_importance_h{horizon}.csv", index=False, float_format="%.12g")
        masks[horizon], selected_names[horizon], rank_info[horizon] = mask, chosen, info
    (output / "selected_features.json").write_text(json.dumps({
        str(h): {"feature_ids": selected_names[h], **rank_info[h]} for h in settings["horizons"]}, indent=2) + "\n")

    predictions, records, trials = [], [], []
    torch.set_num_threads(1)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cache = {"feature_names": benchmark.feature_names}
    fitted_by_horizon = {}
    with threadpool_limits(limits=1):
        for horizon in settings["horizons"]:
            mask = masks[horizon]
            train = apply_mask(benchmark.batch(horizon, "train"), mask)
            valid = apply_mask(benchmark.batch(horizon, "validation"), mask)
            evaluation = apply_mask(benchmark.batch(horizon, "evaluation"), mask)
            fitted_by_horizon[horizon] = {}
            for name in ALL_MODELS:
                best = parameters_for(name, horizon)
                model, scale, epoch, history = fit_one(name, best.params, horizon, train, valid,
                    mask, cache, output, epochs=epochs, patience=patience, device=device)
                forecast = predict_one(name, (model, scale, epoch, history), horizon,
                    train, valid, evaluation, mask, cache, device)
                validate_predictions(evaluation[0], evaluation[2], pd.DataFrame({
                    "sample_id": evaluation[0], "actual": evaluation[2], "prediction": forecast}))
                prediction = pd.DataFrame({"model": name, "horizon": horizon,
                    "sample_id": evaluation[0], "actual": evaluation[2], "prediction": forecast,
                    "observation_date": benchmark.dates[evaluation[0]]})
                predictions.append(prediction)
                metrics = forecasting_metrics(evaluation[2], forecast)
                validation_rmse = (min(history) if history else None)
                records.append({"model": name, "model_version": settings["protocol"],
                    "benchmark_version": benchmark.contract["protocol_version"],
                    "registry_sha256": benchmark.contract["feature_registry"]["sha256"],
                    "feature_count_registered": len(benchmark.feature_names),
                    "selected_feature_count": int(mask.sum()),
                    "selected_feature_ids": json.dumps(selected_names[horizon]),
                    "lookback": 8, "horizon": horizon,
                    "train_count": len(train[0]), "validation_count": len(valid[0]),
                    "evaluation_count": len(evaluation[0]), "rmse": metrics["return_rmse"],
                    "mae": metrics["return_mae"], "validation_rmse_after_selection": validation_rmse,
                    "source_tuned_trial": best.number, "selected_epoch": epoch,
                    "configuration_reused": json.dumps(best.params, sort_keys=True),
                    "update_policy": "online_matured_labels" if name in ONLINE_MODELS else "offline_fixed"})
                if name not in CLASSICAL:
                    torch.save({"state_dict": model.state_dict(), "target_scale": scale,
                        "configuration": best.params, "selected_epoch": epoch,
                        "selected_feature_ids": selected_names[horizon]},
                        output / f"{name}_h{horizon}.pt")
                trials.append({"model": name, "horizon": horizon, "source_trial": best.number,
                    "source_validation_rmse_full_features": best.value,
                    "selected_feature_count": int(mask.sum()), "validation_rmse_after_selection": validation_rmse,
                    "selected_epoch": epoch})

    result_table = pd.DataFrame(records)
    prediction_table = pd.concat(predictions, ignore_index=True)
    prediction_table.to_csv(output / "predictions.csv", index=False, float_format="%.17g")
    prediction_hash = sha256_file(output / "predictions.csv")
    result_table["prediction_artifact_sha256"] = prediction_hash
    result_table.to_csv(output / "results.csv", index=False, float_format="%.17g")
    pd.DataFrame(trials).to_csv(output / "source_trials.csv", index=False, float_format="%.17g")
    assert_contract_unchanged(benchmark.contract)
    manifest = {"mode": "CONTROLLED_ARCHITECTURE", "status": "EXPLORATORY_UNVERIFIED_TIMING",
        "contract_sha256": benchmark.contract_sha256,
        "registry_sha256": benchmark.contract["feature_registry"]["sha256"], "settings": settings,
        "artifacts": {p.relative_to(output).as_posix(): sha256_file(p)
            for p in sorted(output.rglob("*")) if p.is_file()
            and p.name not in ("manifest.json", "optuna.sqlite3")
            and not p.name.startswith("optuna.sqlite3-")}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selected-count", type=int, default=30)
    parser.add_argument("--permutation-repeats", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(json.dumps(run(args.output, selected_count=args.selected_count,
        repeats=args.permutation_repeats, epochs=args.epochs, patience=args.patience,
        device=args.device), indent=2))


if __name__ == "__main__":
    main()
