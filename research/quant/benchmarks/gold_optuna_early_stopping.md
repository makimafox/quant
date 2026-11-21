# Resumable Optuna search with early stopping

`quant.models.gold_optuna_early` searches the 24 trainable models in the existing Gold benchmark. The zero-return reference has no tunable settings. Defaults are **30 attempted trials per model and horizon**, a **50-epoch maximum**, and neural early-stopping patience of **5 epochs**. Neural training keeps the checkpoint with the lowest validation RMSE. Each epoch reports its validation RMSE to Optuna; a median pruner may stop a weak trial after five completed startup trials and five warmup epochs, with at least two prior trial scores at that step. The pruner's thresholds and the early-stopping patience can be changed via command-line flags.

Neural models use early stopping and can be pruned. Non-iterative Ridge, RLS, delta and Nadaraya–Watson candidates do not have neural epochs or report intermediate values to the pruner. HMM fitting retains its own convergence requirement; AutoGluon retains its own fit behavior and a 12-second per-trial limit. Failed HMM fits are recorded as failed trials, not presented as converged candidates. Pruned or failed trials count toward the requested number of attempts. At least one successful trial is required per study before evaluation.

The frozen `gold-117-controlled-v1` dataset, feature order, preprocessing, windows and sample IDs do not change. Search uses training and validation data only. `--evaluate` is a separate explicit step: it checks that every requested study has reached its attempt target and has a successful trial, rebuilds or reloads the chosen model, verifies its validation score, and only then opens the evaluation partition. It records predictions, metrics, neural checkpoints, trial data and hashes. The benchmark verifier can check these outputs. Online models update only after labels mature; neural models remain fixed during evaluation.

## Full search

```sh
MPLCONFIGDIR=/private/tmp/quant_mpl python -m quant.models.gold_optuna_early \
  --output reports/figures/gold_optuna_early_v1 --trials 30 --epochs 50 --patience 5

MPLCONFIGDIR=/private/tmp/quant_mpl python -m quant.models.gold_optuna_early \
  --output reports/figures/gold_optuna_early_v1 --evaluate

MPLCONFIGDIR=/private/tmp/quant_mpl python -m quant.models.gold_benchmark_verify \
  reports/figures/gold_optuna_early_v1 --model-set early
```

The full configuration has 24 models × 3 horizons × 30 attempted trials, so it can take substantial time and storage, particularly for AutoGluon. Use `--models` and `--horizons` to run a subset. Use `--device cuda` only if the installed PyTorch build supports it.

Studies are persisted to SQLite after each trial. Resume an unfinished search using `--resume` and the same model, horizon, epoch, patience, pruning and device settings; `--trials` may stay the same or increase. Source hashes, relevant package versions and the benchmark hash must match. A heartbeat marks stale interrupted trials after its grace period; an actually running or not-yet-stale trial blocks resume. Optuna's heartbeat support is experimental. The sampler is reseeded using the existing trial count when resuming, so an interrupted-and-resumed search need not propose the identical sequence as an uninterrupted one. Once evaluated, a run is frozen; start a new output directory for a new search.

## Verification status

The full 30-trial, three-horizon search **has not been run**. A real-data h=1 smoke search covered all 24 trainable models with two trials and up to eight epochs; 24 selected forecasts passed sample, target, metric and hash checks. In that smoke run, 28 neural trials stopped on patience and one non-convergent HMM trial failed. A separate real-data study was resumed from one to four attempts; it demonstrated patience stopping and median pruning and its selected prediction passed the benchmark verifier. A final three-model smoke run checked search, resume, evaluation, saved neural/HMM checkpoints, and AutoGluon artifact hashes. These short runs are engineering checks, not model rankings.

This machinery does not make the existing holdout untouched. More trials can overfit the validation block; a stronger research evaluation needs chronological inner folds and a genuinely new untouched assessment period. Results remain exploratory while source timing is unverified.
