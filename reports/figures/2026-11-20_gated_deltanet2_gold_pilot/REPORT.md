# Gold Gated DeltaNet-2 pilot

## Executive summary

**Classification: INCONCLUSIVE.** A single-seed, five-epoch exploratory pilot ran on the existing Gold dataset. Its neural model had higher RMSE than zero-return persistence at all three horizons. This observation does not establish that the architecture generally underperforms: no multi-seed study, hyperparameter ablation, dependence-aware uncertainty, or independent audit was completed, and source timing is unverified.

## Architecture and source

The PyTorch mixer implements the single-head recurrent Gated Delta Rule-2 in equations 8–12 and the causal-convolution token mixer in section 3.5 of [Hatamizadeh, Choi and Kautz, *Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention*](https://arxiv.org/abs/2605.22791). It uses independent key-side erase and value-side write gates, key-channel decay, normalized queries and keys, a gated RMS-normalized output and a scalar regression head. It is a small task-specific adaptation, not the authors' full language model or fused implementation. Its recurrence was checked against the paper equation but has not been cross-validated against the authors' kernel. An ordinary PyTorch loop allows CPU and PyTorch-supported GPU execution; this pilot used CPU.

## Dataset and method

Input: `data/processed/gold-model-dataset-all-features-timeline`, 2,582 canonical observations and 117 features. The canonical loader verifies input hashes and alignment. Forecast targets are `log(close[t+h]/close[t])` for h=1, 5, 20. The outer boundary uses the frozen split. The last 20% of the pre-holdout feature rows is validation. Eight-observation contiguous windows stay within their respective partitions; fit and validation labels must finish strictly before the next boundary. Target overlap within each partition remains; no independence is assumed. All models score the same eligible holdout timestamps for each horizon.

Median imputation and standardization use pre-validation rows only; all-missing training columns use zero. Neural targets are scaled using fit labels. The neural model uses a single 16-wide hidden layer, key/value width 8, Adam at 0.001, gradient clipping at 1, five epochs, seed 1729, and validation loss to select an epoch. Its recurrent state is reset for each input window and it receives no evaluation labels. Ridge is frozen after fit. Online RLS, normalized linear delta, and random Fourier kernel-delta update when their labels mature, including during the evaluation block. These differences in input history and update regime mean this is not a strictly matched adaptation comparison. The neural model's prior seven feature observations are unavailable to the single-row baselines.

| Horizon | Fit windows | Validation windows | Evaluation windows |
|---:|---:|---:|---:|
| 1 | 1643 | 405 | 509 |
| 5 | 1639 | 401 | 505 |
| 20 | 1624 | 386 | 490 |

## Model comparison: holdout RMSE

| Model | h=1 | h=5 | h=20 |
|---|---:|---:|---:|
| Zero return | 0.01503 | 0.03186 | 0.06317 |
| Ridge | 0.02294 | 0.04862 | 0.12650 |
| Online RLS | 0.01590 | 0.03796 | 0.10162 |
| Linear delta | 0.01600 | 0.03403 | 0.07912 |
| Kernel delta | 0.01581 | 0.03514 | 0.07338 |
| Gated DeltaNet-2 | 0.01911 | 0.04402 | 0.10914 |

MAE and directional accuracy are in `summary.json`; MSE, correlation, prediction variance, constant-prediction flags, and residual quantiles are in `diagnostics.json`. The comparison, residual, forecast scatter, and training-loss figures are indexed with hashes in `manifest.json`. The historical h=1 numbers from the earlier delta pipeline are not directly comparable because its split and evaluation rows differ.

## Ablation, error analysis, and limitations

No sequence-length, gate, memory-size, kernel bandwidth, regularization, or learning-rate ablations were run. The paper-supported gate scalarization options are implemented but not evaluated. Predicted-versus-realized and residual plots show the distribution for inspection; no claim of statistical significance is made. The holdout has already been examined in earlier work and cannot be considered pristine. Features retain the dataset's unverified source-clock and rights status. Results are exploratory and are not evidence of deployable trading performance.

## Reproduction and next experiment

From the repository root, run `MPLCONFIGDIR=/private/tmp/quant_mpl python -m quant.models.neural_delta_experiment --dataset data/processed/gold-model-dataset-all-features-timeline --output <new-output-directory> --epochs 5`. The saved manifest lists source hashes and runtime versions. The report does not claim an independent audit. Figure generation is captured in `generate_figures.py` and expects this run's directory.

Next, validate the recurrent implementation against the official implementation and design a pre-registered, multi-seed expanding-window study. Select neural and kernel hyperparameters exclusively on chronological validation folds; include paper-supported gate scalarization and sequence/memory dimensions, dependence-aware paired intervals, and a previously untouched final evaluation period.
