# Optuna tuning of Gold forecasting models

This exploratory run replaces the earlier fixed-grid search with Optuna 5.0.0 for all twelve trainable return-forecasting models in the comparison. The zero-return reference has no tunable parameters. Each model/horizon study used five trials, a seeded TPE sampler (1729), and validation RMSE. The single validation block, eight-observation windows, 117 registered features, chronological partitions and per-horizon evaluation sample IDs are fixed by the `gold-117-controlled-v1` contract. All studies finished before evaluation labels were accessed.

| Model | h=1 RMSE | h=5 RMSE | h=20 RMSE |
|---|---:|---:|---:|
| Zero-return reference | 0.015029 | 0.031863 | 0.063169 |
| Ridge | 0.025262 | 0.053173 | 0.076177 |
| Online RLS | 0.017341 | 0.036382 | 0.072886 |
| Linear delta | 0.014974 | 0.031664 | 0.061384 |
| Kernel delta | 0.015010 | 0.031726 | 0.061793 |
| Neural DeltaNet-2 | 0.016078 | 0.033851 | 0.066657 |
| Nadaraya–Watson | 0.015137 | 0.032277 | 0.061795 |
| AutoGluon LightGBM | 0.015008 | 0.031635 | 0.063451 |
| Kernel + DeltaNet-2 | 0.016226 | 0.033225 | 0.061390 |
| Linear + DeltaNet-2 | 0.025605 | 0.060798 | 0.117340 |
| HMM only | 0.015007 | 0.031705 | 0.062649 |
| HMM + linear delta | 0.014985 | 0.031627 | 0.060059 |
| HMM + neural DeltaNet-2 | 0.017373 | 0.039259 | 0.066123 |

The HMM + linear-delta model has the lowest observed RMSE at h=5 and h=20; linear delta is lowest at h=1. These are descriptive comparisons on a previously inspected holdout, not evidence of significance or live trading performance. Online RLS and delta variants use earlier evaluation labels once they mature; other models remain fixed. Thus the updating regimes and computational budgets differ.

## Search details and limitations

Ridge and RLS search their regularization/initial precision. Linear and HMM-delta search learning rate and weight decay; kernel-delta additionally searches random-feature count and bandwidth. Nadaraya–Watson searches bandwidth; AutoGluon LightGBM searches leaf count and learning rate with a 12-second limit per trial. Plain and HMM DeltaNet-2 search hidden/memory width and learning rate; kernel DeltaNet-2 searches dimensions, random-feature count and bandwidth, while linear DeltaNet-2 searches dimensions. The latter two existing trainers retain their fixed 0.0003 learning rate. Neural models train for at most five epochs and select the epoch using validation loss. The HMM-only study tries two or three states; HMM-based hybrids retain two states. All HMMs are fit to training features and must meet the convergence tolerance.

There were 180 attempted trials: 177 complete and three pruned because three-state HMM likelihoods did not converge. Each model and horizon retained at least one completed trial. The HMM-only selection therefore remains two states at all horizons. Five trials per study is a small search, not a claim that the optimum was found. Optuna's validation reuse, previous examination of the holdout, one seed, time-limited AutoGluon fitting, and unverified source timing all limit the findings. No statistically significant improvement is claimed.

[Enriched results](gold_optuna_results_enriched.csv) add model parameter counts where meaningful and the selected neural epochs to the per-model metrics. Nadaraya–Watson and tree models do not have a directly comparable fixed parameter count. The [Optuna run](../../../reports/figures/2026-11-20_gold_optuna_all/) contains all trial parameters, states, validation RMSEs, failures, predictions, selected settings and hashes. The benchmark verifier checked all 36 model/horizon predictions, and an independent selection check confirmed that each chosen trial has the minimum recorded validation RMSE. A deterministic CPU refit produced [selected neural checkpoints and epoch histories](../../../reports/figures/2026-11-20_gold_optuna_neural_checkpoints/); all twelve neural model/horizon forecasts reproduced the original predictions. AutoGluon trial artifacts are retained in the Optuna run.

Reproduce with a new output directory:

```sh
MPLCONFIGDIR=/private/tmp/quant_mpl python -m quant.models.gold_optuna \
  --output reports/figures/<new-run-directory> --trials 5 --epochs 5
```
