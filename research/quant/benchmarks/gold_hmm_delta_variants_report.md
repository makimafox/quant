# HMM with four neural delta-rule variants

The new models combine a two-state Gaussian HMM with each of Delta Rule, Gated DeltaNet (GDN), and Kimi Delta Attention (KDA). Each neural model receives the original 117 features together with probabilities computed by forward-filtering the training-fitted HMM at every sequence position. No position can use a later observation from its input window. The separate HMM + GDN-2 model was already evaluated in the earlier Optuna run. These neural reference mixers are forecasting adaptations, not the complete official pretrained models.

All models use the `gold-117-controlled-v1` feature windows, horizons, train/validation/evaluation partitions and sample IDs. For each new model and horizon, Optuna used five trials (seed 1729) to select a hidden dimension of 16 or 32 and learning rate between 0.0002 and 0.001. Each trial selected its best of five epochs using validation RMSE. The two-state HMM was fixed after fitting on training windows and its likelihood met the numerical convergence tolerance. Neural weights were fixed during evaluation.

| Model | h=1 RMSE | h=5 RMSE | h=20 RMSE |
|---|---:|---:|---:|
| HMM + neural Delta Rule | 0.017173 | 0.036605 | 0.093466 |
| HMM + GDN | 0.017083 | 0.036990 | 0.094333 |
| HMM + KDA | 0.017502 | 0.039902 | 0.095221 |
| HMM + GDN-2 | 0.017373 | 0.039259 | 0.066123 |
| HMM only | 0.015007 | 0.031705 | 0.062649 |
| Zero-return reference | 0.015029 | 0.031863 | 0.063169 |

The HMM + GDN-2 row is from the earlier [Optuna run](../../../reports/figures/2026-11-20_gold_optuna_all/) with the same benchmark, five trials and five epochs. HMM-only is from the [standalone HMM experiment](gold_hmm_only_report.md). HMM-only had lower RMSE than all four neural combinations at all horizons. The results are exploratory, from a single seed and previously inspected holdout; no statistically significant difference or validated market regime is claimed. The HMM assumes diagonal-Gaussian emissions and treats overlapping windows as separate training sequences. Source-availability timestamps remain unverified.

The [new run directory](../../../reports/figures/2026-11-20_gold_hmm_delta_variants/) contains Optuna trials, validation loss traces, HMM parameters, neural checkpoints, predictions, scores, and source/artifact hashes. The benchmark verifier checked sample IDs, targets, dates and metrics; all nine neural/HMM checkpoint pairs reproduced their predictions and their selected settings were checked against minimum validation RMSE. Twenty-five focused tests passed, including forward-filter causality, streaming equivalence, and gradient checks.

Reproduce with a new output directory:

```sh
MPLCONFIGDIR=/private/tmp/quant_mpl python -m quant.models.hmm_delta_variants_experiment \
  --output reports/figures/<new-run-directory> --trials 5 --epochs 5
```
