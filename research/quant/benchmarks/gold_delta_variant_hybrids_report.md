# Kernel and linear hybrids of neural delta variants

Six forecasting models combine either random Fourier kernel features or a linear forecast branch with each of the three neural memory rules: Delta Rule, Gated DeltaNet (GDN), and Kimi Delta Attention (KDA). Kernel models concatenate their fixed Fourier features with all 117 original standardized features. Linear models add a jointly trained linear forecast over the full flattened window to the neural forecast. The neural memory is a single-head reference adaptation of the relevant recurrence, not the full official pretrained architecture. The linear branch is not the separately studied online linear-delta baseline.

All six use the frozen `gold-117-controlled-v1` input windows, target definitions, splits and evaluation IDs. For each model and horizon, Optuna used five trials (seed 1729) to select hidden dimension (16 or 32); kernel models also selected 64 or 128 Fourier features and a bandwidth from 0.5 to 4. Adam's learning rate remained fixed at 0.0003. Each trial selected its best of five epochs on validation. All models were selected before evaluation and stayed fixed during evaluation.

| Model | h=1 RMSE | h=5 RMSE | h=20 RMSE |
|---|---:|---:|---:|
| Kernel + Delta Rule | 0.015995 | 0.033167 | 0.061456 |
| Kernel + GDN | 0.016106 | 0.033194 | 0.061993 |
| Kernel + KDA | 0.015868 | 0.033290 | 0.061654 |
| Kernel + GDN-2 | 0.016226 | 0.033225 | 0.061390 |
| Linear + Delta Rule | 0.025512 | 0.061010 | 0.118149 |
| Linear + GDN | 0.025513 | 0.054871 | 0.117728 |
| Linear + KDA | 0.025561 | 0.060785 | 0.117239 |
| Linear + GDN-2 | 0.025605 | 0.060798 | 0.117340 |
| Zero-return reference | 0.015029 | 0.031863 | 0.063169 |

The GDN-2 hybrid and zero-return rows come from the earlier [verified Optuna run](../../../reports/figures/2026-11-20_gold_optuna_all/), which used the same benchmark and five-trial, five-epoch budgets; its GDN-2 hybrid implementations and initialization differ from the newly added models. These results are a small single-seed study of a previously inspected holdout with unverified source timing. Differences do not establish statistical significance, and selected architectures can have different parameter counts. Kernel + KDA has the lowest observed RMSE at h=1 among the hybrid rows, kernel + Delta Rule at h=5, and kernel + GDN-2 at h=20; zero return is lower than all hybrids at h=1 and h=5.

The [new run directory](../../../reports/figures/2026-11-20_gold_delta_variant_hybrids/) contains the Optuna trials, selected configurations, predictions, checkpoints, metrics, and source/artifact hashes. The benchmark verifier checked the shared sample IDs, targets, dates and scores; all 18 checkpoints reproduced their predictions, and every saved configuration was checked against the minimum validation RMSE.

Reproduce with a new output directory:

```sh
MPLCONFIGDIR=/private/tmp/quant_mpl python -m quant.models.delta_variant_hybrids_experiment \
  --output reports/figures/<new-run-directory> --trials 5 --epochs 5
```
