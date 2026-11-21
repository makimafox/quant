# Kernel-feature Gated DeltaNet-2 for Gold returns

The combined model feeds both the 117 standardized raw features and fixed random Fourier features into a PyTorch Gated DeltaNet-2 token mixer. The original features are retained. The random basis approximates an RBF kernel over each observation; it is not itself a neural DeltaNet or an online supervised delta-rule update. The neural memory is trained end-to-end by backpropagation. The mixer is a single-head forecasting adaptation, not NVIDIA's full model or fused implementation.

The experiment uses the frozen `gold-117-controlled-v1` contract: eight observations per input, identical sample IDs and targets to the previous benchmark, training-only preprocessing, and horizons 1, 5 and 20. Each horizon has its own fitted checkpoint. Validation RMSE selected among four kernel configurations: 64 or 128 random features and bandwidth 1 or 4. The network uses hidden/key/value dimensions 32/16/16, Adam learning rate 0.0003, up to eight epochs with validation epoch selection, seed 1729, and offline inference. No evaluation label is used during selection or model updating.

| Horizon | Kernel DeltaNet-2 RMSE | Plain neural DeltaNet-2 RMSE | Zero-return RMSE | Evaluation rows |
|---:|---:|---:|---:|---:|
| 1 | 0.016172 | 0.016044 | 0.015029 | 509 |
| 5 | 0.034765 | 0.033655 | 0.031863 | 505 |
| 20 | 0.065721 | 0.065948 | 0.063169 | 490 |

Selected random feature count is 128 at all horizons. Bandwidths are 1, 4 and 4, and selected epochs are 1, 1 and 2. Each model has 12,353 trainable parameters plus the fixed random basis. The comparison uses the earlier validation-tuned plain neural DeltaNet-2; its search space differed, so this is not a controlled component ablation.

This is a single-seed exploratory result on a previously examined holdout, with source timing unverified. The small h=20 difference from the plain model is descriptive and does not support a claim of significant improvement. Zero return has lower RMSE at all horizons.

Run artifacts, selected checkpoints, validation search, predictions, metrics, source hashes and the manifest are in [the run directory](../../../reports/figures/2026-11-20_gold_kernel_deltanet2/). The frozen benchmark verifier checked the contract, hashes, sample IDs, targets, dates and scores. Reloaded checkpoints reproduced all evaluation predictions for all three horizons.

Reproduce with a new output directory:

```sh
MPLCONFIGDIR=/private/tmp/quant_mpl python -m quant.models.kernel_deltanet2_experiment \
  --output reports/figures/<new-run-directory> --epochs 8
```
