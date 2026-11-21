# Linear plus Gated DeltaNet-2 Gold forecasting

This model adds a linear forecast over the full flattened eight-observation window to the output of a neural Gated DeltaNet-2. Both branches are jointly trained by backpropagation; the linear branch is not the separately tested online linear-delta model. It uses the unchanged `gold-117-controlled-v1` feature order, preprocessing, horizons, split and evaluation sample IDs.

Two neural sizes were tried (hidden/key/value 16/8/8 and 32/16/16), using Adam learning rate 0.0003, up to eight epochs, and seed 1729. The validation block selected architecture and epoch independently per horizon; evaluation labels were not used during selection or offline inference.

| Horizon | Linear + DeltaNet-2 RMSE | Plain neural DeltaNet-2 | Zero return | Evaluation rows |
|---:|---:|---:|---:|---:|
| 1 | 0.023439 | 0.016044 | 0.015029 | 509 |
| 5 | 0.060798 | 0.033655 | 0.031863 | 505 |
| 20 | 0.117340 | 0.065948 | 0.063169 | 490 |

The combined model has higher RMSE than both comparison models at all horizons in this run. These are exploratory results from one seed on a previously inspected holdout with unverified source timing. The plain model used a different validation search, so this is not a controlled ablation or proof of a general performance difference.

[Run artifacts](../../../reports/figures/2026-11-20_gold_linear_deltanet2/) include validation search, predictions, metrics, checkpoints and hashes. The benchmark verifier checked sample IDs, targets and metrics; all saved checkpoints reproduced their predictions. Reproduce with:

```sh
MPLCONFIGDIR=/private/tmp/quant_mpl python -m quant.models.linear_deltanet2_experiment \
  --output reports/figures/<new-run-directory> --epochs 8
```
