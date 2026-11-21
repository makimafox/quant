# HMM + neural Gated DeltaNet-2 for Gold returns

This model feeds the 117 standardized features plus two HMM regime probabilities into a neural Gated DeltaNet-2. The HMM is fit on training windows only and stays fixed. Its probabilities are calculated with a forward-filter recursion at every position in each eight-observation input window; no position uses later features in the window. The DeltaNet-2 is trained by backpropagation and stays fixed during evaluation. Regime probabilities are model-internal transformations of the registered features; no additional external data is introduced. This is distinct from the HMM + online linear-delta experiment.

The unchanged `gold-117-controlled-v1` contract supplies the train/validation/evaluation windows and targets. A fixed two-state diagonal Gaussian HMM converged by tolerance for each horizon. Four neural configurations (hidden/key/value dimensions 16/8/8 or 32/16/16; learning rate 0.001 or 0.0003) and up to eight epochs were selected using validation RMSE, with seed 1729. Selection finished before evaluation labels or features were accessed. Separate HMM and neural checkpoints were fit for each horizon.

| Horizon | HMM + DeltaNet-2 RMSE | Plain DeltaNet-2 | HMM only | Zero return | Evaluation rows |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.017176 | 0.016044 | 0.015007 | 0.015029 | 509 |
| 5 | 0.040066 | 0.033655 | 0.031705 | 0.031863 | 505 |
| 20 | 0.065702 | 0.065948 | 0.062649 | 0.063169 | 490 |

The hybrid has higher RMSE than HMM-only at every horizon and higher RMSE than plain DeltaNet-2 at h=1 and h=5. Its small h=20 advantage over plain DeltaNet-2 is descriptive; no significance is claimed. This is a single-seed exploratory experiment on a previously inspected holdout with unverified source availability. HMM-inferred states are not validated economic regimes. The HMM uses overlapping feature windows as independent training sequences and diagonal Gaussian emissions.

Selected neural size is 16/8/8 at all horizons; rates are 0.0003, 0.001, and 0.001 and selected epochs are 3, 2, and 2 for h=1, 5, and 20 respectively. The run records 3,608 learned parameters including 471 HMM parameters. The [run directory](../../../reports/figures/2026-11-20_gold_hmm_deltanet2/) contains the validation search, predictions, results, separate HMM and neural checkpoints, regime paths and source/artifact hashes. The benchmark verifier checked sample IDs, targets, dates and scores; separately reloaded checkpoints reproduced all predictions, and a separate check confirmed validation selections.

Reproduce with a new output directory:

```sh
MPLCONFIGDIR=/private/tmp/quant_mpl python -m quant.models.hmm_deltanet2_experiment \
  --output reports/figures/<new-run-directory> --epochs 8
```
