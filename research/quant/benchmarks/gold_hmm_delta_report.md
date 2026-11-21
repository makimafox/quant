# HMM + online delta for Gold returns

This hybrid uses a two-state Gaussian HMM to estimate filtered regime probabilities from each eight-observation window. Two linear-delta predictors receive the full flattened 8×117 window. Their forecasts are mixed using the filtered probabilities; when a label matures, the prediction error updates each predictor in proportion to its regime probability. This is an HMM plus **classical online linear delta**, not neural DeltaNet-2.

The HMM is trained on the frozen training partition only, and its likelihood met the numerical convergence tolerance at each horizon. Six delta settings (learning rates 0.01, 0.1, 0.5 and L2 shrinkage 0 or 0.001) were compared using prequential validation RMSE. Learning rate 0.01 and L2 0 were selected for all horizons. Validation states are not carried into final evaluation. Evaluation labels update the delta weights only after the relevant horizon has elapsed. The HMM remains fixed. The benchmark features, lookback, targets, and per-horizon evaluation timestamps match the previously reported comparison runs.

| Horizon | HMM + delta RMSE | Online linear delta RMSE | HMM only RMSE | Zero-return RMSE | Rows |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.014979 | 0.014966 | 0.015007 | 0.015029 | 509 |
| 5 | 0.031668 | 0.031500 | 0.031705 | 0.031863 | 505 |
| 20 | 0.060586 | 0.061343 | 0.062649 | 0.063169 | 490 |

The hybrid's RMSE is slightly lower than the three references at h=20; the differences are descriptive, not evidence of statistical significance. HMM-only is offline while the two delta models adapt to matured evaluation labels; this difference matters when comparing results. The model was trained and evaluated with one seed on a previously inspected holdout whose source clocks are unverified. An HMM fitted to overlapping windows makes diagonal-Gaussian regime assumptions and its regime probabilities are not verified economic states.

The [run directory](../../../reports/figures/2026-11-20_gold_hmm_delta/) contains validation search results, predictions, trained HMM parameters, delta weights, state probabilities and a hash manifest. The benchmark verifier checked sample IDs, targets, dates and metrics; independently reloaded HMM parameters and weights reproduced all three horizons. Run with a new output directory:

```sh
MPLCONFIGDIR=/private/tmp/quant_mpl python -m quant.models.hmm_delta_experiment \
  --output reports/figures/<new-run-directory>
```
