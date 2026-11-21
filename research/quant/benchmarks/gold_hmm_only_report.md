# HMM-only Gold return forecasting

A standalone Gaussian hidden Markov model estimates a filtered regime distribution from each independent eight-observation window of the 117 shared standardized features. Its forecast is the regime-probability-weighted mean of forward log returns estimated from training labels. It does not use DeltaNet or another forecasting model. The last state posterior in each separate window has no later observations to smooth over. The HMM and state-conditional target means are fitted on the training partition only; the evaluation model is fixed.

The experiment uses the frozen Gold 117-feature benchmark, common per-horizon sample IDs and targets. Two and three diagonal-covariance states were fitted per horizon, with up to 80 iterations and seed 1729. State count was selected using validation RMSE among candidates whose final log-likelihood increase met the optimizer's tolerance. The two-state model was selected for each horizon. The three-state candidates were excluded because their fitted likelihood decreased rather than meeting the convergence criterion.

| Horizon | HMM RMSE | HMM MAE | Zero-return RMSE | Evaluation rows |
|---:|---:|---:|---:|---:|
| 1 | 0.015007 | 0.010816 | 0.015029 | 509 |
| 5 | 0.031705 | 0.024073 | 0.031863 | 505 |
| 20 | 0.062649 | 0.049755 | 0.063169 | 490 |

These small differences are descriptive, not evidence of statistical significance. This is a single-seed exploratory study on a previously inspected holdout with unverified source timing. Overlapping feature windows are treated as separate sequences during HMM fitting. The three-state likelihood issue and the high-dimensional diagonal-Gaussian assumption limit interpretation. An initial 20-iteration run and an extended run were retained; the final convergence exclusion was introduced after those runs had already been inspected, so the final results are not a pristine confirmatory test.

The [run directory](../../../reports/figures/2026-11-20_gold_hmm_only_converged/) contains the validation search, convergence traces, selected model parameters, predictions, metrics and manifest. The benchmark verifier checked the frozen contract, hashes, sample identities, targets and scores; reloaded HMM parameters reproduced all forecasts. Run with a new output directory:

```sh
MPLCONFIGDIR=/private/tmp/quant_mpl python -m quant.models.gold_hmm_experiment \
  --output reports/figures/<new-run-directory>
```
