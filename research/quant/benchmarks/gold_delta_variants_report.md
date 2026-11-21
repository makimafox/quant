# Neural delta update-rule comparison

This experiment compares four single-head neural forecasting adaptations with the same input projection, causal convolution, normalized query/key, output gate and forecast head, varying the recurrent memory rule:

- **Delta Rule:** scalar learned update strength, no state decay.
- **Gated DeltaNet (GDN):** scalar update strength and scalar decay.
- **Kimi Delta Attention (KDA):** scalar update strength and channel-wise decay.
- **Gated DeltaNet-2 (GDN-2):** channel-wise decay and separate channel-wise erase and write gates.

These are reference recurrent implementations of the update rules in equations 5–10 of [Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention](https://arxiv.org/abs/2605.22791), used within one shared forecasting block. They are not complete official pretrained models and do not implement the papers' fused kernels. The GDN-2 implementation is the existing project model.

Each model uses the frozen Gold 117-feature, eight-observation benchmark. For each architecture and horizon, Optuna ran five trials with seed 1729 to select hidden dimension (16 or 32) and Adam learning rate (0.0002–0.001); each trial selected its best of five epochs using validation RMSE. Model selection for all studies completed before evaluation samples were accessed. The models are offline and fixed during evaluation. Each horizon has its own fitted checkpoint.

| Model | h=1 RMSE | h=5 RMSE | h=20 RMSE |
|---|---:|---:|---:|
| Delta Rule | 0.017347 | 0.036637 | 0.075110 |
| GDN | 0.016797 | 0.034930 | 0.069887 |
| KDA | 0.016552 | 0.034894 | 0.069285 |
| GDN-2 | 0.016078 | 0.033851 | 0.066657 |
| Zero-return reference | 0.015029 | 0.031863 | 0.063169 |

GDN-2 has the lowest RMSE of the four variants in this run; the zero-return reference has lower RMSE than all four. This is a small single-seed search on a previously inspected holdout with unverified source timing. Different update rules and selected hidden sizes can yield different parameter counts, recorded in `results.csv`; this is not a parameter-matched causal ablation. No statistical significance or general performance advantage is established.

The [run directory](../../../reports/figures/2026-11-20_gold_delta_variants/) contains all Optuna trials, selected configurations, predictions, checkpoints and a hash manifest. The benchmark verifier checked IDs, targets, dates and scores; all twelve model/horizon checkpoints reproduced their predictions, and each saved selection was checked against minimum validation RMSE. Equation, causality, streaming and gradient tests were run against the implementations.

Reproduce with a new output directory:

```sh
MPLCONFIGDIR=/private/tmp/quant_mpl python -m quant.models.delta_variants_experiment \
  --output reports/figures/<new-run-directory> --trials 5 --epochs 5
```
