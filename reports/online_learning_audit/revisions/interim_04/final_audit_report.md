# Gold online-learning independent audit — interim

**Classification: INCONCLUSIVE.** This is not a final sign-off: the 40-family independent mathematical/reference audit, state stability experiments, and prospective untouched-test ablations are incomplete. A convergence-acceptance inconsistency has been verified in the HMM path; its cause and effect on forecast performance remain unresolved. The saved online residual correction was harmful on this previously inspected evaluation sample for all 120 pairs; this does not prove that online learning is generally worse or identify its causal mechanism.

## Direct answers

1. **Is the benchmark implementation correct?** The saved paths, targets, residual arithmetic, and metrics have been reproduced, but the complete algorithm-by-algorithm audit is not finished and source publication clocks remain unverified. An unconditional correctness claim is not justified.
2. **Are paired forecasts aligned?** Yes: all 120 sequences use identical model, horizon, ordered original-timeline sample IDs, targets, and saved base forecasts; per-horizon counts are 509, 505, and 490.
3. **Do residual updates use only matured labels?** Reconstructed source execution applies each eligible prior evaluation label once when `origin+h <= current_origin`, before the current forecast. All 59,120 reconstructed events replay the recorded corrections and update counts. Event rows are reconstructed, not logs captured during the original run.
4. **Are historical base forecasts used?** Yes: replay uses the saved prediction for each origin, and reproduces every correction exactly. Four base models themselves update online; their saved historical forecasts, not reforecast values, supply residual targets.
5. **Are RMSEs reproducible?** Yes, all 120 pairs reproduce the reported base and online RMSEs exactly in the independent NumPy calculation.
6. **Are features comparable?** The frozen registry contains 117 ordered numeric columns, but this experiment selects the same 30 features per horizon for every model. The 87 other standardized columns are zeroed; HMMs use the compact selected columns, while neural/kernel models transform the shared inputs. Different horizons have different selected sets. The residual learner uses the last row of the selected eight-row window, whereas base models can use the full window. The common panel is not proof of point-in-time availability.
7. **Are corrections mathematically and numerically valid?** Signs and units agree; the maximum per-row squared-error decomposition error is 2.78e-17, and all corrections replay exactly. Saved predictions and replayed states are finite. This does not establish optimization stability or that the choice of 0.1 is appropriate.
8. **Do existing online base models update correctly?** Their code processes eligible labels before predicting; real-label perturbation tests across all three horizons establish no influence before maturity on tested slices. Full forecasts for all 24 classical model/horizon paths reproduce exactly, but the original base update events were not logged.
9. **Why did performance degrade?** On this sample, correction squared magnitude exceeded twice the residual/correction product in every pair's mean squared-error decomposition. At h=20 the median correction RMS was 0.05426, and median residual/correction correlation was -0.1072. The latter is descriptive, not causal proof. High sensitivity to the fixed rate, horizon overlap, and distribution changes remain hypotheses until controlled experiments.
10. **What remains unproven?** External reference parity and independent complete mathematical validation for all model families, full state instrumentation, source-clock validity, prospective generalization, and controlled ablations on an untouched test period.

## Dataset and evaluation

The frozen `gold-117-controlled-v1` contract has 2,580 feature rows, 2,582 canonical Gold observations, 117 registered feature columns, 10,941 raw feature-null cells, and zero raw infinities. Median imputation and scaling fit 1,651 training rows. Origin labels are strictly ordered; targets equal `log(close[t+h]/close[t])` on the canonical timeline. See `feature_contract.json` and `target_alignment_report.json` for identities, names, fingerprints, and boundaries.

The current experiment is a static chronological training/validation/evaluation split with prequential updates on evaluation labels once they mature. It is not an expanding or rolling refit of every base model. Source timing and historical vintage availability remain unverified. Earlier model studies and this audit have examined the holdout; repository evidence `research/eligibility/phase73/evaluation_integrity.json` states that no historical interval has a verified unexposed holdout.

## Selection provenance and preprocessing scope

`selection_provenance.csv` independently links all 120 chosen model/horizon configurations to the minimum completed validation-trial score in the three source study exports. Their trial files and manifests matched the saved source hashes. Re-executing the saved permutation-ranking routine reproduced all three 117-feature ranking orders and their selected top-30 lists; this confirms reproducibility rather than independently proving the ranking algorithm.

The outer train/validation/evaluation boundary is respected, including target purging, and preprocessing uses no outer validation or evaluation feature rows. However, preprocessing is fitted **once on the entire outer training partition**, before the selector splits that partition into a fit portion and a later feature-ranking portion. Therefore the ranking period contributes unlabeled feature values to the median and scaling used by the selector. This is not evaluation-label leakage, but the selector's internal ranking scores are not fully isolated from their own preprocessing. It affects the strength of the feature-selection comparison; no evidence here shows that it caused the online residual degradation. `selector_preprocessing_scope.json` records the overlap, and `feature_reconstruction.json` independently reconstructs all nine window partitions. Future nested selection should fit preprocessing on the selector's fit subpartition before scoring its later ranking block.

## Additional recurrence and state checks

Independent equations reproduce all saved linear-delta, kernel-delta and HMM-delta forecasts to at most 1.39e-17. A separate NumPy matrix-form implementation of the four delta-family recurrences in the [Gated DeltaNet-2 paper](https://arxiv.org/html/2605.22791) reproduces final memory states for 12 model/horizon checks on real windows to within 2.42e-8. These checks are not full parity tests against the paper's official software. All 96 neural checkpoint/horizon paths were deterministic and invariant to batch order on tested real windows, with no parameter or buffer mutation.

Replaying all 59,120 residual updates showed finite state and a decrease in the instantaneous squared error of the consumed label at every step. This follows the normalized-LMS step in the tested run and is evidence against a simple update-sign error; it does not prove stability on future examples. Median peak weight norms across models were 0.00266, 0.01100 and 0.02371 for horizons 1, 5 and 20 respectively. The per-event and per-model measurements are in `residual_state_trace.csv` and `residual_stability_summary.csv`.

## HMM convergence finding

The selected-feature HMM fitting routine accepts a candidate when the absolute final likelihood change is below tolerance. A separate benchmark training path requires that change to be nonnegative as well. Replaying the selected h=20 two-state fit identifies seed 1733 with a final change of **−0.009166** against a tolerance of 0.01. It is accepted by the first rule but fails the second; the underlying library emitted a convergence warning. The selected h=1 and h=5 fits pass the stricter final-change check. A training-only replay found that all ten h=20 seeds tried by the existing initialization range fail that stricter check. The installed HMM library records likelihood before its final parameter update; rescoring the returned selected model gives a further −0.559319 difference. Its state-0 variance for the upside-tail indicator is about 8.82e-7. A one-step diagnostic without the covariance prior produced a nonpositive variance, so removing that prior is not a valid demonstrated remedy.

Ten h=20 HMM-dependent model results use the affected fit; `hmm_affected_model_pairs.csv` identifies them and `hmm_convergence_validation.csv` records the checks. The likelihood decrease is small relative to the approximately −448,856 likelihood, and this finding alone neither proves the fitted parameters invalid nor identifies the cause of the online residual gap across all 120 pairs. No existing benchmark artifacts were changed. G6 remains INCONCLUSIVE and optimization remains gated.

## Statistical evidence and limitations

`statistical_comparison.csv` contains all 120 paired squared-loss differences and retrospective circular block-bootstrap intervals, with block length `max(h, ceil(n**(1/3)))`, 2,000 replicates and seed 1729. These exploratory marginal intervals are unadjusted for 120 dependent comparisons. Separately, `statistical_adjusted_10000.csv` reports centered two-sided block-bootstrap p-values using 10,000 replicates and Holm adjustment across all 120 comparisons; none has an adjusted p-value below 0.05. `rolling_paired_losses_10000.csv` contains the full rolling series. The earlier `statistical_adjusted.csv` is retained for provenance but its 2,000-replicate Monte Carlo resolution cannot reach the first Holm rejection threshold for 120 hypotheses; it should not be used to infer absence of significance. They were chosen for this audit after the original results had been observed and cannot establish confirmatory superiority. Adjacent h=5 and h=20 target returns overlap; the block length accounts for at least the forecast horizon but does not prove all dependence is captured. Rolling 50-observation loss-difference extrema are reported; they are descriptive.

## Gate and experiment status

`validation_gates.json` records PASS for frozen feature contract, target formula, residual arithmetic, RMSE, pairing and documented event scheduling. Chronological source availability, broad algorithm verification, state stability, and confirmatory statistical evaluation remain INCONCLUSIVE. No learning-rate, shrinkage, update-frequency or clipping ablation has been run: the objective explicitly requires correctness validation before optimization and an untouched separate test. `ablation_results.csv` records this as blocked, not as numerical results. The existing inspected evaluation block cannot satisfy that test requirement; fresh eligible observations with documented access history are needed.

## Reproduction

Run from repository root using the repository virtual environment:

```sh
MPLCONFIGDIR=/private/tmp/quant_mpl PYTHONPATH=src .venv/bin/python scripts/audit_gold_online.py --output /private/tmp/gold-online-audit-replay
MPLCONFIGDIR=/private/tmp/quant_mpl PYTHONPATH=src .venv/bin/python scripts/audit_gold_checkpoints.py --output /private/tmp/gold-online-audit-replay
MPLCONFIGDIR=/private/tmp/quant_mpl PYTHONPATH=src .venv/bin/python scripts/audit_gold_classical.py --output /private/tmp/gold-online-audit-replay
MPLCONFIGDIR=/private/tmp/quant_mpl PYTHONPATH=src .venv/bin/python scripts/audit_gold_recurrences.py --output /private/tmp/gold-online-audit-replay
MPLCONFIGDIR=/private/tmp/quant_mpl PYTHONPATH=src .venv/bin/python scripts/audit_gold_residual_stability.py --output /private/tmp/gold-online-audit-replay
MPLCONFIGDIR=/private/tmp/quant_mpl PYTHONPATH=src .venv/bin/python scripts/audit_gold_inference_state.py --output /private/tmp/gold-online-audit-replay
MPLCONFIGDIR=/private/tmp/quant_mpl PYTHONPATH=src .venv/bin/python scripts/audit_gold_paper_recurrence.py --output /private/tmp/gold-online-audit-replay
MPLCONFIGDIR=/private/tmp/quant_mpl PYTHONPATH=src .venv/bin/python scripts/audit_gold_statistics.py --output /private/tmp/gold-online-audit-replay
MPLCONFIGDIR=/private/tmp/quant_mpl PYTHONPATH=src .venv/bin/python scripts/audit_gold_selection_provenance.py --output /private/tmp/gold-online-audit-replay
MPLCONFIGDIR=/private/tmp/quant_mpl PYTHONPATH=src .venv/bin/python scripts/audit_gold_feature_reconstruction.py --output /private/tmp/gold-online-audit-replay
MPLCONFIGDIR=/private/tmp/quant_mpl PYTHONPATH=src .venv/bin/python scripts/audit_gold_selector_scope.py --output /private/tmp/gold-online-audit-replay
MPLCONFIGDIR=/private/tmp/quant_mpl PYTHONPATH=src .venv/bin/python scripts/audit_gold_feature_selection_replay.py --output /private/tmp/gold-online-audit-replay
MPLCONFIGDIR=/private/tmp/quant_mpl PYTHONPATH=src .venv/bin/python scripts/audit_gold_hmm_convergence.py --output /private/tmp/gold-online-audit-replay
MPLCONFIGDIR=/private/tmp/quant_mpl PYTHONPATH=src .venv/bin/python scripts/audit_gold_hmm_affected.py --output /private/tmp/gold-online-audit-replay --convergence /private/tmp/gold-online-audit-replay/hmm_convergence_validation.csv
MPLCONFIGDIR=/private/tmp/quant_mpl PYTHONPATH=src .venv/bin/python scripts/audit_gold_hmm_seeds.py --output /private/tmp/gold-online-audit-replay
MPLCONFIGDIR=/private/tmp/quant_mpl PYTHONPATH=src .venv/bin/python scripts/audit_gold_hmm_prior_diagnostic.py --output /private/tmp/gold-online-audit-replay
MPLCONFIGDIR=/private/tmp/quant_mpl PYTHONPATH=src .venv/bin/python scripts/audit_gold_hmm_variances.py --output /private/tmp/gold-online-audit-replay
MPLCONFIGDIR=/private/tmp/quant_mpl PYTHONPATH=src .venv/bin/python -m pytest -q tests/models/test_gold_online_audit_real.py tests/models/test_gold_online_pipeline.py tests/models/test_gold_benchmark.py tests/models/test_gold_optuna.py tests/models/test_gold_hmm.py tests/models/test_hmm_delta.py tests/models/test_delta_variants.py tests/models/test_delta_variant_hybrids.py tests/models/test_gated_deltanet2.py tests/models/test_kernel_deltanet2.py tests/models/test_linear_deltanet2.py tests/models/test_hmm_deltanet2.py
```

The audit scripts refuse to overwrite existing audit files. Choose a new output directory for each reproduction. They do not overwrite the original benchmark run. The expanded focused suite passed 73 tests; the real-data audit suite passed 27 tests. All seventeen audit commands were rerun into a fresh directory and reproduced their evidence files byte-for-byte. HMM fits emitted convergence-retry and joblib CPU-detection warnings.
