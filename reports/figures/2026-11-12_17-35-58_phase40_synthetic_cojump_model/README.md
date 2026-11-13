# Phase 40 synthetic co-jump software demonstration

**SYNTHETIC ONLY — NOT PREDICTIVE EVIDENCE.** This isolated run validates code
plumbing on generated returns with a planted co-jump/RV relationship. It says
nothing about market performance, source readiness, or empirical authorization.

`contract.json` was written before execution and fixes the one-run configuration.
`synthetic_paired_returns.csv` preserves every generated paired return so the
feature can be reconstructed. `synthetic_keyed_scores.csv` contains the single
chronological 560/239 split, matched keyed forecasts and row losses.

Run exactly once from the repository root:

```sh
.venv/bin/python reports/figures/2026-11-12_17-35-58_phase40_synthetic_cojump_model/run_demo.py
```

Any failure is preserved in `exact_failure.json`; no tuning or retry is allowed.
