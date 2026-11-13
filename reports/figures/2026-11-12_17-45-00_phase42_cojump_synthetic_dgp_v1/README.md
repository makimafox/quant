# Phase 42 synthetic co-jump DGP v1

**PRE-EXECUTION ONLY. SYNTHETIC SOFTWARE VALIDATION; NEVER EMPIRICAL OR
PREDICTIVE EVIDENCE.** This is a new independently specified software-validation
run, not a retry or tuning of Phase 40. Phase 40's failed artifact remains
unchanged.

The temporal generator uses the same latent state `J_t` twice: `J_t` creates the
paired co-jumps used for feature `t`, and it creates GC-only jumps in session
`t+1`, which contribute to `RV_(t+1)`. The script checks correlations from the
latent states, constructed features, and targets **before model fitting/scoring**;
failure stops the run. Generated returns and session-level DGP inputs are saved
before the invariant so any failure remains auditable. The invariant is a DGP
sanity check only.

The contract freezes seed 4012, one 560/239 chronological split, Ridge alpha 1
on log variance, EWMA(0.94), and keyed QLIKE scores. No execution has occurred.
If separately authorized later, the single intended command is:

```sh
.venv/bin/python reports/figures/2026-11-12_17-45-00_phase42_cojump_synthetic_dgp_v1/run_demo.py
```

That future run must not be tuned or repeated. Its generated outputs must remain
explicitly synthetic and must not be treated as evidence about real markets.
