# Independent skeptical reviewer verdict

**Overall: PASS_WITH_LIMITATIONS — `ML_RESEARCH_INTEGRATION_ACCEPTED_SYNTHETIC_ONLY`.** This does not authorize empirical execution, prospective readiness, model superiority, or trading. Reviewer identity is local attribution, not cryptographically authenticated.

| Gate | Verdict | Evidence / limitation |
|---|---|---|
| A1 | PASS | Approved raw run executes causality/fold checks before fit/score; invalid spies are zero and decisions persist. |
| A2 | PASS_WITH_LIMITATIONS | Supported exported runner requires approved raw inputs; deliberately importing underscored helpers remains possible in Python. |
| B1 | PASS_WITH_LIMITATIONS | Canonical actual-directory manifest and tamper cases pass; no explicit directory-swap process case. |
| B2 | PASS_WITH_LIMITATIONS | Staged verified copy, atomic promotion, promoted-copy revalidation, source race and tamper/crash tests pass; same-UID mutation in the final verification window remains outside tested model. |
| C1 | PASS_WITH_LIMITATIONS | Six process crash cuts recover durably or quarantine; partial outputs are not promoted; interrupted attempt requires a new plan digest. |
| C2 | PASS | POSIX fork/barrier tests commit one execution and one archive event. |
| D1 | PASS_WITH_LIMITATIONS | Independent standard-library closed-form refit and numerical replay match ten Ridge/EWMA rows and deltas within 1e-12; +0.01 perturbation is detected. Synthetic only. |
| E1 | PASS_WITH_LIMITATIONS | Current public positive path reaches ARCHIVED; negative cases cover authorization, plan/fingerprint/cutoff/fold violations, injected score mismatch, disk drift, repeated archive, crash and concurrency. |
| F1 | PASS_WITH_LIMITATIONS | Source and evidence review complete; local identities are not authenticated. |

Focused suite: 54 passed, 16 subtests. Full suite: 622 passed, 18 skipped, 41 warnings, four Spark gateway setup errors under OpenJDK 25.0.3. No database, real-market data, protected label, live provider, Airflow, or forecast ledger was accessed.
