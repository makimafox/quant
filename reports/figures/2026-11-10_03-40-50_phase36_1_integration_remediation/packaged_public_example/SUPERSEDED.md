# Superseded synthetic example artifact

This earlier packaged artifact was found to pair a completed plan with a different run directory during acceptance evidence assembly. The registry initially accepted that mismatch. The current `record_run_review` binds `results.json` plan digest, run ID, directory name, and completed attempt, and a regression test rejects a renamed/foreign run directory.

Do not use this folder as the positive lifecycle artifact. Use `reviewed_archive_lifecycle/`, which was regenerated in a clean registry and reached `ARCHIVED` with a passing run review.
