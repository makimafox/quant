# Phase 38 — Synthetic co-jump prototype

Primary experiment: the frozen contract in `contract.json`, one execution of `prototype.py`, keyed feature/target rows, keyed test forecasts, and summary in `results.json`. It demonstrates an end-to-end feature/model path using generated values only. The generator deliberately plants a relationship, so the result cannot establish market predictiveness, source validity, point-in-time availability, novelty, or trading value.

`alternate_implementation_unreviewed/` preserves a separate assistant-authored draft and its outputs. It is not part of the primary contract or decision and must not be pooled with the worker's run. Its first attempt had an EWMA recursion defect; that attempt is marked invalid within the subfolder.

Phase 18 found no eligible intraday source in the warehouse, and Phase 37 found no authenticated source rights/clocks or untouched sample. This prototype does not clear those gates. No market data, provider, database, protected labels, or forecast ledgers were accessed, and no empirical authorization is implied.
