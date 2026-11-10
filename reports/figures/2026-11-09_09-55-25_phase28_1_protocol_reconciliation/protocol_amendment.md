# Phase 28.1 Protocol Amendment A1

**Count correction.** The actual Phase27 candidate has four unique model-input IDs. The six experiment-ready matrix records are two feature families × three horizons; the matrix has no stable row identifiers and these rows do not imply six input columns. The four definitions are retained as written, with no additions, removal, or outcome-based selection.

**Nested boundary correction.** For outer validation start b_j and horizon h, set inner parent M=b_j-h after the outer purge. Inner cuts are floor(.60*M) and floor(.80*M), with h origin rows purged at each inner boundary. Exact date ranges and counts are in `fold_contract.json`. This ensures inner validation targets mature before outer validation starts.

**Source fingerprint clarification.** Freeze the verified date-key hash and the exact ordered schema tuples. No schema hash is claimed. Before any separately authorized execution derives a feature or target, verify the schema and key digest, validate close inputs, then compute the exact ordered-close digest contract in `source_fingerprint_contract.json`.

The remaining Phase27 candidate choices (target, estimators, alpha grid, baseline, QLIKE, bootstrap and continuation rule) remain unchanged. No Phase28 fitting/scoring or label access is part of this amendment.
