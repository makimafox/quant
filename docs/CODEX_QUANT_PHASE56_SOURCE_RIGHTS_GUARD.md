# Phase 56 — Block H49 Until Source Rights Are Evidenced (2026-11-12)

## Decision

`BLOCKED_SOURCE_RIGHTS; NO_MODEL_USE`. H49 v7 could reach historical model fitting when a post-start XAU row appeared. The repository's Phase15 rights review says the warehouse XAU history is TradingView-labeled and that scoped written ML train/test authorization has not been evidenced. H49 now fails closed before database access or ledger writes unless its authorization manifest and referenced evidence file match the declared scope and SHA-256.

## Live Docker database evidence

Read-only queries against `quant-warehouse` show five market-price source groups:

| Source | Symbol | Rows | Date range | Source metadata |
|---|---|---:|---|---|
| TradingView | XAUUSD | 2,582 | 2016-11-06–2026-11-05 | OANDA, 1d |
| TradingView | XAGUSD | 2,582 | 2016-11-06–2026-11-05 | OANDA, 1d |
| yfinance | DX-Y.NYB | 2,514 | 2016-11-07–2026-11-05 | Exchange/interval not supplied |
| yfinance | ^GSPC | 2,513 | 2016-11-07–2026-11-05 | Exchange/interval not supplied |
| yfinance | ^VIX | 2,515 | 2016-11-07–2026-11-05 | Exchange/interval not supplied |

The current market table has no license or permission field. Repository records say ML-use permission is unresolved for the yfinance series as well; their provider timestamps are `not_supplied`, and `ingested_at` records the historical load rather than first availability. These sources do not clear the rights or PIT gates for this research objective. No model was fit and no prediction or score was computed from these rows in Phase56.

## Implementation and runtime result

- `src/quant/eda/prospective_features.py` requires an authorization manifest identifying TradingView/XAUUSD, permitting both ML training and testing, recording a timezone-aware human approval against the exact evidence hash, matching the exact active protocol ID/hash, and pointing to a nonempty file whose SHA-256 matches. The host default is `docs/source_use/xauusd_ml_authorization.json`; Airflow uses the corresponding mounted path `/opt/airflow/logs/research/prospective/xauusd_ml_authorization.json`. Future event records include the authorization manifest and evidence hashes. The software validates this structured attestation, not the legal meaning of the document.
- Observe, mature, and evaluate return `BLOCKED_SOURCE_RIGHTS`; observe/mature state `database_read=false` and `ledger_write=false`. The rights gate also runs before any completed result is returned; after authorization is verified, a completed frozen evaluation remains a read-only terminal no-op.
- Airflow now points at v8. The replacement protocol was initialized inside the live scheduler against the actual warehouse snapshot `783:783:`. It records 2,582 XAU rows, latest trade date 2026-11-05, source `tradingview`, `OANDA:XAUUSD`, interval `1d`. Its frozen status is `BLOCKED_SOURCE_RIGHTS`. Protocol hash: `9ccbe54cc5bd1d923657751d50d8d8145a560e24debb872cfec9e8203d25a65f`. Tracked and mounted copies are byte-identical.
- Scheduler-container observe returned `BLOCKED_SOURCE_RIGHTS` with `database_read=false` and `ledger_write=false`. No v8 event ledger was created.
- Prospective feature tests: 9 passed. `git diff --check` passed. Independent review: `PASS_WITH_LIMITATIONS`; see [Phase56 audit](../research/audits/phase56_source_rights_gate_review.md). Unit fixtures validate gate behavior only; they are not empirical observations or research results.

## Remaining requirements

The exact rights dependency is written authorization or institutional/provider terms that cover ML training and testing on the TradingView-labeled XAUUSD observations, stored as evidence and hash-referenced by the manifest above. A different internal source would need its own documented permission scope and a separately frozen protocol. After the rights gate, the protocol still needs a quality-valid internal XAU row dated strictly after 2026-11-12 and a later next-native row for target maturity. Historical first-availability/PIT evidence remains absent.

This phase establishes a fail-closed software gate; it does not establish a legal conclusion, a valid predictive experiment, or predictive usefulness.
