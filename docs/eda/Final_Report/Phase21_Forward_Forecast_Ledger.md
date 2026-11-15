# Phase 21 — Prospective Forecast Ledger and Delayed Evaluation

**Decision: `FORWARD_LEDGER_READY_PENDING_NEW_OBSERVATIONS`**  
**Classification:** one real PostgreSQL forecast per horizon is durably recorded as `PROSPECTIVE`; all three remain pending. No real target or QLIKE score has been computed. PIT and source identity remain unverified; this is not a trading result.

## Frozen forecast rule

Protocol v1.0.0 was frozen before the forecast at [`protocol_v1.json`](../../reports/figures/2026-11-08_18-42-00_xauusd_phase21_forward/protocol_v1.json), SHA-256 `67771908b311bad1a0ab59d7afd1a1ab1d28517214039ef0fcf51abfff62270dd`. It binds the Phase 15.3 reference code and preserves the development cutoff (exclusive `2024-11-20`); no historical rows were reclassified as a holdout.

For observed closes `C_t`, the model uses `r_t = ln(C_t/C_{t-1})`, initializes EWMA at the first finite `r_t²`, then updates `v_t = 0.94 v_{t-1} + 0.06 r_t²` through the origin. Forecasts are `f_(t,h) = max(h v_t, 1e-12)` for `h ∈ {1, 5, 20}`, in cumulative unannualized squared-log-return units. Once matured, the target is `y_(t,h) = sum(j=1..h) [ln(C_(t+j)/C_(t+j-1))]²`; QLIKE is `ln(max(f, 1e-12)) + y/max(f, 1e-12)`. This matches the saved Phase 15.3 EWMA protocol and implementation. No fitting, tuning, feature search, or comparator evaluation occurred.

## Real forecast commitment

The `forecast` operation used the read-only PostgreSQL XAUUSD snapshot and committed the three forecasts before any target query. Origin was the latest observed warehouse row, date label `2026-11-05`; maximum watermark date was also `2026-11-05`, with max-row SHA-256 `c054664f5f20f1c2512736b20768b84beaeb130bc2d86a32effa1bf0c0954bdc`. The application recorded commit times around `2026-11-08T12:12:05Z`. The source snapshot contained no later XAU rows, and the command result records `target_query_performed: false`.

| Horizon | Forecast variance | Forecast ID | State |
|---:|---:|---|---|
| 1 | 0.00024059743084986138 | `a5d8652df5b3a63c168358f54acd679b` | PENDING |
| 5 | 0.0012029871542493069 | `bbaf15d82c80b33ab29b41b63a485dd0` | PENDING |
| 20 | 0.0048119486169972275 | `49d12c9e3460b95ababb97b640f63ed0` | PENDING |

The ledger is [`forecast_ledger.sqlite`](../../reports/figures/2026-11-08_18-42-00_xauusd_phase21_forward/forecast_ledger.sqlite), separate from PostgreSQL. The forecast run result and manifest are in [`2026-11-08_19-12-05_xauusd_phase21_forward`](../../reports/figures/2026-11-08_19-12-05_xauusd_phase21_forward/). Its manifest SHA-256 is `71b9f9aa94a4d5c5dfba6565d12cf253e2f701b3bf1cb8b57c5ae7070a2af397`; the ledger chain head at final audit is `289edc7321db52a1bea2c53cfc97596ab27bc807f21d07ee82e70218547cfa63` (6 records: 3 forecasts and 3 lifecycle events). SQLite transactions are durable, forecast rows are immutable, retry keys are idempotent, and the internal chain detects edits. These local hashes do not authenticate an external timestamp or data provider.

## Delayed maturity and synthetic lifecycle

A later `mature` invocation found **zero observed XAU rows after the origin**. Horizons 1, 5 and 20 each remain `PENDING`; none is `MATURED` or `SCORED`, so no real QLIKE distribution or performance claim exists. Evidence is the [`mature` run](../../reports/figures/2026-11-08_19-12-18_xauusd_phase21_forward/result.json) and [`status` run](../../reports/figures/2026-11-08_19-12-17_xauusd_phase21_forward/result.json). The [`audit` run](../../reports/figures/2026-11-08_19-12-18_xauusd_phase21_forward_01/result.json) verified the ledger chain, frozen protocol/source-code hashes and forecast-run manifest. It explicitly does not reread PostgreSQL; the source-prefix digest is checked during maturity before scoring.

The isolated [`demo` run](../../reports/figures/2026-11-08_19-11-58_xauusd_phase21_forward_01/) exercised commit → mature → score with synthetic fixtures only. Its separate ledger contains only `SYNTHETIC_TEST` entries; no fixture prices or returns were persisted and it did not access PostgreSQL. Those scores are software-lifecycle evidence, not empirical results.

## Commands and verification

CLI operations write timestamped run directories with protocol, code and artifact hashes. Commands used:

```bash
PYTHONPATH=src ./.venv/bin/python -m quant.eda.forward_cli preflight
PYTHONPATH=src ./.venv/bin/python -m quant.eda.forward_cli demo
PYTHONPATH=src ./.venv/bin/python -m quant.eda.forward_cli forecast
PYTHONPATH=src ./.venv/bin/python -m quant.eda.forward_cli status
PYTHONPATH=src ./.venv/bin/python -m quant.eda.forward_cli mature
PYTHONPATH=src ./.venv/bin/python -m quant.eda.forward_cli audit --verify-run reports/figures/2026-11-08_19-12-05_xauusd_phase21_forward
```

Phase 21 focused tests passed **32/32** (ledger 9, warehouse reader 8, workflow 15), with `ResourceWarning` treated as an error. After the final frozen-source-hash preflight check, the full repository suite passed **451 tests, 1 skipped** in 52.094s. `py_compile` and scoped `git diff --check` passed after the final code changes.

## Limits and next gate

`2026-11-05` is a warehouse date label, not authenticated proof of when the bar completed or became available. The forecast records `completion_status=ASSUMED_UNVERIFIED`; source identity, historical PIT and live tradability remain unverified. PostgreSQL `ingested_at` is pipeline-ingestion evidence only, not provider publication time. The forecast is prospective relative to the observed warehouse snapshot and subsequent ingestion; it is not presented as a real-time market forecast. No future outcome rows were visible in the forecast snapshot. Do not score until each horizon has the required number of later observed rows with post-commit ingestion evidence and the committed input prefix remains unchanged. Until then, preserve `FORWARD_LEDGER_READY_PENDING_NEW_OBSERVATIONS`.
