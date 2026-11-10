# Phase 29 cross-asset evidence matrix

These are separate within-asset records; QLIKE values, deltas, horizons and effects are not pooled.

| Asset / phase | Sample | Existing result | Phase 29 status |
|---|---|---|---|
| XAUUSD / 15.3 | 2,076 daily rows, 2016-11-06–2024-11-19; matched h1/h5/h20 counts 1,874/1,802/1,646 | EWMA(0.94) lowest pooled QLIKE at all three horizons. Fixed-panel Ridge minus EWMA mean deltas: h1 +17.472 (interval +2.340 to +71.036), h5 +0.444 (+0.074 to +1.348), h20 +0.343 (see saved context for exact value/interval). | Prior manifest-backed descriptive context only; not pooled with ^GSPC. PIT/independent holdout unverified. |
| ^GSPC / 28.2 | 2,513 daily observations to 2026-11-05; matched OOF rows h1/h5/h20 = 1,246/1,244/1,237 | Frozen Ridge−EWMA means +4.591/+0.611/+0.301; adjusted upper bounds +5.554/+0.857/+0.533; decision remains `BOUNDED_OFFLINE_NEGATIVE_RESULT`. | Gate B stopped: row Ridge QLIKE mismatch >1e-12. No C1–C3 diagnostics or causal attribution. |

**Interpretation:** the prior XAUUSD result shows EWMA as the strongest pooled baseline in that separate sample. Phase 29 cannot test whether the ^GSPC gap shares a tail or forecast-magnitude pattern because its frozen row-score reconciliation failed. No common mechanism is established.

**Provenance:** XAUUSD metrics come from the manifest-verified Phase 15.3 10-26-13 reproduction (`phase15_3_context.json`, 36 entries). The 10-22-46 bundle is a distinct manifested variant; unmanifested 10-22-06 is excluded. Phase 28.2 metrics above are frozen summary values only; the Phase 29 run stopped before interpreting OOF rows. See `score_reconciliation.json`.
