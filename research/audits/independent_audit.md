# Independent Research Audit — Current Candidate Decision

**Audit decision:** `PASS_WITH_LIMITATIONS` for Phase45's candidate deduplication; **no feature approved**.

## Scope checked

- Phase44 live database inventory and its timing/provenance caveats.
- Phase23 feature/hypothesis deduplication and XAG outlier finding.
- Phase15.3 XAU volatility comparison and its result status.
- Phase28.2 S&P and Phase33 DXY frozen-model outcomes.
- Phase34 architecture decision and independent draft review.
- Phase45 candidate classifications and reopening conditions.

The independent reviewer used repository evidence only for candidate novelty. It did not query PostgreSQL, access protected ledgers, run models, recalculate scores, use synthetic data, or consult external data. The Phase44 source-quality reviewer separately compared database coverage and timestamp claims against live read-only findings.

## Findings

1. H44-1 (lagged XAU return/volatility) is not a new candidate. Phases 9–20 and 15.3 already studied return-derived, rolling/downside/regime volatility, HAR/Ridge, EWMA/GARCH, and related families. Phase23's catalog and Phase34's `NO_DISTINCT_MODEL_HYPOTHESIS_SUPPORTED` decision agree.
2. Co-jump cannot be studied from the current warehouse because synchronized intraday event rows are absent.
3. VIX and wider cross-asset fields lack source availability evidence needed to claim point-in-time validity.
4. XAG remains constrained by its source-unresolved extreme and repeated historical exposure.
5. Existing XAU/S&P/DXY model outcomes are adaptive development evidence; none constitutes a new untouched holdout or a feature cleared for prospective use.

## Limitations and final disposition

This audit verifies the documentary rationale for a negative decision. It does not authenticate provider rights, feed identity, historical availability/revision clocks, or holdout custody. Phase15.3 retains its documented nonzero score replay discrepancy; the Phase28/33 archive audits apply only to their frozen saved evidence. There is no independent reproduction of the full historical research program as one experiment.

**Final disposition:** `RESEARCH_NEGATIVE_RESULT` for the current candidate set. Do not fit a new retrospective model until material new internal data/provenance or a distinct untested mechanism is documented and separately reviewed.
