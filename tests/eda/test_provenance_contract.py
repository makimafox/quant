from __future__ import annotations

import unittest

import pandas as pd

from quant.eda.provenance_contract import audit_market_time_contract, strict_utc_series


class MarketProvenanceContractTests(unittest.TestCase):
    def test_strict_utc_requires_offset_or_explicit_timezone(self):
        values = pd.Series(["2026-11-06T10:00:00+07:00"])
        parsed = strict_utc_series(values, "available_at")
        self.assertEqual(parsed.iloc[0], pd.Timestamp("2026-11-06T03:00:00Z"))
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            strict_utc_series(pd.Series(["2026-11-06 10:00:00"]), "available_at")
        bangkok = strict_utc_series(pd.Series(["2026-11-06 10:00:00"]), "available_at",
                                    source_timezone="Asia/Bangkok")
        self.assertEqual(bangkok.iloc[0], pd.Timestamp("2026-11-06T03:00:00Z"))

    def test_new_york_dst_fold_and_gap_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "AmbiguousTimeError"):
            strict_utc_series(pd.Series(["2025-11-02 01:30:00"]), "bar_start",
                              source_timezone="America/New_York")
        with self.assertRaisesRegex(ValueError, "NonExistentTimeError"):
            strict_utc_series(pd.Series(["2025-03-09 02:30:00"]), "bar_start",
                              source_timezone="America/New_York")

    def test_unknown_clocks_and_ingestion_do_not_create_decision_time_or_availability(self):
        frame = pd.DataFrame({"source": ["tradingview"], "symbol": ["XAUUSD"],
                              "ingested_at": ["2026-11-06T10:00:00Z"], "is_complete": [True]})
        audit = audit_market_time_contract(frame)
        self.assertEqual(audit["status"], "BLOCKED")
        self.assertEqual(audit["source_identity"]["source_id"]["status"], "OBSERVED_UNVERIFIED")
        self.assertEqual(audit["clocks"]["available_at"]["status"], "UNKNOWN")
        self.assertEqual(audit["decision_time"]["status"], "UNKNOWN")
        self.assertEqual(audit["row_statuses"][0]["status"], "BLOCKED")
        self.assertIn("ingested_at is the observed", audit["ingestion_semantics"])
        self.assertTrue(any("decision_time" in reason for reason in audit["row_statuses"][0]["blocking_reasons"]))

    @staticmethod
    def _evidence_frame() -> pd.DataFrame:
        return pd.DataFrame({
            "source_id": ["provider-feed-1"], "instrument_id": ["instrument-1"],
            "clock_timezone": ["UTC"], "raw_time_encoding": ["ISO-8601-offset"],
            "event_time": ["2026-11-06T09:00:00Z"],
            "bar_start": ["2026-11-06T09:00:00Z"], "bar_end": ["2026-11-06T10:00:00Z"],
            "bar_completed_at": ["2026-11-06T10:00:00Z"],
            "available_at": ["2026-11-06T10:01:00Z"], "ingested_at": ["2026-11-06T10:02:00Z"],
            "is_complete": [True],
        })

    @staticmethod
    def _evidence() -> dict[str, dict[str, object]]:
        names = ("source_id", "instrument_id", "clock_timezone", "raw_time_encoding",
                 "event_time", "bar_start", "bar_end", "bar_completed_at", "available_at")
        return {name: {"reference": f"source-record:{name}", "attested": True} for name in names}

    def test_explicit_clocks_and_decision_cutoff_allow_review_status(self):
        audit = audit_market_time_contract(
            self._evidence_frame(), decision_time="2026-11-06T10:03:00Z", max_age="4h",
            evidence=self._evidence())
        self.assertEqual(audit["status"], "PIT_ELIGIBLE_FOR_REVIEW")
        self.assertEqual(audit["predictive_eligibility"], "PENDING_INTEGRATION_REVIEW")
        self.assertEqual(audit["row_statuses"][0]["status"], "PIT_ELIGIBLE_FOR_REVIEW")
        self.assertEqual(audit["row_statuses"][0]["decision_time_utc"], "2026-11-06T10:03:00+00:00")

    def test_late_availability_partial_bars_and_ingestion_are_not_substitutes(self):
        frame = self._evidence_frame()
        frame.loc[0, "available_at"] = "2026-11-06T10:04:00Z"
        frame.loc[0, "ingested_at"] = "2026-11-06T10:00:30Z"
        frame.loc[0, "is_complete"] = False
        audit = audit_market_time_contract(frame, decision_time="2026-11-06T10:03:00Z",
                                           evidence=self._evidence())
        self.assertEqual(audit["status"], "BLOCKED")
        reasons = audit["row_statuses"][0]["blocking_reasons"]
        self.assertIn("available_at is later than decision_time", reasons)
        self.assertIn("bar is incomplete", reasons)

    def test_duplicate_reordered_stale_and_session_mismatch_are_reported(self):
        frame = pd.concat([self._evidence_frame()] * 3, ignore_index=True)
        frame["bar_start"] = ["2026-11-06T02:00:00Z", "2026-11-06T01:00:00Z", "2026-11-06T01:00:00Z"]
        frame["bar_end"] = ["2026-11-06T03:00:00Z", "2026-11-06T02:00:00Z", "2026-11-06T02:00:00Z"]
        frame["bar_completed_at"] = frame["bar_end"]
        frame["available_at"] = ["2026-11-06T03:01:00Z", "2026-11-06T02:01:00Z", "2026-11-06T02:01:00Z"]
        frame["session_start"] = "2026-11-06T01:00:00Z"
        frame["session_end"] = "2026-11-06T02:30:00Z"
        frame.loc[0, "ingested_at"] = "2026-11-06T03:02:00Z"
        audit = audit_market_time_contract(frame, decision_time="2026-11-07T00:00:00Z",
                                           as_of="2026-11-07T00:00:00Z", max_age="1h",
                                           evidence=self._evidence())
        codes = {finding["code"] for finding in audit["findings"]}
        self.assertIn("reordered_bars", codes)
        self.assertIn("duplicate_bars", codes)
        self.assertIn("session_boundary_mismatch", codes)
        self.assertIn("stale_latest_bar", codes)
        self.assertEqual(audit["freshness"]["status"], "STALE")
        self.assertEqual(audit["status"], "BLOCKED")

    def test_future_bar_relative_to_as_of_is_not_marked_fresh(self):
        frame = self._evidence_frame()
        audit = audit_market_time_contract(
            frame, decision_time="2026-11-06T10:03:00Z", as_of="2026-11-06T09:59:00Z",
            max_age="1h", evidence=self._evidence())
        codes = {finding["code"] for finding in audit["findings"]}
        self.assertIn("FUTURE_BAR_RELATIVE_TO_AS_OF", codes)
        self.assertEqual(audit["freshness"]["status"], "FUTURE_BAR_RELATIVE_TO_AS_OF")
        self.assertEqual(audit["status"], "BLOCKED")
        self.assertTrue(any("later than the caller-supplied as_of" in reason
                            for reason in audit["blocking_reasons"]))


if __name__ == "__main__":
    unittest.main()
