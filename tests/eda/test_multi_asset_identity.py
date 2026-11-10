from __future__ import annotations

import unittest
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from quant.eda.multi_asset_identity import (
    DailyBarIdentity,
    FeedObservationContract,
    IdentityContractError,
    KNOWN_MARKET_SYMBOLS,
    UNVERIFIED,
    forecast_identity_key,
    identity_from_observed_labels,
    identity_hash,
    resolve_alias,
    validate_observations,
)


class MultiAssetIdentityTests(unittest.TestCase):
    @staticmethod
    def contracts():
        return [identity_from_observed_labels(
            canonical_symbol=symbol, source=spec["source"],
            provider_symbol="not_supplied" if spec["provider_symbol"] == "UNVERIFIED_PROVIDER_SYMBOL" else spec["provider_symbol"],
            source_interval="not_supplied" if spec["interval"] == "UNVERIFIED_INTERVAL" else spec["interval"])
            for symbol, spec in KNOWN_MARKET_SYMBOLS.items()]

    def test_all_five_audited_feeds_have_explicit_unverified_or_assumed_metadata(self):
        contracts = self.contracts()
        self.assertEqual({item.identity.canonical_symbol for item in contracts}, set(KNOWN_MARKET_SYMBOLS))
        self.assertEqual(len({item.identity.identity_hash for item in contracts}), 5)
        for contract in contracts:
            self.assertEqual(contract.identity.source_identity_status, "OBSERVED_UNVERIFIED")
            self.assertEqual(contract.identity.timing_status, "UNVERIFIED")
            self.assertEqual(contract.identity.timezone, UNVERIFIED)
            self.assertIn("UNVERIFIED", contract.identity.venue_or_session_assumption)
            self.assertIn("UNVERIFIED", contract.identity.timestamp_semantics)
        self.assertEqual(next(c for c in contracts if c.identity.canonical_symbol == "^GSPC").identity.bar_interval,
                         "UNVERIFIED_INTERVAL")
        equity=next(c for c in contracts if c.identity.canonical_symbol=="^GSPC")
        self.assertEqual(equity.identity.provider_symbol,"UNVERIFIED_PROVIDER_SYMBOL")
        self.assertEqual(equity.observed_provider_symbol,"not_supplied")
        self.assertEqual(equity.observed_source_interval,"not_supplied")

    def test_identity_and_forecast_keys_are_stable_and_separate_series_contract_dimensions(self):
        gold = self.contracts()[0].identity
        self.assertEqual(identity_hash(gold), identity_hash(gold.to_dict()))
        kwargs = {"origin_key":"2026-11-05", "horizon":1, "protocol_sha256":"a"*64,
                  "model_code_sha256":"b"*64, "model_config_sha256":"c"*64,
                  "input_snapshot_sha256":"d"*64}
        base = forecast_identity_key(gold, **kwargs)
        self.assertEqual(base, forecast_identity_key(gold, **dict(kwargs)))
        silver = next(c.identity for c in self.contracts() if c.identity.canonical_symbol == "XAGUSD")
        self.assertNotEqual(base, forecast_identity_key(silver, **kwargs))
        changed_session = DailyBarIdentity(**{**gold.to_dict(), "venue_or_session_assumption":"ASSUMED_DIFFERENT_SESSION"})
        self.assertNotEqual(gold.identity_hash, changed_session.identity_hash)
        self.assertNotEqual(base, forecast_identity_key(gold, **{**kwargs, "horizon":5}))
        with self.assertRaisesRegex(IdentityContractError, "lowercase SHA-256"):
            forecast_identity_key(gold, **{**kwargs, "protocol_sha256":"A"*64})

    def test_aliases_are_exact_and_ambiguous_provider_aliases_fail(self):
        contracts = self.contracts()
        xau = resolve_alias("OANDA:XAUUSD", contracts)
        self.assertEqual(xau.identity.canonical_symbol, "XAUUSD")
        self.assertEqual(resolve_alias("^GSPC", contracts).identity.canonical_symbol, "^GSPC")
        with self.assertRaisesRegex(IdentityContractError, "unregistered"):
            resolve_alias("GOLD", contracts)
        duplicate_provider = FeedObservationContract(
            identity=DailyBarIdentity(**{**xau.identity.to_dict(), "canonical_symbol":"FAKE"}),
            observed_symbol="FAKE", observed_source=xau.observed_source,
            observed_provider_symbol=xau.observed_provider_symbol,
            observed_source_interval=xau.observed_source_interval)
        with self.assertRaisesRegex(IdentityContractError, "ambiguous"):
            resolve_alias("OANDA:XAUUSD", [xau, duplicate_provider])

    def test_source_interval_mismatch_timezone_and_schema_version_fail_closed(self):
        with self.assertRaisesRegex(IdentityContractError, "not supplied"):
            identity_from_observed_labels(canonical_symbol="^GSPC", source="yfinance",
                                          provider_symbol="^GSPC", source_interval="not_supplied")
        xau = identity_from_observed_labels(canonical_symbol="XAUUSD", source="tradingview",
            provider_symbol="OANDA:XAUUSD", source_interval="1d")
        with self.assertRaisesRegex(IdentityContractError, "source interval"):
            FeedObservationContract(identity=xau.identity, observed_symbol="XAUUSD",
                observed_source="tradingview", observed_provider_symbol="OANDA:XAUUSD",
                observed_source_interval="1h")
        with self.assertRaisesRegex(IdentityContractError, "IANA timezone"):
            DailyBarIdentity("postgresql.market_prices", "yfinance", "^GSPC", "^GSPC",
                "equity_index", "ASSUMED_SESSION", "UNVERIFIED_INTERVAL", "CLOSE",
                "ASSUMED_NATIVE", "DATE_LABEL_ONLY", "Mars/Olympus", timing_status="UNVERIFIED")
        ny = DailyBarIdentity(**{**xau.identity.to_dict(), "timezone":"America/New_York"})
        fixed_offset = DailyBarIdentity(**{**xau.identity.to_dict(), "timezone":"Etc/GMT+5"})
        self.assertNotEqual(identity_hash(ny), identity_hash(fixed_offset))
        self.assertNotEqual(datetime(2026,7,1,tzinfo=ZoneInfo("America/New_York")).utcoffset(),
                             datetime(2026,7,1,tzinfo=ZoneInfo("Etc/GMT+5")).utcoffset())
        with self.assertRaisesRegex(IdentityContractError, "schema version"):
            DailyBarIdentity("postgresql.market_prices", "yfinance", "^GSPC", "^GSPC",
                "equity_index", "ASSUMED_SESSION", "UNVERIFIED_INTERVAL", "CLOSE",
                "ASSUMED_NATIVE", "DATE_LABEL_ONLY", UNVERIFIED, contract_version="v2")

    def test_observations_validate_ohlc_order_duplicates_and_conflicting_identity(self):
        contract = identity_from_observed_labels(canonical_symbol="XAUUSD", source="tradingview",
            provider_symbol="OANDA:XAUUSD", source_interval="1d")
        frame = pd.DataFrame({"trade_date":pd.to_datetime(["2026-01-01","2026-01-02"]),
            "symbol":["XAUUSD"]*2,"open":[10.,11.],"high":[12.,13.],"low":[9.,10.],
            "close":[11.,12.],"ohlc_valid":[True,True],"source":["tradingview"]*2,
            "provider_symbol":["OANDA:XAUUSD"]*2,"source_interval":["1d"]*2})
        audit = validate_observations(frame, contract)
        self.assertEqual(audit["status"], "ELIGIBLE_EXPLORATORY")
        self.assertEqual(audit["row_count"], 2)
        self.assertEqual(audit["timing_status"], "UNVERIFIED")
        self.assertEqual(audit["raw_observations_persisted"], False)
        gap_frame=frame.copy(); gap_frame.loc[1,"trade_date"]=pd.Timestamp("2026-01-05")
        gap_audit=validate_observations(gap_frame,contract)
        self.assertEqual(gap_audit["calendar_day_step_counts"],{"4":1})
        self.assertIn("not authenticated missing sessions",gap_audit["gap_interpretation"])
        bad = frame.copy(); bad.loc[1,"provider_symbol"] = "OTHER"
        with self.assertRaisesRegex(IdentityContractError, "provider_symbol"):
            validate_observations(bad, contract)
        bad = frame.copy(); bad.loc[1,"trade_date"] = bad.loc[0,"trade_date"]
        with self.assertRaisesRegex(IdentityContractError, "duplicate"):
            validate_observations(bad, contract)
        bad = frame.copy(); bad.loc[0,"high"] = 10.5
        with self.assertRaisesRegex(IdentityContractError, "OHLC inequalities"):
            validate_observations(bad, contract)


if __name__ == "__main__":
    unittest.main()
