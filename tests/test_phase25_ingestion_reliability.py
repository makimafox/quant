"""Synthetic-only reliability checks for the existing ingestion contracts."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
import requests

from quant.data.pipeline.clean_pipeline import CleanDataPipeline, MARKET
from quant.data.pipeline.db_loader import MARKET_COLUMNS, WarehouseLoader
from quant.data.pipeline.raw_ingestion import RawIngestionPipeline
from quant.data.sources.base import RawDataResult
from quant.eda.multi_asset_forward_workflow import DEFAULT_PROTOCOL, forecast_once
from quant.eda.multi_asset_warehouse import SYMBOLS, validate_snapshot


def _raw_market_frame(symbol: str, source: str, *, dates=("2026-01-28", "2026-01-29")) -> pd.DataFrame:
    """Return tiny, artificial OHLC rows. No provider or warehouse data is used."""
    if symbol == "XAGUSD":
        # Synthetic large move at the historical anomaly's date label. These
        # values intentionally do not reproduce the protected/source row.
        opens, highs, lows, closes = [100.0, 70.0], [101.0, 75.0], [99.0, 68.0], [100.0, 69.0]
    else:
        opens, highs, lows, closes = [100.0, 101.0], [101.0, 102.0], [99.0, 100.0], [100.0, 101.0]
    provider = f"OANDA:{symbol}" if source == "tradingview" else "not_supplied"
    exchange = "OANDA" if source == "tradingview" else "not_supplied"
    interval = "1d" if source == "tradingview" else "not_supplied"
    return pd.DataFrame({
        "date": list(dates),
        "timestamp_utc": [f"{date}T22:00:00Z" for date in dates],
        "symbol": symbol,
        "source": source,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "adj_close": closes,
        "volume": [10.0, 11.0],
        "ingested_at": ["2026-01-30T00:00:00Z"] * 2,
        "provider_timestamp_raw": [f"{date}T22:00:00Z" for date in dates],
        "provider_symbol": provider,
        "source_exchange": exchange,
        "source_interval": interval,
    })


def _write_market_fixtures(raw_dir: Path) -> None:
    for name, symbol in MARKET.items():
        source = "tradingview" if symbol in ("XAUUSD", "XAGUSD") else "yfinance"
        _raw_market_frame(symbol, source).to_csv(raw_dir / f"{name}_raw.csv", index=False)


class _SequenceSource:
    source_name = "yfinance"

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    def fetch_raw(self, **kwargs):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _raw_result() -> RawDataResult:
    frame = pd.DataFrame({"date": ["2026-11-06"], "close": [1.0]})
    return RawDataResult("yfinance", "^GSPC", frame, "2026-11-06", "2026-11-06", 1,
                         "2026-11-08T00:00:00Z")


class RawIngestionRetryTests(unittest.TestCase):
    def test_transient_failures_recover_within_configured_attempt_bound(self):
        source = _SequenceSource([TimeoutError("fixture timeout"), ConnectionError("fixture reset"),
                                  _raw_result()])
        with tempfile.TemporaryDirectory() as temp, \
                patch("quant.data.pipeline.raw_ingestion.CATALOG", [{
                    "symbol": "^GSPC", "source": "yfinance", "name": "synthetic fixture"}]), \
                patch("quant.data.pipeline.raw_ingestion.time.sleep") as sleep:
            pipeline = RawIngestionPipeline(output_dir=temp)
            pipeline.sources["yfinance"] = source

            results = pipeline.ingest_catalog(max_retries=3, retry_delay_seconds=0)

            self.assertEqual(source.calls, 3)
            self.assertEqual(results[0]["status"], "SUCCESS")
            self.assertEqual(results[0]["rows"], 1)
            self.assertTrue((Path(temp) / "GSPC_raw.csv").is_file())
            # One sleep follows each retry; the catalog loop also pauses after
            # the successful item, even when retry_delay_seconds is zero.
            self.assertEqual(sleep.call_count, 3)

    def test_retry_exhaustion_is_bounded_and_does_not_publish_partial_csv(self):
        source = _SequenceSource([TimeoutError("fixture timeout"), TimeoutError("fixture timeout"),
                                  TimeoutError("unreachable third attempt")])
        with tempfile.TemporaryDirectory() as temp, \
                patch("quant.data.pipeline.raw_ingestion.CATALOG", [{
                    "symbol": "^GSPC", "source": "yfinance", "name": "synthetic fixture"}]), \
                patch("quant.data.pipeline.raw_ingestion.time.sleep"):
            pipeline = RawIngestionPipeline(output_dir=temp)
            pipeline.sources["yfinance"] = source

            results = pipeline.ingest_catalog(max_retries=2, retry_delay_seconds=0)

            self.assertEqual(source.calls, 2)
            self.assertTrue(results[0]["status"].startswith("FAILED ("))
            self.assertEqual(results[0]["rows"], 0)
            self.assertFalse((Path(temp) / "GSPC_raw.csv").exists())

    def test_rate_limit_timeout_and_permanent_failures_obey_attempt_bound(self):
        """Known transient failures retry; permanent and unknown failures stop."""
        cases = (
            ("rate-limit-like", ConnectionError("HTTP 429 rate limit")),
            ("timeout", TimeoutError("fixture timeout")),
            ("schema", ValueError("invalid provider schema")),
            ("credentials", PermissionError("invalid credentials")),
            ("unknown", RuntimeError("unclassified connector failure")),
        )
        for label, error in cases:
            with self.subTest(failure=label), tempfile.TemporaryDirectory() as temp, \
                    patch("quant.data.pipeline.raw_ingestion.CATALOG", [{
                        "symbol": "^GSPC", "source": "yfinance", "name": "synthetic fixture"}]), \
                    patch("quant.data.pipeline.raw_ingestion.time.sleep"):
                source = _SequenceSource([error, error, _raw_result()])
                pipeline = RawIngestionPipeline(output_dir=temp)
                pipeline.sources["yfinance"] = source

                results = pipeline.ingest_catalog(max_retries=2, retry_delay_seconds=0)

                # Transient failures consume the configured attempt budget;
                # permanent and unknown failures stop at the first attempt.
                expected_calls = 2 if label in ("rate-limit-like", "timeout") else 1
                self.assertEqual(source.calls, expected_calls)
                self.assertTrue(results[0]["status"].startswith("FAILED ("))
                expected_classification = (
                    "TRANSIENT" if label in ("rate-limit-like", "timeout") else
                    "UNKNOWN" if label == "unknown" else "PERMANENT")
                self.assertEqual(results[0]["failure_classification"], expected_classification)
                self.assertFalse((Path(temp) / "GSPC_raw.csv").exists())

    def test_http_429_and_5xx_retry_but_http_401_fails_fast(self):
        for status_code, classification, attempts in (
                (429, "TRANSIENT", 2), (503, "TRANSIENT", 2), (401, "PERMANENT", 1)):
            with self.subTest(status=status_code), tempfile.TemporaryDirectory() as temp, \
                    patch("quant.data.pipeline.raw_ingestion.CATALOG", [{
                        "symbol": "^GSPC", "source": "yfinance", "name": "synthetic fixture"}]), \
                    patch("quant.data.pipeline.raw_ingestion.time.sleep"):
                response = requests.Response()
                response.status_code = status_code
                error = requests.HTTPError("synthetic HTTP failure", response=response)
                source = _SequenceSource([error, error, _raw_result()])
                pipeline = RawIngestionPipeline(output_dir=temp)
                pipeline.sources["yfinance"] = source

                results = pipeline.ingest_catalog(max_retries=2, retry_delay_seconds=0)

                self.assertEqual(source.calls, attempts)
                self.assertEqual(results[0]["failure_classification"], classification)
                self.assertFalse((Path(temp) / "GSPC_raw.csv").exists())


class CleaningInputContractTests(unittest.TestCase):
    def test_yfinance_request_echoes_are_cleaned_as_unverified_request_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            raw_dir = Path(temp)
            _write_market_fixtures(raw_dir)
            path = raw_dir / "GSPC_raw.csv"
            frame = pd.read_csv(path, dtype=str, keep_default_na=False)
            frame["requested_symbol"] = "^GSPC"
            frame["requested_interval"] = "1d"
            frame.to_csv(path, index=False)

            cleaned = CleanDataPipeline(raw_dir=raw_dir).clean_market_prices()
            gspc = cleaned.loc[cleaned["symbol"].eq("^GSPC")]
            self.assertTrue(gspc["provider_symbol"].eq("REQUEST_ECHO:^GSPC").all())
            self.assertTrue(gspc["source_interval"].eq("REQUEST_ECHO:1d").all())

    def test_missing_required_market_column_is_rejected_before_cleaning(self):
        with tempfile.TemporaryDirectory() as temp:
            raw_dir = Path(temp)
            _write_market_fixtures(raw_dir)
            bad_path = raw_dir / "XAGUSD_raw.csv"
            pd.read_csv(bad_path).drop(columns="low").to_csv(bad_path, index=False)

            with self.assertRaisesRegex(ValueError, "XAGUSD_raw.csv: missing columns.*low"):
                CleanDataPipeline(raw_dir=raw_dir).clean_market_prices()

    def test_missing_market_source_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            raw_dir = Path(temp)
            _write_market_fixtures(raw_dir)
            (raw_dir / "XAGUSD_raw.csv").unlink()

            with self.assertRaises(FileNotFoundError):
                CleanDataPipeline(raw_dir=raw_dir).clean_market_prices()

    def test_synthetic_xag_extreme_is_preserved_and_symbol_stays_quarantined(self):
        with tempfile.TemporaryDirectory() as temp:
            raw_dir = Path(temp)
            _write_market_fixtures(raw_dir)
            cleaned = CleanDataPipeline(raw_dir=raw_dir).clean_market_prices()

            event = cleaned.loc[(cleaned["symbol"] == "XAGUSD") &
                                (cleaned["trade_date"] == "2026-01-29")].iloc[0]
            self.assertEqual((event["open"], event["high"], event["low"], event["close"]),
                             (70.0, 75.0, 68.0, 69.0))

            snapshot = validate_snapshot(
                cleaned,
                snapshot_id="synthetic:phase25:",
                read_started_at_utc="2026-11-08T14:00:00Z",
                read_finished_at_utc="2026-11-08T14:00:01Z",
                expected_symbols=SYMBOLS,
            )
            self.assertEqual(snapshot.quality_by_symbol["XAGUSD"]["status"], "QUARANTINED_ANOMALY")
            preserved = snapshot.rows_by_symbol["XAGUSD"].loc[
                snapshot.rows_by_symbol["XAGUSD"]["trade_date"].astype(str).str.startswith("2026-01-29")]
            self.assertEqual(len(preserved), 1)
            self.assertEqual(tuple(preserved.iloc[0][["open", "high", "low", "close"]]),
                             (70.0, 75.0, 68.0, 69.0))
            self.assertFalse(snapshot.metadata["raw_rows_persisted"])

    def test_synthetic_new_bar_to_forecast_eligibility_fails_closed_on_unknown_clock(self):
        """Exercise fetch-fixture→clean→append classification→forecast gate without PostgreSQL."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw_dir = root / "raw"
            raw_dir.mkdir()
            # Nov 8 is a synthetic new label after the frozen Nov 5 watermark.
            for name, symbol in MARKET.items():
                source = "tradingview" if symbol in ("XAUUSD", "XAGUSD") else "yfinance"
                data = _raw_market_frame(
                    symbol, source, dates=("2026-11-05", "2026-11-08"))
                data["ingested_at"] = "2026-11-08T14:00:00+00:00"
                data.to_csv(raw_dir / f"{name}_raw.csv", index=False)

            cleaned = CleanDataPipeline(raw_dir=raw_dir).clean_market_prices()
            configured_spot = cleaned.loc[cleaned["symbol"].isin(("XAUUSD", "XAGUSD"))]
            prior = configured_spot.loc[configured_spot["trade_date"].eq("2026-11-05")].reset_index(drop=True)
            incoming = configured_spot.reset_index(drop=True)
            merged, additions = WarehouseLoader._reconcile_market_history(
                prior.loc[:, list(MARKET_COLUMNS)], incoming.loc[:, list(MARKET_COLUMNS)])
            self.assertEqual(len(additions), 2)
            self.assertEqual(merged["trade_date"].astype(str).max(), "2026-11-08")

            snapshot = validate_snapshot(
                merged, snapshot_id="synthetic-phase25-e2e:",
                read_started_at_utc="2026-11-08T14:30:00+00:00",
                read_finished_at_utc="2026-11-08T14:30:01+00:00",
                expected_symbols=("XAUUSD", "XAGUSD"),
            )
            ledger = root / "must-remain-absent.sqlite"
            dry_run = forecast_once(
                commit=False, protocol_path=DEFAULT_PROTOCOL, ledger_path=ledger,
                reader=lambda: snapshot,
                now=lambda: pd.Timestamp("2026-11-08T15:00:00Z").to_pydatetime())
            self.assertEqual(dry_run["status"], "DRY_RUN_READY")
            self.assertEqual(dry_run["prospective_candidate_count"], 1)
            self.assertEqual(dry_run["forecast_commit_eligible_count"], 0)
            self.assertFalse(dry_run["target_query_performed"])
            self.assertFalse(dry_run["forecast_committed"])
            self.assertFalse(ledger.exists())

            blocked_commit = forecast_once(
                commit=True, protocol_path=DEFAULT_PROTOCOL, ledger_path=ledger,
                reader=lambda: snapshot,
                now=lambda: pd.Timestamp("2026-11-08T15:00:00Z").to_pydatetime())
            self.assertEqual(blocked_commit["status"], "BLOCKED_NEW_OBSERVATIONS_OR_CLOCKS")
            self.assertEqual(blocked_commit["commit_blocked_reason"],
                             "SOURCE_BAR_COMPLETION_CLOCK_UNVERIFIED")
            self.assertFalse(blocked_commit["target_query_performed"])
            self.assertFalse(blocked_commit["forecast_committed"])
            self.assertFalse(ledger.exists())


if __name__ == "__main__":
    unittest.main()
