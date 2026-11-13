import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from quant.eda.prospective_features import (
    PROTOCOL_ID,
    PROTOCOL_VERSION,
    _append_event,
    _fit_development_model,
    _rolling_values,
    _sha,
    _source_use_authorized,
    _source_use_block,
    _validate_protocol_ledger,
    evaluate_once,
    mature_once,
    observe_once,
)


def source_rows(count=320):
    idx = np.arange(count, dtype=float)
    returns = 0.006 * np.sin(idx * 0.29) + 0.003 * np.cos(idx * 0.13)
    close = 1900.0 * np.exp(np.cumsum(returns))
    volume = 100_000 + (idx.astype(int) * 131) % 18_000 + (idx.astype(int) % 7) * 971
    return pd.DataFrame({
        "trade_date": pd.date_range("2025-01-01", periods=count, freq="B"),
        "symbol": "XAUUSD",
        "close": close,
        "price_status": "observed",
        "ohlc_valid": True,
        "volume": volume.astype(int),
        "volume_status": "observed",
        "source": "tradingview",
        "source_timestamp_th": "test-date-label",
        "ingested_at": "2026-11-01T00:00:00+00:00",
        "provider_timestamp_raw": "test-only",
        "provider_symbol": "OANDA:XAUUSD",
        "source_exchange": "OANDA",
        "source_interval": "1d",
    })


class ProspectiveFeatureTests(unittest.TestCase):
    def test_source_use_gate_requires_scoped_hash_verified_authorization(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            authorization_path = root / "authorization.json"
            self.assertEqual(_source_use_block(authorization_path)["status"], "BLOCKED_SOURCE_RIGHTS")
            evidence_path = root / "permission.txt"
            evidence_path.write_text("written permission for scoped ML use", encoding="utf-8")
            import hashlib
            authorization_path.write_text(json.dumps({
                "status": "AUTHORIZED", "review_status": "APPROVED", "reviewed_by": "reviewer",
                "reviewed_at": "2026-11-12T00:00:00Z",
                "source": "tradingview", "instrument": "XAUUSD",
                "permitted_uses": ["machine_learning_training", "machine_learning_testing"],
                "protocol_id": PROTOCOL_ID, "protocol_sha256": "frozen-protocol-hash",
                "evidence_path": evidence_path.name,
                "evidence_sha256": hashlib.sha256(evidence_path.read_bytes()).hexdigest(),
                "reviewed_evidence_sha256": hashlib.sha256(evidence_path.read_bytes()).hexdigest(),
            }), encoding="utf-8")
            self.assertTrue(_source_use_authorized(authorization_path))
            self.assertTrue(_source_use_authorized(authorization_path, {
                "protocol_id": PROTOCOL_ID, "protocol_sha256": "frozen-protocol-hash",
            }))
            self.assertFalse(_source_use_authorized(authorization_path, {
                "protocol_id": PROTOCOL_ID, "protocol_sha256": "different-protocol-hash",
            }))
            authorization = json.loads(authorization_path.read_text(encoding="utf-8"))
            authorization.pop("review_status")
            authorization_path.write_text(json.dumps(authorization), encoding="utf-8")
            self.assertFalse(_source_use_authorized(authorization_path))
            authorization["review_status"] = "APPROVED"
            authorization_path.write_text(json.dumps(authorization), encoding="utf-8")
            evidence_path.write_text("changed", encoding="utf-8")
            self.assertFalse(_source_use_authorized(authorization_path))

    def test_features_at_origin_do_not_change_when_future_rows_are_added(self):
        rows = source_rows()
        before = _rolling_values(rows)
        future = source_rows(count=321)
        after = _rolling_values(future)
        for key in ("ewma_variance", "rv20", "volume_surprise"):
            self.assertEqual(before[key][-1], after[key][-2])

    def test_development_fit_uses_only_targets_ending_at_frozen_cutoff(self):
        rows = source_rows()
        cutoff = rows.trade_date.iloc[280].strftime("%Y-%m-%d")
        model = _fit_development_model(rows, cutoff)
        self.assertGreaterEqual(model["training_origin_count"], 250)
        self.assertLess(model["training_last_origin"], cutoff)
        self.assertEqual(model["training_target_end_date"], cutoff)
        self.assertEqual(len(model["beta"]), 2)
        self.assertEqual(len(model["training_data_sha256"]), 64)

    def test_prospective_ledger_is_idempotent_hash_chained_and_detects_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            first = _append_event(path, {"event_type": "feature_forecast", "origin_trade_date": "2026-12-01"},
                                 unique_key="forecast:2026-12-01")
            replay = _append_event(path, {"event_type": "feature_forecast", "origin_trade_date": "2026-12-01"},
                                   unique_key="forecast:2026-12-01")
            self.assertEqual(first["event_sha256"], replay["event_sha256"])
            self.assertEqual(len(path.read_text().splitlines()), 1)
            with self.assertRaisesRegex(ValueError, "conflicting payload"):
                _append_event(path, {"event_type": "feature_forecast", "origin_trade_date": "2026-12-01",
                                     "candidate_variance": 2.0}, unique_key="forecast:2026-12-01")
            record = json.loads(path.read_text())
            record["origin_trade_date"] = "2026-12-02"
            path.write_text(json.dumps(record) + "\n")
            with self.assertRaisesRegex(ValueError, "ledger hash mismatch"):
                _append_event(path, {"event_type": "target_matured"})

    def test_evaluation_is_blocked_without_source_authorization(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            module = Path(__import__("quant.eda.prospective_features", fromlist=["__file__"]).__file__)
            transform = module.with_name("features") / "registry.py"
            protocol = {
                "protocol_id": PROTOCOL_ID,
                "protocol_version": PROTOCOL_VERSION,
                "implementation_sha256": __import__("hashlib").sha256(module.read_bytes()).hexdigest(),
                "transform_sha256": __import__("hashlib").sha256(transform.read_bytes()).hexdigest(),
                "evaluation": {"sample_size": 252},
            }
            protocol["protocol_sha256"] = _sha(protocol)
            protocol_path = root / "protocol.json"
            protocol_path.write_text(json.dumps(protocol))
            ledger_path = root / "events.jsonl"
            _append_event(ledger_path, {"event_type": "feature_forecast", "origin_trade_date": "2026-12-01",
                                        "protocol_sha256": protocol["protocol_sha256"],
                                        "forecasts": {"baseline_variance": 0.01, "candidate_variance": 0.02}})
            _append_event(ledger_path, {"event_type": "target_matured", "origin_trade_date": "2026-12-01",
                                        "target_trade_date": "2026-12-02", "target_squared_return": 0.001,
                                        "protocol_sha256": protocol["protocol_sha256"]})
            result = evaluate_once(protocol_path, ledger_path)
            self.assertEqual(result["status"], "BLOCKED_SOURCE_RIGHTS")
            self.assertFalse(result["scores_computed"])

    def test_evaluation_rejects_target_from_another_protocol(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            module = Path(__import__("quant.eda.prospective_features", fromlist=["__file__"]).__file__)
            transform = module.with_name("features") / "registry.py"
            protocol = {
                "protocol_id": PROTOCOL_ID,
                "protocol_version": PROTOCOL_VERSION,
                "implementation_sha256": __import__("hashlib").sha256(module.read_bytes()).hexdigest(),
                "transform_sha256": __import__("hashlib").sha256(transform.read_bytes()).hexdigest(),
                "evaluation": {"sample_size": 252},
            }
            protocol["protocol_sha256"] = _sha(protocol)
            protocol_path = root / "protocol.json"
            protocol_path.write_text(json.dumps(protocol))
            ledger_path = root / "events.jsonl"
            _append_event(ledger_path, {"event_type": "target_matured", "origin_trade_date": "2026-12-01",
                                        "target_trade_date": "2026-12-02", "target_squared_return": 0.001,
                                        "protocol_sha256": "different-protocol"})
            with self.assertRaisesRegex(ValueError, "protocol hash does not match"):
                evaluate_once(protocol_path, ledger_path)

    def test_evaluation_refuses_an_invalidated_origin(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            module = Path(__import__("quant.eda.prospective_features", fromlist=["__file__"]).__file__)
            transform = module.with_name("features") / "registry.py"
            protocol = {
                "protocol_id": PROTOCOL_ID,
                "protocol_version": PROTOCOL_VERSION,
                "implementation_sha256": __import__("hashlib").sha256(module.read_bytes()).hexdigest(),
                "transform_sha256": __import__("hashlib").sha256(transform.read_bytes()).hexdigest(),
                "evaluation": {"sample_size": 252},
            }
            protocol["protocol_sha256"] = _sha(protocol)
            protocol_path = root / "protocol.json"
            protocol_path.write_text(json.dumps(protocol))
            ledger_path = root / "events.jsonl"
            _append_event(ledger_path, {"event_type": "origin_invalidated", "origin_trade_date": "2026-12-01",
                                        "protocol_sha256": protocol["protocol_sha256"]})
            result = evaluate_once(protocol_path, ledger_path)
            self.assertEqual(result["status"], "PROTOCOL_INVALIDATED")
            self.assertFalse(result["scores_computed"])

    def test_shared_ledger_gate_rejects_duplicate_models_and_post_evaluation_writes(self):
        protocol = {"protocol_sha256": "protocol-test"}
        with self.assertRaisesRegex(ValueError, "multiple model_fit"):
            _validate_protocol_ledger([
                {"event_type": "model_fit", "protocol_sha256": "protocol-test"},
                {"event_type": "model_fit", "protocol_sha256": "protocol-test"},
            ], protocol)
        with self.assertRaisesRegex(ValueError, "already frozen"):
            _validate_protocol_ledger([
                {"event_type": "evaluation_complete", "protocol_sha256": "protocol-test"},
            ], protocol)

    def test_completed_result_is_blocked_without_source_authorization(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            module = Path(__import__("quant.eda.prospective_features", fromlist=["__file__"]).__file__)
            transform = module.with_name("features") / "registry.py"
            protocol = {
                "protocol_id": PROTOCOL_ID,
                "protocol_version": PROTOCOL_VERSION,
                "implementation_sha256": __import__("hashlib").sha256(module.read_bytes()).hexdigest(),
                "transform_sha256": __import__("hashlib").sha256(transform.read_bytes()).hexdigest(),
                "evaluation": {"sample_size": 252},
            }
            protocol["protocol_sha256"] = _sha(protocol)
            protocol_path = root / "protocol.json"
            protocol_path.write_text(json.dumps(protocol))
            ledger_path = root / "events.jsonl"
            _append_event(ledger_path, {"event_type": "evaluation_complete",
                                        "protocol_sha256": protocol["protocol_sha256"],
                                        "result": {"sample_size": 252}},
                          unique_key="evaluation_complete")
            before = ledger_path.read_bytes()
            for result in (observe_once(protocol_path=protocol_path, ledger_path=ledger_path),
                           mature_once(protocol_path=protocol_path, ledger_path=ledger_path),
                           evaluate_once(protocol_path=protocol_path, ledger_path=ledger_path)):
                self.assertEqual(result["status"], "BLOCKED_SOURCE_RIGHTS")
                self.assertFalse(result["database_read"])
                self.assertFalse(result["ledger_write"])
            self.assertEqual(ledger_path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
