import json
from pathlib import Path
import tempfile
import unittest
from datetime import date, timedelta
from unittest.mock import patch

from quant.eda.features.incremental_ledger import (
    FeatureLedgerError,
    _canonical_bytes,
    _sha,
    _read_and_validate,
    append_snapshot_artifact,
    sync_snapshot_ledger,
)
import quant.eda.features.incremental_ledger as ledger_module


def snapshot_artifact(last_date="2026-11-05", dependency_hash="deps-a", value=0.07):
    end = date.fromisoformat(last_date)
    dependencies = [
        {"trade_date": (end - timedelta(days=20 - index)).isoformat(), "close": 2000 + index,
         "fixture_revision": dependency_hash}
        for index in range(21)
    ]
    return {
        "feature_id": "xauusd_snapshot_realized_volatility_20",
        "last_dependency_date": last_date,
        "dependency_sha256": _sha(dependencies),
        "feature_value": value,
        "database_snapshot_id": "snapshot-test",
        "feature_available_at": "2026-11-12T12:00:00+00:00",
        "implementation_sha256": "implementation-test",
        "transform_sha256": "transform-test",
        "dependencies": dependencies,
    }


class IncrementalFeatureLedgerTests(unittest.TestCase):
    def test_appends_new_snapshots_and_suppresses_exact_replays(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = Path(directory) / "features.jsonl"
            first = append_snapshot_artifact(snapshot_artifact(), ledger)
            replay = append_snapshot_artifact(snapshot_artifact(), ledger)
            next_feature = append_snapshot_artifact(
                snapshot_artifact("2026-11-16", "deps-b", 0.08), ledger)
            self.assertEqual(first["status"], "FEATURE_APPENDED")
            self.assertEqual(replay["status"], "IDEMPOTENT_REPLAY")
            self.assertEqual(first["event_sha256"], replay["event_sha256"])
            self.assertEqual(next_feature["status"], "FEATURE_APPENDED")
            events = _read_and_validate(ledger)
            self.assertEqual(len(events), 2)
            self.assertEqual([event["sequence"] for event in events], [1, 2])

    def test_same_date_dependency_change_is_recorded_as_revision_without_rewrite(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = Path(directory) / "features.jsonl"
            append_snapshot_artifact(snapshot_artifact(), ledger)
            revision = append_snapshot_artifact(snapshot_artifact(dependency_hash="deps-revised"), ledger)
            self.assertEqual(revision["status"], "REVISION_RECORDED")
            events = _read_and_validate(ledger)
            self.assertEqual(len(events), 2)
            self.assertNotEqual(events[0]["dependency_sha256"], events[1]["dependency_sha256"])
            self.assertEqual(events[1]["prior_dependency_hashes_same_date"],
                             [events[0]["dependency_sha256"]])

    def test_same_inputs_with_new_transform_are_not_suppressed_as_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = Path(directory) / "features.jsonl"
            first = snapshot_artifact()
            append_snapshot_artifact(first, ledger)
            changed_code = {**first, "transform_sha256": "new-transform"}
            result = append_snapshot_artifact(changed_code, ledger)
            self.assertEqual(result["status"], "REVISION_RECORDED")
            events = _read_and_validate(ledger)
            self.assertEqual(events[1]["event_type"], "feature_recomputation_observed")

    def test_rejects_dependency_hash_or_last_date_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = Path(directory) / "features.jsonl"
            wrong_hash = snapshot_artifact()
            wrong_hash["dependency_sha256"] = "0" * 64
            with self.assertRaisesRegex(FeatureLedgerError, "dependency hash"):
                append_snapshot_artifact(wrong_hash, ledger)
            wrong_date = snapshot_artifact()
            wrong_date["last_dependency_date"] = "2026-11-06"
            with self.assertRaisesRegex(FeatureLedgerError, "final dependency row"):
                append_snapshot_artifact(wrong_date, ledger)

    def test_rejects_noncanonical_dependency_dates_and_negative_volatility(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = Path(directory) / "features.jsonl"
            noncanonical = snapshot_artifact()
            noncanonical["dependencies"][0]["trade_date"] = "20261016"
            noncanonical["dependency_sha256"] = _sha(noncanonical["dependencies"])
            with self.assertRaisesRegex(FeatureLedgerError, "canonical"):
                append_snapshot_artifact(noncanonical, ledger)
            negative = snapshot_artifact(value=-0.1)
            with self.assertRaisesRegex(FeatureLedgerError, "nonnegative"):
                append_snapshot_artifact(negative, ledger)

    def test_sync_appends_only_verified_suffix_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "mounted.jsonl"
            destination = root / "research.jsonl"
            append_snapshot_artifact(snapshot_artifact(), source)
            self.assertEqual(sync_snapshot_ledger(source, destination)["copied_events"], 1)
            append_snapshot_artifact(snapshot_artifact("2026-11-16", "next"), source)
            synced = sync_snapshot_ledger(source, destination)
            self.assertEqual(synced["copied_events"], 1)
            self.assertEqual(synced["event_count"], 2)
            self.assertEqual(sync_snapshot_ledger(source, destination)["status"], "IDEMPOTENT_SYNC")
            self.assertEqual(len(_read_and_validate(destination)), 2)

    def test_sync_refuses_diverged_ledgers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "mounted.jsonl"
            destination = root / "research.jsonl"
            append_snapshot_artifact(snapshot_artifact(), source)
            append_snapshot_artifact(snapshot_artifact(value=0.08), destination)
            with self.assertRaisesRegex(FeatureLedgerError, "diverged"):
                sync_snapshot_ledger(source, destination)

    def test_missing_source_is_noop_only_when_research_history_is_empty(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "not-yet-created.jsonl"
            destination = root / "research.jsonl"
            self.assertEqual(sync_snapshot_ledger(source, destination)["status"],
                             "NO_SOURCE_LEDGER")
            append_snapshot_artifact(snapshot_artifact(), destination)
            with self.assertRaisesRegex(FeatureLedgerError, "research history is nonempty"):
                sync_snapshot_ledger(source, destination)

    def test_same_path_sync_still_validates_chain(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = Path(directory) / "features.jsonl"
            append_snapshot_artifact(snapshot_artifact(), ledger)
            self.assertEqual(sync_snapshot_ledger(ledger, ledger)["event_count"], 1)
            ledger.write_bytes(ledger.read_bytes().rstrip(b"\n"))
            with self.assertRaisesRegex(FeatureLedgerError, "unterminated"):
                sync_snapshot_ledger(ledger, ledger)

    def test_generic_sync_accepts_the_frozen_prospective_ledger_envelope(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "prospective.jsonl"
            destination = root / "research.jsonl"
            event = {
                "sequence": 1,
                "previous_event_sha256": "0" * 64,
                "event_type": "feature_forecast",
                "origin_trade_date": "2026-11-13",
                "protocol_sha256": "frozen-test-protocol",
            }
            event["event_sha256"] = _sha(event)
            source.write_bytes(_canonical_bytes(event) + b"\n")
            result = sync_snapshot_ledger(source, destination)
            self.assertEqual(result["status"], "LEDGER_SYNCED")
            self.assertEqual(destination.read_bytes(), source.read_bytes())

    def test_rejects_unterminated_records(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = Path(directory) / "features.jsonl"
            append_snapshot_artifact(snapshot_artifact(), ledger)
            ledger.write_bytes(ledger.read_bytes().rstrip(b"\n"))
            with self.assertRaisesRegex(FeatureLedgerError, "unterminated"):
                append_snapshot_artifact(snapshot_artifact("2026-11-16", "next"), ledger)

    def test_short_append_rolls_back_to_original_file_size(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = Path(directory) / "features.jsonl"
            real_write = ledger_module.os.write
            calls = 0

            def partial_then_fail(descriptor, payload):
                nonlocal calls
                calls += 1
                if calls == 1:
                    return real_write(descriptor, payload[:8])
                raise OSError("simulated short write")

            with patch.object(ledger_module.os, "write", side_effect=partial_then_fail):
                with self.assertRaisesRegex(OSError, "simulated short write"):
                    append_snapshot_artifact(snapshot_artifact(), ledger)
            self.assertEqual(ledger.read_bytes(), b"")
            self.assertEqual(_read_and_validate(ledger), [])

    def test_sync_short_write_preserves_existing_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "mounted.jsonl"
            destination = root / "research.jsonl"
            append_snapshot_artifact(snapshot_artifact(), source)
            append_snapshot_artifact(snapshot_artifact(), destination)
            append_snapshot_artifact(snapshot_artifact("2026-11-16", "next"), source)
            before = destination.read_bytes()
            real_write = ledger_module.os.write
            calls = 0

            def partial_then_fail(descriptor, payload):
                nonlocal calls
                calls += 1
                if calls == 1:
                    return real_write(descriptor, payload[:8])
                raise OSError("simulated sync short write")

            with patch.object(ledger_module.os, "write", side_effect=partial_then_fail):
                with self.assertRaisesRegex(OSError, "simulated sync short write"):
                    sync_snapshot_ledger(source, destination)
            self.assertEqual(destination.read_bytes(), before)
            self.assertEqual(len(_read_and_validate(destination)), 1)

    def test_rejects_older_snapshot_and_tampered_chain(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = Path(directory) / "features.jsonl"
            append_snapshot_artifact(snapshot_artifact("2026-11-16", "deps-new"), ledger)
            with self.assertRaisesRegex(FeatureLedgerError, "older than the ledger watermark"):
                append_snapshot_artifact(snapshot_artifact(), ledger)
            row = json.loads(ledger.read_text())
            row["snapshot_artifact"]["feature_value"] = 42
            ledger.write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(FeatureLedgerError, "hash mismatch"):
                _read_and_validate(ledger)


if __name__ == "__main__":
    unittest.main()
