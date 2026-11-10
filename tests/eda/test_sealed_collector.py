from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from quant.eda.acquisition.sealed_collector import collect_sealed_batch
from quant.eda.acquisition.contracts import EvidenceClaim, sign_evidence_claim
from quant.eda.forward import create_precommit_protocol, write_precommit_protocol_once

TEST_REVIEWER_KEY_ID = "phase13-test-reviewer"
TEST_REVIEWER_SECRET = "test-only-secret-do-not-use-in-production"


def digest(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode()
    return hashlib.sha256(data).hexdigest()


def protocol(root: Path) -> dict:
    claims = {}
    for name in ("source_id", "instrument_id", "clock_semantics", "session_calendar", "revision_policy", "rights"):
        source_path = root / f"source-evidence-{name}.txt"
        source_path.write_bytes(f"synthetic test evidence: {name}".encode())
        claim = EvidenceClaim(
            "INDEPENDENT_AUDIT", str(source_path), digest(source_path.read_bytes()),
            value=("fixture-feed" if name == "source_id" else "TEST:USD" if name == "instrument_id" else f"fixture {name}"),
            reviewed_by="synthetic test reviewer", issuer="synthetic fixture issuer",
            retrieved_at="2026-11-06T12:00:00Z", evidence_type="TEST_FIXTURE",
            validity_start="2020-01-01T00:00:00Z", validity_end="2030-01-01T00:00:00Z",
            coverage_start="2024-01-01T00:00:00Z", coverage_end="2028-01-01T00:00:00Z",
            confidence=1.0)
        claims[name] = sign_evidence_claim(claim, reviewer_key_id=TEST_REVIEWER_KEY_ID,
                                           secret=TEST_REVIEWER_SECRET)
    value = create_precommit_protocol(
        development_cutoff="2026-01-01T00:00:00Z",
        precommitted_at="2026-01-01T00:30:00Z",
        source_id="fixture-feed", instrument_id="TEST:USD", horizons=[1, 3],
        development_input_sha256=digest("dev"), code_sha256=digest("code"),
        feature_catalog_sha256=digest("features"), scoring_config_sha256=digest("config"),
        source_identity_status="VERIFIED",
        source_identity_evidence_sha256=digest("fixture evidence"),
        source_identity_evidence_ref="synthetic-fixture://source",
        source_evidence_claims=claims,
        untouched_governance_status="PRECOMMITTED_AND_SEALED",
        minimum_targets_per_horizon=50,
    )
    write_precommit_protocol_once(root / "precommit_protocol.json", value)
    return value


def bars(n: int = 3) -> pd.DataFrame:
    starts = pd.date_range("2026-01-02T00:00:00Z", periods=n, freq="h")
    return pd.DataFrame({
        "source_id": "fixture-feed", "instrument_id": "TEST:USD",
        "bar_start": starts, "bar_end": starts + pd.Timedelta(hours=1),
        "bar_completed_at": starts + pd.Timedelta(hours=1),
        "available_at": starts + pd.Timedelta(hours=1, minutes=1),
        "ingested_at": starts + pd.Timedelta(hours=1, minutes=2),
        "is_complete": True, "revision_id": [f"r{i}" for i in range(n)],
        "close": [1800.0 + i for i in range(n)],
        "private_label_canary": ["do-not-render"] * n,
    })


class SealedCollectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._review_dir = tempfile.TemporaryDirectory()
        policy = Path(cls._review_dir.name) / "reviewers.json"
        policy.write_text(json.dumps({"reviewers": {TEST_REVIEWER_KEY_ID: TEST_REVIEWER_SECRET}}))
        cls._review_env = patch.dict(os.environ, {"QUANT_TRUSTED_REVIEWERS_FILE": str(policy)})
        cls._review_env.start()
        cls.addClassCleanup(cls._review_env.stop)
        cls.addClassCleanup(cls._review_dir.cleanup)
    def test_exact_raw_response_is_content_addressed_and_forward_batch_remains_sealed(self):
        raw = b'{"synthetic":true,"raw_response":"fixture only"}'
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            frozen = protocol(root)
            result = collect_sealed_batch(root, bars(), frozen, raw_response=raw,
                                          captured_at="2026-01-03T00:00:00Z")
            stored = root / result["raw_object"]
            self.assertEqual(stored.read_bytes(), raw)
            self.assertEqual(result["raw_response_sha256"], digest(raw))
            batch = root / result["batch_directory"]
            manifest = json.loads((batch / "manifest.json").read_text())
            self.assertEqual(manifest["raw_response_sha256"], digest(raw))
            self.assertEqual(manifest["status"], "SEALED_UNSCORED")
            rendered = json.dumps(result) + json.dumps(manifest)
            self.assertNotIn("do-not-render", rendered)
            self.assertNotIn("1800.0", rendered)

    def test_ingestion_must_be_strictly_monotonic(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            frozen = protocol(root)
            nonmonotone = bars()
            nonmonotone.loc[1, "ingested_at"] = nonmonotone.loc[0, "ingested_at"]
            with self.assertRaisesRegex(ValueError, "strictly increasing"):
                collect_sealed_batch(root, nonmonotone, frozen, raw_response=b"fixture",
                                     captured_at="2026-01-03T00:00:00Z")
            self.assertEqual(list((root / "raw").rglob("*.bin")), [])

    def test_ingestion_must_append_after_previous_batch(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            frozen = protocol(root)
            collect_sealed_batch(root, bars(), frozen, raw_response=b"first",
                                 captured_at="2026-01-03T00:00:00Z")
            later = bars()
            for column in ("bar_start", "bar_end", "bar_completed_at", "available_at", "ingested_at"):
                later[column] = pd.to_datetime(later[column], utc=True) + pd.Timedelta(days=1)
            # Bars are chronologically later, but their ingestion clock is earlier.
            later["ingested_at"] -= pd.Timedelta(days=1)
            with self.assertRaisesRegex(ValueError, "append strictly after"):
                collect_sealed_batch(root, later, frozen, raw_response=b"second",
                                     captured_at="2026-01-04T00:00:00Z")

    def test_append_failure_leaves_only_unreferenced_immutable_raw_object(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            frozen = protocol(root)
            raw = b"synthetic raw capture"
            with patch("quant.eda.acquisition.sealed_collector.append_forward_batch",
                       side_effect=RuntimeError("simulated crash before batch commit")):
                with self.assertRaisesRegex(RuntimeError, "simulated crash"):
                    collect_sealed_batch(root, bars(), frozen, raw_response=raw,
                                         captured_at="2026-01-03T00:00:00Z")
            objects = list((root / "raw").rglob("*.bin"))
            self.assertEqual(len(objects), 1)
            self.assertEqual(objects[0].read_bytes(), raw)
            self.assertEqual(list(root.glob("batch-*/manifest.json")), [])
            # Replaying after crash safely reuses the content-addressed object.
            result = collect_sealed_batch(root, bars(), frozen, raw_response=raw,
                                          captured_at="2026-01-03T00:00:00Z")
            self.assertEqual(len(list((root / "raw").rglob("*.bin"))), 1)
            self.assertEqual(result["status"], "SEALED_UNSCORED")

    def test_existing_raw_object_tampering_is_detected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            frozen = protocol(root)
            raw = b"synthetic raw capture"
            result = collect_sealed_batch(root, bars(), frozen, raw_response=raw,
                                          captured_at="2026-01-03T00:00:00Z")
            (root / result["raw_object"]).write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "corrupt"):
                collect_sealed_batch(root, bars(3).assign(
                    bar_start=pd.date_range("2026-01-03T00:00:00Z", periods=3, freq="h"),
                    bar_end=pd.date_range("2026-01-03T01:00:00Z", periods=3, freq="h"),
                    bar_completed_at=pd.date_range("2026-01-03T01:00:00Z", periods=3, freq="h"),
                    available_at=pd.date_range("2026-01-03T01:01:00Z", periods=3, freq="h"),
                    ingested_at=pd.date_range("2026-01-03T01:02:00Z", periods=3, freq="h")),
                    frozen, raw_response=raw, captured_at="2026-01-04T00:00:00Z")


if __name__ == "__main__":
    unittest.main()
