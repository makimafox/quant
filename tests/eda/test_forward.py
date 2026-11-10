from __future__ import annotations

import hashlib
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from quant.eda.forward import (
    append_forward_batch,
    audit_forward_batch,
    claim_one_time_unseal,
    create_precommit_protocol,
    forward_collection_status,
    record_one_time_evaluation_outcome,
    verify_precommit_protocol,
    write_precommit_protocol_once,
)
from quant.eda.acquisition.contracts import EvidenceClaim, sign_evidence_claim
from quant.eda.pipeline import run_eda_horizons

TEST_REVIEWER_KEY_ID = "phase13-test-reviewer"
TEST_REVIEWER_SECRET = "test-only-secret-do-not-use-in-production"


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _protocol(**overrides):
    evidence_path = Path(__file__).resolve()
    metadata = {
        "issuer": "synthetic fixture issuer", "retrieved_at": "2026-11-06T12:00:00Z",
        "evidence_type": "TEST_FIXTURE", "validity_start": "2020-01-01T00:00:00Z",
        "validity_end": "2030-01-01T00:00:00Z", "coverage_start": "2024-01-01T00:00:00Z",
        "coverage_end": "2028-01-01T00:00:00Z", "confidence": 1.0,
    }
    evidence_hash = hashlib.sha256(evidence_path.read_bytes()).hexdigest()
    claims = {
        name: sign_evidence_claim(EvidenceClaim(
            "INDEPENDENT_AUDIT", str(evidence_path), evidence_hash,
            value=("fixture-provider:feed-a" if name == "source_id" else "TEST:USD" if name == "instrument_id" else f"fixture {name}"),
            reviewed_by="synthetic test reviewer", **metadata),
            reviewer_key_id=TEST_REVIEWER_KEY_ID, secret=TEST_REVIEWER_SECRET)
        for name in ("source_id", "instrument_id", "clock_semantics", "session_calendar", "revision_policy", "rights")
    }
    options = {
        "development_cutoff": "2026-01-01T00:00:00Z",
        "precommitted_at": "2026-01-01T00:30:00Z",
        "source_id": "fixture-provider:feed-a",
        "instrument_id": "TEST:USD",
        "horizons": [1, 5],
        "development_input_sha256": _digest("development"),
        "code_sha256": _digest("code"),
        "feature_catalog_sha256": _digest("catalog"),
        "scoring_config_sha256": _digest("scoring"),
        "source_identity_status": "VERIFIED",
        "source_identity_evidence_sha256": _digest("synthetic source evidence"),
        "source_identity_evidence_ref": "synthetic-fixture://source-evidence",
        "source_evidence_claims": claims,
        "untouched_governance_status": "PRECOMMITTED_AND_SEALED",
    }
    options.update(overrides)
    if overrides.get("source_identity_status") == "UNVERIFIED":
        options["source_evidence_claims"] = None
    if overrides.get("source_identity_evidence_claim") is None and overrides.get("source_identity_status") == "VERIFIED":
        options["source_evidence_claims"] = None
    return create_precommit_protocol(**options)


def _bars(rows: int = 16) -> pd.DataFrame:
    starts = pd.date_range("2026-01-02T00:00:00Z", periods=rows, freq="h")
    return pd.DataFrame({
        "source_id": "fixture-provider:feed-a",
        "instrument_id": "TEST:USD",
        "bar_start": starts,
        "bar_end": starts + pd.Timedelta(hours=1),
        "bar_completed_at": starts + pd.Timedelta(hours=1),
        "available_at": starts + pd.Timedelta(hours=1, minutes=1),
        "ingested_at": starts + pd.Timedelta(hours=1, minutes=2),
        "is_complete": True,
        "revision_id": [f"revision-{i}" for i in range(rows)],
        "close": [float(value) for value in range(100, 100 + rows)],
    })


def _prepare_collection_root(root: Path, protocol):
    root.mkdir(parents=True, exist_ok=True)
    write_precommit_protocol_once(root / "precommit_protocol.json", protocol)


def _write_cli_evidence(root: Path, source_id: str) -> Path:
    claims = {}
    for name in ("source_id", "instrument_id", "clock_semantics", "session_calendar", "revision_policy", "rights"):
        evidence_path = root / f"source-evidence-{name}.txt"
        evidence_path.write_bytes(f"synthetic fixture evidence for {name}".encode())
        claim = EvidenceClaim(
            "INDEPENDENT_AUDIT", str(evidence_path), hashlib.sha256(evidence_path.read_bytes()).hexdigest(),
            value=(source_id if name == "source_id" else "TEST:USD" if name == "instrument_id" else f"fixture {name}"),
            reviewed_by="synthetic test reviewer", issuer="synthetic fixture issuer",
            retrieved_at="2026-11-06T12:00:00Z", evidence_type="TEST_FIXTURE",
            validity_start="2020-01-01T00:00:00Z", validity_end="2030-01-01T00:00:00Z",
            coverage_start="2024-01-01T00:00:00Z", coverage_end="2028-01-01T00:00:00Z",
            confidence=1.0)
        claims[name] = sign_evidence_claim(claim, reviewer_key_id=TEST_REVIEWER_KEY_ID,
                                           secret=TEST_REVIEWER_SECRET)
    output = root / "source-evidence.json"
    output.write_text(json.dumps({name: claim.to_dict() for name, claim in claims.items()}, sort_keys=True))
    return output


class ForwardProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._review_dir = tempfile.TemporaryDirectory()
        policy = Path(cls._review_dir.name) / "reviewers.json"
        policy.write_text(json.dumps({"reviewers": {TEST_REVIEWER_KEY_ID: TEST_REVIEWER_SECRET}}))
        cls._review_env = patch.dict(os.environ, {"QUANT_TRUSTED_REVIEWERS_FILE": str(policy)})
        cls._review_env.start()
        cls.addClassCleanup(cls._review_env.stop)
        cls.addClassCleanup(cls._review_dir.cleanup)

    def _make_cli_collection(self, root: Path, development_path: Path, reference_runs: list[dict],
                             collection_name: str) -> tuple[Path, dict]:
        from quant.eda import cli

        bundle_root = root / collection_name
        bundle_root.mkdir()
        cutoff = pd.to_datetime(pd.read_csv(development_path)["trade_date"], utc=True).max()
        references = [str(result["run_dir"]) for result in reference_runs]
        precommit_argv = ["quant-eda", "--input", str(development_path), "--asset", "TEST",
                          "--forward-precommit", "--forward-reference-runs", *references,
                          "--forward-cutoff", cutoff.isoformat(), "--forward-source-id", "synthetic-feed",
                          "--forward-instrument-id", "TEST:USD", "--forward-source-identity-status", "VERIFIED",
                          "--forward-source-evidence-ref", "synthetic-fixture://source-contract",
                          "--forward-source-evidence-sha256", _digest("synthetic source evidence"),
                          "--forward-source-evidence-json", str(_write_cli_evidence(root, "synthetic-feed")),
                          "--forward-governance-status", "PRECOMMITTED_AND_SEALED",
                          "--forward-embargo-native-observations", "2",
                          "--forward-collection-root", str(bundle_root)]
        with patch("sys.argv", precommit_argv), contextlib.redirect_stdout(io.StringIO()):
            cli.main()
        protocol = json.loads((bundle_root / "precommit_protocol.json").read_text())
        committed = pd.Timestamp(protocol["precommitted_at"])
        starts = pd.date_range(max(committed + pd.Timedelta(hours=1), cutoff + pd.Timedelta(hours=1)),
                               periods=18, freq="h")
        bars = pd.DataFrame({
            "source_id": "synthetic-feed", "instrument_id": "TEST:USD",
            "bar_start": starts, "bar_end": starts + pd.Timedelta(hours=1),
            "bar_completed_at": starts + pd.Timedelta(hours=1),
            "available_at": starts + pd.Timedelta(hours=1, minutes=1),
            "ingested_at": starts + pd.Timedelta(hours=1, minutes=2),
            "is_complete": True, "revision_id": [f"synthetic-rev-{i}" for i in range(len(starts))],
            "close": 100 * np.exp(np.cumsum(np.sin(np.arange(len(starts)) / 4) * .001 + .0001)),
        })
        append_forward_batch(bundle_root, bars, protocol, raw_response_sha256=_digest(collection_name),
                             captured_at=starts[-1] + pd.Timedelta(hours=1, minutes=3))
        return bundle_root, protocol

    def test_cli_precommit_append_unseal_scores_once_and_retry_is_rejected(self):
        from quant.eda import cli

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dates = pd.date_range("2020-01-01", periods=260, freq="B", tz="UTC")
            close = 100 * np.exp(np.cumsum(np.sin(np.arange(260) / 4) * .002 + .0002))
            development_path = root / "development.csv"
            pd.DataFrame({"trade_date": dates, "symbol": "TEST", "close": close}).to_csv(development_path, index=False)
            reference_runs = run_eda_horizons(
                __import__("quant.eda.pipeline", fromlist=["EDAConfig"]).EDAConfig(development_path, asset="TEST"),
                root / "reference-runs", [1, 5])
            collection_root, protocol = self._make_cli_collection(root, development_path, reference_runs, "sealed")
            self.assertEqual(protocol["embargo_native_observations"], 2)
            reference_args = [str(result["run_dir"]) for result in reference_runs]
            unseal_args = ["quant-eda", "--input", str(development_path), "--asset", "TEST",
                           "--horizons", "1", "5", "--forward-unseal-once",
                           "--forward-collection-root", str(collection_root),
                           "--forward-protocol", str(collection_root / "precommit_protocol.json"),
                           "--forward-reference-runs", *reference_args,
                           "--unseal-token", protocol["protocol_sha256"],
                           "--output-root", str(root / "scored-runs")]
            with patch("sys.argv", unseal_args), contextlib.redirect_stdout(io.StringIO()):
                cli.main()
            outcome = json.loads((collection_root / "unseal-outcome.json").read_text())
            self.assertEqual(outcome["outcome"], "SCORED_ONCE")
            self.assertEqual(set(outcome), {"schema_version", "outcome", "protocol_sha256",
                                             "result_manifest_sha256", "failure_code",
                                             "performance_visibility", "outcome_sha256"})
            score_runs = sorted((root / "scored-runs").iterdir())
            self.assertEqual(len(score_runs), 2)
            for run_dir in score_runs:
                evaluation = json.loads((run_dir / "evaluation.json").read_text())
                self.assertEqual(evaluation["external_holdout"]["status"], "ONE_TIME_DIAGNOSTIC_SCORED")
                self.assertEqual(evaluation["external_holdout"]["protocol_sha256"], protocol["protocol_sha256"])
                self.assertEqual(evaluation["external_holdout"]["embargo_native_observations"], 2)
                self.assertTrue(all(item.get("embargoed_native_origin_rows") == 2
                                    for item in evaluation["external_holdout"]["features"]))
                manifest = json.loads((run_dir / "manifest.json").read_text())
                self.assertEqual(manifest["sealed_forward_evaluation"]["status"], "ONE_TIME_DIAGNOSTIC")
                self.assertEqual(manifest["sealed_forward_evaluation"]["embargo_native_observations"], 2)
            before_retry = (collection_root / "unseal-outcome.json").read_bytes()
            with patch("sys.argv", unseal_args), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, "not eligible"):
                    cli.main()
            self.assertEqual((collection_root / "unseal-outcome.json").read_bytes(), before_retry)
            self.assertEqual(len(list((root / "scored-runs").iterdir())), 2)

            failed_root, failed_protocol = self._make_cli_collection(root, development_path, reference_runs, "failed-sealed")
            failed_args = ["quant-eda", "--input", str(development_path), "--asset", "TEST",
                           "--horizons", "1", "5", "--forward-unseal-once",
                           "--forward-collection-root", str(failed_root),
                           "--forward-protocol", str(failed_root / "precommit_protocol.json"),
                           "--forward-reference-runs", *reference_args,
                           "--unseal-token", failed_protocol["protocol_sha256"],
                           "--output-root", str(root / "failed-scored-runs")]
            with patch("sys.argv", failed_args), patch("quant.eda.pipeline._run_eda_impl",
                                                       side_effect=RuntimeError("synthetic scoring failure")), \
                    contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "synthetic scoring failure"):
                    cli.main()
            failed_outcome = json.loads((failed_root / "unseal-outcome.json").read_text())
            self.assertEqual(failed_outcome["outcome"], "FAILED_CONSUMED")
            self.assertEqual(failed_outcome["failure_code"], "RuntimeError")
            with patch("sys.argv", failed_args), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, "not eligible"):
                    cli.main()

    def test_forward_status_cli_exposes_safe_counts(self):
        from quant.eda import cli
        protocol = _protocol(source_identity_status="UNVERIFIED", source_identity_evidence_ref=None,
                            source_identity_evidence_sha256=None,
                            untouched_governance_status="UNVERIFIED")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _prepare_collection_root(root, protocol)
            protocol_path = root / "precommit_protocol.json"
            with patch("sys.argv", ["quant-eda", "--forward-status", "--forward-collection-root", str(root),
                                    "--forward-protocol", str(protocol_path)]), patch("builtins.print") as output:
                cli.main()
            payload = json.loads(output.call_args.args[0])
            self.assertEqual(payload["event"], "forward_status")
            self.assertEqual(payload["status"], "BLOCKED")
            self.assertNotIn("performance", payload)

    def test_protocol_freezes_inputs_horizons_and_one_time_policy(self):
        protocol = _protocol()
        verify_precommit_protocol(protocol)
        self.assertEqual(protocol["horizons_native_observations"], [1, 5])
        self.assertEqual(protocol["minimum_contiguous_bars_by_horizon"], {"1": 11, "5": 15})
        self.assertEqual(protocol["performance_visibility"], "PROHIBITED_UNTIL_ONE_TIME_UNSEAL")
        self.assertIn("not a power calculation", protocol["sample_sufficiency_rationale"])
        modified = dict(protocol)
        modified["horizons_native_observations"] = [1]
        with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
            verify_precommit_protocol(modified)

    def test_protocol_is_write_once(self):
        protocol = _protocol()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "protocol.json"
            write_precommit_protocol_once(path, protocol)
            with self.assertRaisesRegex(FileExistsError, "already exists"):
                write_precommit_protocol_once(path, protocol)
            self.assertEqual(json.loads(path.read_text()), protocol)

    def test_verified_status_string_without_a_signed_artifact_cannot_upgrade_protocol(self):
        protocol = _protocol(source_identity_evidence_claim=None,
                             source_identity_status="VERIFIED",
                             source_identity_evidence_ref="synthetic-fixture://source",
                             source_identity_evidence_sha256=_digest("fake"))
        self.assertEqual(protocol["source_identity_status"], "UNVERIFIED")

    def test_rehashed_protocol_cannot_forge_status_or_change_signed_evidence(self):
        def resign_container(value):
            body = {key: item for key, item in value.items() if key != "protocol_sha256"}
            value["protocol_sha256"] = hashlib.sha256(json.dumps(
                body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

        forged_status = _protocol(source_identity_status="UNVERIFIED", source_evidence_claims=None)
        forged_status["source_identity_status"] = "VERIFIED"
        resign_container(forged_status)
        with self.assertRaisesRegex(ValueError, "evidence claims are unverified"):
            verify_precommit_protocol(forged_status)

        changed_claim = _protocol()
        changed_claim["source_evidence_claims"]["rights"]["value"] = "approved without review"
        resign_container(changed_claim)
        with self.assertRaisesRegex(ValueError, "reviewer"):
            verify_precommit_protocol(changed_claim)

    def test_signed_claim_without_externally_configured_trust_root_stays_blocked(self):
        with patch.dict(os.environ, {"QUANT_TRUSTED_REVIEWERS_FILE": ""}):
            protocol = _protocol()
        self.assertEqual(protocol["source_identity_status"], "UNVERIFIED")

    def test_batch_audit_uses_safe_metadata_only_and_returns_no_prices_or_metrics(self):
        protocol = _protocol()
        records = _bars()
        records.loc[0, "close"] = 987654321.12345
        records["sensitive_target_canary"] = "do-not-summarize"
        audit = audit_forward_batch(records, protocol, raw_response_sha256=_digest("response"),
                                    captured_at="2026-01-03T00:00:00Z")
        self.assertEqual(audit["status"], "ACCEPTED_FOR_SEALED_COLLECTION")
        self.assertEqual(audit["rows_received"], len(records))
        self.assertNotIn("close", audit)
        self.assertNotIn("sensitive_target_canary", json.dumps(audit))
        self.assertNotIn("987654321.12345", json.dumps(audit))
        self.assertEqual(audit["performance_visibility"], "PROHIBITED_UNTIL_ONE_TIME_UNSEAL")

    def test_default_source_and_governance_states_fail_closed(self):
        protocol = _protocol(source_identity_status="UNVERIFIED",
                             source_identity_evidence_sha256=None,
                             untouched_governance_status="UNVERIFIED")
        audit = audit_forward_batch(_bars(), protocol, raw_response_sha256=_digest("response"),
                                    captured_at="2026-01-03T00:00:00Z")
        self.assertEqual(audit["status"], "REJECTED")
        self.assertTrue(any("source identity" in reason for reason in audit["blocking_reasons"]))
        self.assertTrue(any("governance" in reason for reason in audit["blocking_reasons"]))

    def test_prior_or_internal_bars_are_rejected(self):
        records = _bars()
        records.loc[0, "bar_start"] = pd.Timestamp("2026-01-01T00:00:00Z")
        audit = audit_forward_batch(records, _protocol(), raw_response_sha256=_digest("response"),
                                    captured_at="2026-01-03T00:00:00Z")
        self.assertEqual(audit["status"], "REJECTED")
        self.assertIn("not strictly later", " ".join(audit["blocking_reasons"]))

    def test_bars_completed_before_protocol_commit_are_not_forward_holdout(self):
        records = _bars()
        records.loc[0, "bar_completed_at"] = pd.Timestamp("2025-12-31T23:00:00Z")
        records.loc[0, "available_at"] = pd.Timestamp("2026-01-02T01:01:00Z")
        records.loc[0, "ingested_at"] = pd.Timestamp("2026-01-02T01:02:00Z")
        audit = audit_forward_batch(records, _protocol(), raw_response_sha256=_digest("response"),
                                    captured_at="2026-01-03T00:00:00Z")
        self.assertIn("completed before", " ".join(audit["blocking_reasons"]))

    def test_incomplete_bars_and_bad_availability_order_are_rejected(self):
        records = _bars()
        records.loc[4, "is_complete"] = False
        records.loc[5, "available_at"] = records.loc[5, "bar_completed_at"] - pd.Timedelta(minutes=1)
        audit = audit_forward_batch(records, _protocol(), raw_response_sha256=_digest("response"),
                                    captured_at="2026-01-03T00:00:00Z")
        reasons = " ".join(audit["blocking_reasons"])
        self.assertIn("incomplete", reasons)
        self.assertIn("available_at precedes", reasons)

    def test_missing_and_naive_clocks_are_rejected(self):
        protocol = _protocol()
        records = _bars().drop(columns="available_at")
        audit = audit_forward_batch(records, protocol, raw_response_sha256=_digest("response"),
                                    captured_at="2026-01-03T00:00:00Z")
        self.assertEqual(audit["status"], "REJECTED")
        self.assertIn("available_at", audit["blocking_reasons"][0])
        records = _bars()
        records["bar_completed_at"] = records["bar_completed_at"].dt.strftime("%Y-%m-%d %H:%M:%S")
        audit = audit_forward_batch(records, protocol, raw_response_sha256=_digest("response"),
                                    captured_at="2026-01-03T00:00:00Z")
        self.assertIn("timezone-aware", audit["blocking_reasons"][0])

    def test_duplicate_and_reordered_bars_are_rejected(self):
        protocol = _protocol()
        records = _bars()
        records.loc[1, "bar_start"] = records.loc[0, "bar_start"]
        audit = audit_forward_batch(records, protocol, raw_response_sha256=_digest("response"),
                                    captured_at="2026-01-03T00:00:00Z")
        self.assertIn("duplicate bar_start", " ".join(audit["blocking_reasons"]))
        records = _bars().iloc[::-1].reset_index(drop=True)
        audit = audit_forward_batch(records, protocol, raw_response_sha256=_digest("response"),
                                    captured_at="2026-01-03T00:00:00Z")
        self.assertIn("not ordered", " ".join(audit["blocking_reasons"]))

    def test_post_cutoff_batch_appends_immutably_and_status_exposes_only_coverage(self):
        protocol = _protocol()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "sealed"
            _prepare_collection_root(root, protocol)
            result = append_forward_batch(root, _bars(), protocol,
                                          raw_response_sha256=_digest("response"),
                                          captured_at="2026-01-03T00:00:00Z")
            self.assertTrue((root / result["batch_directory"] / "bars.csv").is_file())
            status = forward_collection_status(root, protocol)
            self.assertEqual(status["status"], "READY_FOR_ONE_TIME_GOVERNANCE_REVIEW")
            self.assertEqual(status["candidate_target_origins_by_horizon"], {"1": 15, "5": 11})
            self.assertFalse({"rmse", "p_value", "target_mean", "feature_metrics"} & set(status))
            self.assertEqual(status["performance_visibility"], "PROHIBITED_UNTIL_ONE_TIME_UNSEAL")
            with self.assertRaisesRegex(ValueError, "overlaps a previously appended"):
                append_forward_batch(root, _bars(), protocol,
                                     raw_response_sha256=_digest("response"),
                                     captured_at="2026-01-03T00:00:00Z")

    def test_second_batch_cannot_reappend_prior_bar(self):
        protocol = _protocol()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "sealed"
            _prepare_collection_root(root, protocol)
            append_forward_batch(root, _bars(10), protocol, raw_response_sha256=_digest("resp-1"),
                                 captured_at="2026-01-03T00:00:00Z")
            second = _bars(10)
            second["bar_start"] += pd.Timedelta(hours=9)
            second["bar_end"] += pd.Timedelta(hours=9)
            second["bar_completed_at"] += pd.Timedelta(hours=9)
            second["available_at"] += pd.Timedelta(hours=9)
            second["ingested_at"] += pd.Timedelta(hours=9)
            with self.assertRaisesRegex(ValueError, "overlaps a previously appended"):
                append_forward_batch(root, second, protocol, raw_response_sha256=_digest("resp-2"),
                                     captured_at="2026-01-03T00:00:00Z")

    def test_second_batch_must_append_strictly_after_existing_bars(self):
        protocol = _protocol()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "sealed"
            _prepare_collection_root(root, protocol)
            later_first_batch = _bars(10)
            for column in ("bar_start", "bar_end", "bar_completed_at", "available_at", "ingested_at"):
                later_first_batch[column] += pd.Timedelta(hours=10)
            append_forward_batch(root, later_first_batch, protocol, raw_response_sha256=_digest("resp-1"),
                                 captured_at="2026-01-03T00:00:00Z")
            earlier = _bars(2)
            with self.assertRaisesRegex(ValueError, "strictly later than all existing"):
                append_forward_batch(root, earlier, protocol, raw_response_sha256=_digest("resp-2"),
                                     captured_at="2026-01-03T00:00:00Z")

    def test_one_time_unseal_claim_is_consumed_before_scoring_and_cannot_repeat(self):
        protocol = _protocol()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "sealed"
            _prepare_collection_root(root, protocol)
            append_forward_batch(root, _bars(), protocol, raw_response_sha256=_digest("response"),
                                 captured_at="2026-01-03T00:00:00Z")
            with self.assertRaisesRegex(ValueError, "confirmation"):
                claim_one_time_unseal(root, protocol, confirmation_protocol_sha256=_digest("wrong"),
                                      claimed_at="2026-01-03T01:00:00Z")
            claim = claim_one_time_unseal(root, protocol,
                                          confirmation_protocol_sha256=protocol["protocol_sha256"],
                                          claimed_at="2026-01-03T01:00:00Z")
            self.assertEqual(claim["state"], "UNSEAL_CLAIMED_CONSUMED")
            self.assertEqual(forward_collection_status(root, protocol)["status"], "UNSEAL_CLAIMED_CONSUMED")
            with self.assertRaisesRegex(FileExistsError, "collection is closed"):
                append_forward_batch(root, _bars(), protocol, raw_response_sha256=_digest("late response"),
                                     captured_at="2026-01-03T03:00:00Z")
            with self.assertRaisesRegex(FileExistsError, "already claimed or consumed"):
                claim_one_time_unseal(root, protocol,
                                      confirmation_protocol_sha256=protocol["protocol_sha256"],
                                      claimed_at="2026-01-03T02:00:00Z")
            result = record_one_time_evaluation_outcome(root, protocol, outcome="SCORED_ONCE",
                                                        result_manifest_sha256=_digest("result manifest"))
            self.assertEqual(result["outcome"], "SCORED_ONCE")
            self.assertNotIn("rmse", json.dumps(result).lower())
            with self.assertRaisesRegex(FileExistsError, "already been recorded"):
                record_one_time_evaluation_outcome(root, protocol, outcome="SCORED_ONCE",
                                                   result_manifest_sha256=_digest("another result"))

    def test_bad_capture_hash_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "lowercase SHA-256"):
            audit_forward_batch(_bars(), _protocol(), raw_response_sha256="missing",
                                captured_at="2026-01-03T00:00:00Z")


if __name__ == "__main__":
    unittest.main()
