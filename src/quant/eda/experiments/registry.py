"""Filesystem experiment registry with immutable plans and hash-chained events."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import time
from typing import Any
import uuid

try:  # POSIX advisory locks are released automatically when a process dies.
    import fcntl
except ImportError:  # pragma: no cover - fallback for non-POSIX platforms
    fcntl = None

from .contracts import ExperimentPlan, canonical_json, content_sha256

PLAN_STATES = {
    "DRAFT",
    "FROZEN",
    "APPROVED_FOR_SEPARATE_EXECUTION",
    "RUNNING",
    "COMPLETED",
    "STOPPED",
    "FAILED",
    "QUARANTINED",
    "ARCHIVED",
}
TRANSITIONS = {
    "DRAFT": {"FROZEN", "STOPPED"},
    "FROZEN": {"APPROVED_FOR_SEPARATE_EXECUTION", "STOPPED"},
    "APPROVED_FOR_SEPARATE_EXECUTION": {"RUNNING", "STOPPED"},
    "RUNNING": {"COMPLETED", "STOPPED", "FAILED", "QUARANTINED"},
    "COMPLETED": {"QUARANTINED", "ARCHIVED"},
    "STOPPED": set(),
    "FAILED": set(),
    "QUARANTINED": set(),
    "ARCHIVED": set(),
}


class RegistryConflict(ValueError):
    """Registry content, state, or concurrency conflict."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    raw = (canonical_json(value) + "\n").encode("utf-8")
    try:
        with temp.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


class _ExclusiveLock:
    def __init__(self, path: Path, timeout: float = 5.0):
        self.path, self.timeout, self.fd = path, timeout, None
        self.advisory = fcntl is not None

    def __enter__(self):
        deadline = time.monotonic() + self.timeout
        if self.advisory:
            self.fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
            while True:
                try:
                    fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return self
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        os.close(self.fd)
                        self.fd = None
                        raise RegistryConflict(f"registry lock timeout: {self.path}")
                    time.sleep(0.01)
        while True:
            try:
                self.fd = os.open(
                    self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600
                )
                os.write(self.fd, f"pid={os.getpid()}\n".encode())
                os.fsync(self.fd)
                return self
            except FileExistsError:
                if time.monotonic() >= deadline:
                    raise RegistryConflict(f"registry lock timeout: {self.path}")
                time.sleep(0.01)

    def __exit__(self, *_exc):
        if self.fd is not None:
            if self.advisory:
                fcntl.flock(self.fd, fcntl.LOCK_UN)
            os.close(self.fd)
            if not self.advisory:
                self.path.unlink(missing_ok=True)


class ExperimentRegistry:
    """Append-only plan-state registry; never reads a forecast or research ledger."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.plans = self.root / "plans"
        self.plans.mkdir(parents=True, exist_ok=True)

    def register(self, plan: ExperimentPlan) -> dict[str, Any]:
        digest = plan.plan_sha256
        plan_dir = self.plans / digest
        lock = self.root / ".registry.lock"
        with _ExclusiveLock(lock):
            plan_file = plan_dir / "plan.json"
            if plan_file.exists():
                existing = json.loads(plan_file.read_text(encoding="utf-8"))
                if existing != plan.to_dict():
                    raise RegistryConflict(
                        "plan hash path contains different canonical content"
                    )
                event_path = plan_dir / "events.jsonl"
                if not event_path.exists() or event_path.stat().st_size == 0:
                    self._append_event(
                        plan_dir,
                        {
                            "event": "PLAN_REGISTERED",
                            "state": "DRAFT",
                            "actor_id": plan.author_id,
                            "plan_sha256": digest,
                        },
                    )
                    return {
                        "status": "RECOVERED_REGISTRATION",
                        "plan_sha256": digest,
                        "state": "DRAFT",
                    }
                self._verify_events(plan_dir)
                return {
                    "status": "IDEMPOTENT_REPLAY",
                    "plan_sha256": digest,
                    "state": self.state(digest),
                }
            if plan_dir.exists():
                if any(plan_dir.iterdir()):
                    raise RegistryConflict(
                        "incomplete plan directory contains unrecognized registration data"
                    )
                plan_dir.rmdir()
            plan_dir.mkdir(parents=True, exist_ok=False)
            _atomic_json(plan_file, plan.to_dict())
            self._append_event(
                plan_dir,
                {
                    "event": "PLAN_REGISTERED",
                    "state": "DRAFT",
                    "actor_id": plan.author_id,
                    "plan_sha256": digest,
                },
            )
            return {"status": "REGISTERED", "plan_sha256": digest, "state": "DRAFT"}

    def transition(
        self,
        plan_sha256: str,
        new_state: str,
        *,
        actor_id: str,
        approval_reference: str | None = None,
        decision: str | None = None,
        attempt_id: str | None = None,
    ) -> dict[str, Any]:
        if new_state not in PLAN_STATES:
            raise ValueError("unknown plan state")
        plan_dir = self._plan_dir(plan_sha256)
        with _ExclusiveLock(self.root / ".registry.lock"):
            events = self._verify_events(plan_dir)
            current = events[-1]["state"]
            if new_state not in TRANSITIONS[current]:
                raise RegistryConflict(
                    f"illegal experiment state transition {current} -> {new_state}"
                )
            plan = json.loads((plan_dir / "plan.json").read_text(encoding="utf-8"))
            if not actor_id or not actor_id.strip():
                raise ValueError("actor_id is required")
            if new_state == "APPROVED_FOR_SEPARATE_EXECUTION":
                if actor_id == plan["author_id"]:
                    raise PermissionError(
                        "execution approval requires an actor distinct from the plan author"
                    )
                if not approval_reference or not approval_reference.strip():
                    raise ValueError("explicit approval_reference is required")
                reviews = [event for event in events if event.get("event") == "REVIEW"]
                if not reviews or reviews[-1].get("verdict") not in {
                    "PASS",
                    "PASS_WITH_LIMITATIONS",
                }:
                    raise PermissionError(
                        "separate execution approval requires a prior passing independent review"
                    )
                if actor_id in {event["reviewer_id"] for event in reviews}:
                    raise PermissionError(
                        "approver must be distinct from the independent reviewer"
                    )
            if new_state == "QUARANTINED" and not decision:
                raise ValueError("quarantine transition requires a reason")
            if new_state in {"STOPPED", "FAILED"} and not decision:
                raise ValueError(f"{new_state} transition requires a frozen reason")
            if new_state == "ARCHIVED":
                passing_reviews = [
                    event
                    for event in events
                    if event.get("event") == "RUN_REVIEW"
                    and event.get("verdict") in {"PASS", "PASS_WITH_LIMITATIONS"}
                ]
                if not passing_reviews:
                    raise PermissionError("archive requires a passing post-run review")
                if not decision or not decision.startswith("MANIFEST_SHA256:"):
                    raise ValueError(
                        "archive requires the verified run manifest SHA-256"
                    )
                digest = decision.split(":", 1)[1]
                if len(digest) != 64 or any(
                    char not in "0123456789abcdef" for char in digest
                ):
                    raise ValueError(
                        "archive manifest reference must be lowercase SHA-256"
                    )
                if digest != passing_reviews[-1].get("manifest_sha256"):
                    raise RegistryConflict(
                        "archive manifest digest differs from the passing run review"
                    )
                reviewed_directory = Path(passing_reviews[-1]["run_directory"])
                try:
                    observed_digest, observed_identity = _verified_manifest_digest(
                        reviewed_directory
                    )
                except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
                    raise RegistryConflict(
                        f"reviewed run directory no longer verifies: {exc}"
                    ) from exc
                if observed_digest != digest or observed_identity != passing_reviews[
                    -1
                ].get("directory_identity"):
                    raise RegistryConflict(
                        "reviewed run directory bytes or identity changed before archive"
                    )
                approvers = {
                    event.get("actor_id")
                    for event in events
                    if event.get("event") == "STATE_TRANSITION"
                    and event.get("state") == "APPROVED_FOR_SEPARATE_EXECUTION"
                }
                reviewer = passing_reviews[-1].get("reviewer_id")
                if actor_id in {plan["author_id"], reviewer} | approvers:
                    raise PermissionError(
                        "archiver must be distinct from author, reviewer, and approver"
                    )
                try:
                    archive_directory, archive_identity = self._promote_archive_copy(
                        plan_sha256, reviewed_directory, digest, observed_identity
                    )
                except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
                    raise RegistryConflict(
                        f"verified archive staging failed: {exc}"
                    ) from exc
            event = {
                "event": "STATE_TRANSITION",
                "state": new_state,
                "actor_id": actor_id,
                "plan_sha256": plan_sha256,
                "approval_reference": approval_reference,
                "decision": decision,
                "attempt_id": attempt_id,
            }
            if new_state == "ARCHIVED":
                event["archive_directory"] = str(archive_directory)
                event["archive_directory_identity"] = archive_identity
            self._append_event(plan_dir, event)
            return {
                "status": "TRANSITIONED",
                "plan_sha256": plan_sha256,
                "state": new_state,
            }

    def _promote_archive_copy(
        self,
        plan_sha256: str,
        source: Path,
        manifest_digest: str,
        expected_source_identity: dict[str, int],
    ) -> tuple[Path, dict[str, int]]:
        """Stage verified bytes and atomically promote the immutable archive copy."""
        archive_parent = self.root / "archives" / plan_sha256
        archive_parent.mkdir(parents=True, exist_ok=True)
        destination = archive_parent / manifest_digest
        if destination.exists():
            digest, identity = _verified_manifest_digest(destination)
            if digest != manifest_digest:
                raise RegistryConflict(
                    "existing archive copy has a different manifest digest"
                )
            return destination.resolve(strict=True), identity

        manifest_raw = (source / "manifest.json").read_bytes()
        manifest = json.loads(manifest_raw.decode("utf-8"))
        verification = verify_artifact_manifest(source, manifest)
        if verification["status"] != "PASS":
            raise RegistryConflict(
                f"source run changed before archive staging: {verification}"
            )
        stage = archive_parent / f".{manifest_digest}.{uuid.uuid4().hex}.staging"
        stage.mkdir(mode=0o700)
        try:
            for relative in sorted(manifest["artifacts"]):
                pure = PurePosixPath(relative)
                source_file = source.joinpath(*pure.parts)
                target = stage.joinpath(*pure.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                raw = source_file.read_bytes()
                record = manifest["artifacts"][relative]
                if (
                    len(raw) != record["bytes"]
                    or hashlib.sha256(raw).hexdigest() != record["sha256"]
                ):
                    raise RegistryConflict(
                        f"source artifact changed during archive staging: {relative}"
                    )
                with target.open("xb") as stream:
                    stream.write(raw)
                    stream.flush()
                    os.fsync(stream.fileno())
            with (stage / "manifest.json").open("xb") as stream:
                stream.write(manifest_raw)
                stream.flush()
                os.fsync(stream.fileno())
            staged_digest, _ = _verified_manifest_digest(stage)
            if staged_digest != manifest_digest:
                raise RegistryConflict(
                    "staged archive manifest digest differs from reviewed bytes"
                )
            source_digest, source_identity = _verified_manifest_digest(source)
            if (
                source_digest != manifest_digest
                or source_identity != expected_source_identity
            ):
                raise RegistryConflict(
                    "reviewed source directory drifted during archive staging"
                )
            directories = [path for path in stage.rglob("*") if path.is_dir()] + [stage]
            for directory in sorted(
                directories, key=lambda path: len(path.parts), reverse=True
            ):
                directory_fd = os.open(directory, os.O_RDONLY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
            for path in sorted(stage.rglob("*"), reverse=True):
                if path.is_file():
                    path.chmod(0o444)
                elif path.is_dir():
                    path.chmod(0o555)
            stage.chmod(0o555)
            os.rename(stage, destination)
            parent_fd = os.open(archive_parent, os.O_RDONLY)
            try:
                os.fsync(parent_fd)
            finally:
                os.close(parent_fd)
            promoted_digest, promoted_identity = _verified_manifest_digest(destination)
            if promoted_digest != manifest_digest:
                raise RegistryConflict(
                    "promoted archive copy failed post-promotion verification"
                )
            return destination.resolve(strict=True), promoted_identity
        finally:
            if stage.exists():
                for path in sorted(stage.rglob("*"), reverse=True):
                    if path.is_file():
                        path.chmod(0o600)
                    elif path.is_dir():
                        path.chmod(0o700)
                stage.chmod(0o700)
                shutil.rmtree(stage)

    def record_review(
        self,
        plan_sha256: str,
        *,
        reviewer_id: str,
        verdict: str,
        evidence_reference: str,
        scope: tuple[str, ...],
    ) -> dict[str, Any]:
        allowed = {"PASS", "PASS_WITH_LIMITATIONS", "FAIL"}
        if (
            verdict not in allowed
            or not reviewer_id.strip()
            or not evidence_reference.strip()
            or not scope
        ):
            raise ValueError(
                "review needs reviewer identity, supported verdict, evidence reference, and scope"
            )
        plan_dir = self._plan_dir(plan_sha256)
        with _ExclusiveLock(self.root / ".registry.lock"):
            events = self._verify_events(plan_dir)
            plan = json.loads((plan_dir / "plan.json").read_text(encoding="utf-8"))
            if events[-1]["state"] != "FROZEN":
                raise RegistryConflict(
                    "independent review is recorded only for a frozen plan"
                )
            if any(event.get("event") == "REVIEW" for event in events):
                raise RegistryConflict(
                    "frozen plan accepts one review; revise the plan for another review"
                )
            if reviewer_id == plan["author_id"]:
                raise PermissionError("reviewer identity must differ from plan author")
            review = {
                "event": "REVIEW",
                "state": "FROZEN",
                "reviewer_id": reviewer_id,
                "plan_sha256": plan_sha256,
                "verdict": verdict,
                "evidence_reference": evidence_reference,
                "scope": list(scope),
                "attestation_status": "LOCAL_IDENTITY_UNVERIFIED",
            }
            self._append_event(plan_dir, review)
            if verdict == "FAIL":
                self._append_event(
                    plan_dir,
                    {
                        "event": "STATE_TRANSITION",
                        "state": "STOPPED",
                        "actor_id": "review-policy",
                        "plan_sha256": plan_sha256,
                        "approval_reference": None,
                        "decision": "REVIEW_REJECTED::new plan digest required",
                    },
                )
            return {
                "status": "REVIEW_RECORDED",
                "plan_sha256": plan_sha256,
                "verdict": verdict,
                "attestation_status": "LOCAL_IDENTITY_UNVERIFIED",
            }

    def record_run_review(
        self,
        plan_sha256: str,
        *,
        reviewer_id: str,
        verdict: str,
        evidence_reference: str,
        manifest_sha256: str,
        run_directory: str | Path,
    ) -> dict[str, Any]:
        """Record review only after binding the asserted digest to disk bytes."""
        allowed = {"PASS", "PASS_WITH_LIMITATIONS", "FAIL"}
        if (
            verdict not in allowed
            or not reviewer_id.strip()
            or not evidence_reference.strip()
        ):
            raise ValueError(
                "run review needs identity, supported verdict, and evidence reference"
            )
        if len(manifest_sha256) != 64 or any(
            c not in "0123456789abcdef" for c in manifest_sha256
        ):
            raise ValueError("manifest_sha256 must be lowercase SHA-256")
        run_directory = Path(run_directory).resolve(strict=True)
        observed_digest, directory_identity = _verified_manifest_digest(run_directory)
        if observed_digest != manifest_sha256:
            raise RegistryConflict(
                "review manifest digest differs from actual run directory bytes"
            )
        plan_dir = self._plan_dir(plan_sha256)
        with _ExclusiveLock(self.root / ".registry.lock"):
            events = self._verify_events(plan_dir)
            plan = json.loads((plan_dir / "plan.json").read_text(encoding="utf-8"))
            if events[-1]["state"] != "COMPLETED":
                raise RegistryConflict("run review is recorded only after completion")
            result_path = run_directory / "results.json"
            try:
                run_result = json.loads(result_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise RegistryConflict(
                    "review directory has no valid results.json"
                ) from exc
            completed_attempts = {
                event.get("attempt_id")
                for event in events
                if event.get("event") == "STATE_TRANSITION"
                and event.get("state") == "COMPLETED"
            }
            legacy_score_only = "synthetic_fixture_score_replay" in plan.get(
                "permitted_operations", ()
            )
            if (
                run_result.get("plan_sha256") != plan_sha256
                or run_result.get("run_id") != run_directory.name
                or (
                    run_directory.name not in completed_attempts
                    and not legacy_score_only
                )
            ):
                raise RegistryConflict(
                    "run results, directory identity, and completed plan attempt do not match"
                )
            if any(event.get("event") == "RUN_REVIEW" for event in events):
                raise RegistryConflict("completed run accepts one review event")
            if reviewer_id == plan["author_id"]:
                raise PermissionError("run reviewer must differ from plan author")
            approvers = {
                event.get("actor_id")
                for event in events
                if event.get("event") == "STATE_TRANSITION"
                and event.get("state") == "APPROVED_FOR_SEPARATE_EXECUTION"
            }
            if reviewer_id in approvers:
                raise PermissionError(
                    "run reviewer must differ from execution approver"
                )
            self._append_event(
                plan_dir,
                {
                    "event": "RUN_REVIEW",
                    "state": "COMPLETED",
                    "reviewer_id": reviewer_id,
                    "verdict": verdict,
                    "evidence_reference": evidence_reference,
                    "manifest_sha256": manifest_sha256,
                    "run_directory": str(run_directory),
                    "directory_identity": directory_identity,
                    "plan_sha256": plan_sha256,
                    "attestation_status": "LOCAL_IDENTITY_UNVERIFIED",
                },
            )
            if verdict == "FAIL":
                self._append_event(
                    plan_dir,
                    {
                        "event": "STATE_TRANSITION",
                        "state": "QUARANTINED",
                        "actor_id": "review-policy",
                        "plan_sha256": plan_sha256,
                        "approval_reference": None,
                        "decision": "RUN_REVIEW_FAILED::archive blocked",
                    },
                )
            return {
                "status": "RUN_REVIEW_RECORDED",
                "verdict": verdict,
                "attestation_status": "LOCAL_IDENTITY_UNVERIFIED",
            }

    def recover_interrupted_attempt(
        self, plan_sha256: str, *, actor_id: str = "synthetic-recovery"
    ) -> dict[str, Any]:
        """Quarantine an interrupted attempt; retries require a new plan digest.

        RUNNING is durable before output begins. Recovery never resumes or
        promotes possibly partial results, so a crash cannot cause duplicate
        committed identities or a silent second fit under the same plan.
        """
        plan_dir = self._plan_dir(plan_sha256)
        with _ExclusiveLock(self.root / ".registry.lock"):
            events = self._verify_events(plan_dir)
            if events[-1]["state"] != "RUNNING":
                raise RegistryConflict("only a RUNNING attempt can be recovered")
            running = next(
                (
                    event
                    for event in reversed(events)
                    if event.get("event") == "STATE_TRANSITION"
                    and event.get("state") == "RUNNING"
                ),
                None,
            )
            policy = "INTERRUPTED_ATTEMPT_POLICY=QUARANTINE_NEW_PLAN_REQUIRED"
            if running is None or policy not in str(running.get("decision", "")):
                raise RegistryConflict("RUNNING attempt has no frozen recovery policy")
            attempt_id = running.get("attempt_id")
            self._append_event(
                plan_dir,
                {
                    "event": "STATE_TRANSITION",
                    "state": "QUARANTINED",
                    "actor_id": actor_id,
                    "plan_sha256": plan_sha256,
                    "approval_reference": None,
                    "decision": f"RECOVERED_INTERRUPTED_ATTEMPT::{attempt_id}::NEW_PLAN_REQUIRED",
                    "attempt_id": attempt_id,
                },
            )
            return {
                "status": "QUARANTINED",
                "plan_sha256": plan_sha256,
                "attempt_id": attempt_id,
                "retry_requires_new_plan": True,
            }

    def state(self, plan_sha256: str) -> str:
        return self._verify_events(self._plan_dir(plan_sha256))[-1]["state"]

    def plan(self, plan_sha256: str) -> dict[str, Any]:
        plan_dir = self._plan_dir(plan_sha256)
        body = json.loads((plan_dir / "plan.json").read_text(encoding="utf-8"))
        if content_sha256(body) != plan_sha256:
            raise RegistryConflict("stored plan content hash mismatch")
        return body

    def list_plans(self) -> list[dict[str, Any]]:
        """Return verified plan identities and current states, sorted by digest."""
        rows = []
        for plan_dir in sorted(self.plans.iterdir()):
            if not plan_dir.is_dir():
                continue
            body = self.plan(plan_dir.name)
            rows.append(
                {
                    "plan_sha256": plan_dir.name,
                    "state": self.state(plan_dir.name),
                    "schema_version": body.get("schema_version"),
                    "author_id": body.get("author_id"),
                }
            )
        return rows

    def _plan_dir(self, digest: str) -> Path:
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("plan_sha256 must be lowercase SHA-256")
        path = self.plans / digest
        if not (path / "plan.json").is_file():
            raise FileNotFoundError(f"unknown plan {digest}")
        return path

    def _append_event(self, plan_dir: Path, fields: dict[str, Any]) -> None:
        path = plan_dir / "events.jsonl"
        previous = (
            self._verify_events(plan_dir)[-1]["event_sha256"]
            if path.exists() and path.stat().st_size
            else None
        )
        event = {
            **fields,
            "timestamp_utc": _utc_now(),
            "previous_event_sha256": previous,
        }
        event["event_sha256"] = content_sha256(event)
        with path.open("ab") as stream:
            stream.write((canonical_json(event) + "\n").encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())

    def _verify_events(self, plan_dir: Path) -> list[dict[str, Any]]:
        path = plan_dir / "events.jsonl"
        if not path.is_file():
            raise RegistryConflict("registered plan has no event log")
        plan = json.loads((plan_dir / "plan.json").read_text(encoding="utf-8"))
        events = []
        previous = None
        for line_no, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), 1
        ):
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RegistryConflict(f"invalid event JSON at line {line_no}") from exc
            digest = event.pop("event_sha256", None)
            if (
                event.get("previous_event_sha256") != previous
                or content_sha256(event) != digest
            ):
                raise RegistryConflict(f"event hash chain mismatch at line {line_no}")
            event["event_sha256"] = digest
            if event["state"] not in PLAN_STATES:
                raise RegistryConflict(f"invalid state at event line {line_no}")
            if events:
                if event.get("event") == "REVIEW":
                    if (
                        event["state"] != events[-1]["state"]
                        or event["state"] != "FROZEN"
                    ):
                        raise RegistryConflict(
                            f"review event at invalid state, line {line_no}"
                        )
                    if event.get("reviewer_id") == plan.get("author_id") or event.get(
                        "verdict"
                    ) not in {"PASS", "PASS_WITH_LIMITATIONS", "FAIL"}:
                        raise RegistryConflict(
                            f"invalid reviewer/verdict at event line {line_no}"
                        )
                elif event.get("event") == "RUN_REVIEW":
                    if (
                        event["state"] != events[-1]["state"]
                        or event["state"] != "COMPLETED"
                    ):
                        raise RegistryConflict(
                            f"run review at invalid state, line {line_no}"
                        )
                    if event.get("reviewer_id") == plan.get("author_id") or event.get(
                        "verdict"
                    ) not in {"PASS", "PASS_WITH_LIMITATIONS", "FAIL"}:
                        raise RegistryConflict(
                            f"invalid run reviewer/verdict at event line {line_no}"
                        )
                elif event["state"] not in TRANSITIONS[events[-1]["state"]]:
                    raise RegistryConflict(
                        f"illegal stored transition at line {line_no}"
                    )
                if event.get("plan_sha256", plan_dir.name) != plan_dir.name:
                    raise RegistryConflict(
                        f"event plan digest mismatch at line {line_no}"
                    )
                if (
                    event.get("event") == "STATE_TRANSITION"
                    and event.get("state") == "APPROVED_FOR_SEPARATE_EXECUTION"
                ):
                    prior_reviews = [
                        item for item in events if item.get("event") == "REVIEW"
                    ]
                    if (
                        not event.get("approval_reference")
                        or not prior_reviews
                        or prior_reviews[-1].get("verdict")
                        not in {"PASS", "PASS_WITH_LIMITATIONS"}
                        or event.get("actor_id")
                        in {plan.get("author_id"), prior_reviews[-1].get("reviewer_id")}
                    ):
                        raise RegistryConflict(
                            f"invalid approval evidence at event line {line_no}"
                        )
                if (
                    event.get("event") == "STATE_TRANSITION"
                    and event.get("state") == "ARCHIVED"
                ):
                    prior_reviews = [
                        item for item in events if item.get("event") == "RUN_REVIEW"
                    ]
                    if (
                        not prior_reviews
                        or prior_reviews[-1].get("verdict")
                        not in {"PASS", "PASS_WITH_LIMITATIONS"}
                        or not str(event.get("decision", "")).startswith(
                            "MANIFEST_SHA256:"
                        )
                        or event["decision"].split(":", 1)[1]
                        != prior_reviews[-1].get("manifest_sha256")
                    ):
                        raise RegistryConflict(
                            f"invalid archive evidence at event line {line_no}"
                        )
                    expected_digest = event["decision"].split(":", 1)[1]
                    expected_directory = (
                        self.root / "archives" / plan_dir.name / expected_digest
                    ).resolve()
                    try:
                        archived_directory = Path(event["archive_directory"]).resolve(
                            strict=True
                        )
                        archived_digest, archived_identity = _verified_manifest_digest(
                            archived_directory
                        )
                    except (KeyError, OSError, ValueError, json.JSONDecodeError) as exc:
                        raise RegistryConflict(
                            f"archived run copy no longer verifies at line {line_no}: {exc}"
                        ) from exc
                    if (
                        archived_directory != expected_directory
                        or archived_digest != expected_digest
                        or archived_identity != event.get("archive_directory_identity")
                    ):
                        raise RegistryConflict(
                            f"archived run identity or bytes changed at line {line_no}"
                        )
            previous = digest
            events.append(event)
        if (
            not events
            or events[0]["event"] != "PLAN_REGISTERED"
            or events[0]["state"] != "DRAFT"
        ):
            raise RegistryConflict("event log must begin with PLAN_REGISTERED/DRAFT")
        if (
            content_sha256(plan) != plan_dir.name
            or events[0].get("plan_sha256") != plan_dir.name
            or events[0].get("actor_id") != plan.get("author_id")
        ):
            raise RegistryConflict(
                "registered plan identity/author does not match its initial event"
            )
        return events


def write_artifact_manifest(
    root: str | Path, *, manifest_name: str = "manifest.json"
) -> dict[str, Any]:
    """Write a deterministic manifest; manifest itself is excluded to avoid recursion."""
    root = Path(root)
    manifest_path = root / manifest_name
    artifacts = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"artifact bundle cannot contain symlinks: {path}")
        if not path.is_file() or path == manifest_path:
            continue
        relative = path.relative_to(root).as_posix()
        raw = path.read_bytes()
        artifacts[relative] = {
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    manifest = {
        "schema_version": "1.0.0",
        "manifest_excludes_itself": True,
        "artifacts": artifacts,
    }
    _atomic_json(root / manifest_name, manifest)
    return manifest


def verify_artifact_manifest(
    root: str | Path, manifest: dict[str, Any], *, manifest_name: str = "manifest.json"
) -> dict[str, Any]:
    root = Path(root).resolve(strict=True)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("artifact root must be a real directory")
    expected = manifest.get("artifacts")
    if (
        manifest.get("schema_version") != "1.0.0"
        or not isinstance(expected, dict)
        or manifest.get("manifest_excludes_itself") is not True
        or set(manifest) != {"schema_version", "manifest_excludes_itself", "artifacts"}
    ):
        raise ValueError("invalid or recursive manifest contract")
    for relative, record in expected.items():
        if not isinstance(relative, str) or "\\" in relative:
            raise ValueError(f"noncanonical artifact path in manifest: {relative}")
        pure = PurePosixPath(relative)
        if (
            pure.is_absolute()
            or ".." in pure.parts
            or not pure.parts
            or pure.as_posix() != relative
        ):
            raise ValueError(f"unsafe artifact path in manifest: {relative}")
        if (
            not isinstance(record, dict)
            or set(record) != {"bytes", "sha256"}
            or isinstance(record.get("bytes"), bool)
            or not isinstance(record.get("bytes"), int)
            or record["bytes"] < 0
            or not isinstance(record.get("sha256"), str)
            or len(record["sha256"]) != 64
            or any(char not in "0123456789abcdef" for char in record["sha256"])
        ):
            raise ValueError(f"invalid artifact digest record: {relative}")
        target = root.joinpath(*pure.parts)
        if target.is_symlink() or not target.resolve().is_relative_to(root):
            raise ValueError(f"artifact path escapes or links outside root: {relative}")
    manifest_path = root / manifest_name
    if manifest_path.is_symlink():
        raise ValueError("manifest file cannot be a symlink")
    raw_manifest = manifest_path.read_bytes()
    if raw_manifest != (canonical_json(manifest) + "\n").encode("utf-8"):
        raise ValueError(
            "manifest file is not canonical or differs from the supplied manifest"
        )
    actual_paths = {
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and p != root / manifest_name
    }
    symlinks = [
        p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_symlink()
    ]
    missing = sorted(set(expected) - actual_paths)
    unexpected = sorted(actual_paths - set(expected))
    mismatches = []
    for relative in sorted(set(expected) & actual_paths):
        path = root / relative
        raw = path.read_bytes()
        if len(raw) != expected[relative].get("bytes") or hashlib.sha256(
            raw
        ).hexdigest() != expected[relative].get("sha256"):
            mismatches.append(relative)
    return {
        "status": "PASS"
        if not (missing or unexpected or mismatches or symlinks)
        else "FAIL",
        "missing": missing,
        "unexpected": unexpected,
        "mismatches": mismatches,
        "symlinks": sorted(symlinks),
        "verified_count": len(set(expected) & actual_paths) - len(mismatches),
    }


def _verified_manifest_digest(root: Path) -> tuple[str, dict[str, int]]:
    root = Path(root).resolve(strict=True)
    manifest_path = root / "manifest.json"
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw.decode("utf-8"))
    verification = verify_artifact_manifest(root, manifest)
    if verification["status"] != "PASS":
        raise ValueError(f"run directory manifest failed verification: {verification}")
    stat = root.stat()
    return hashlib.sha256(raw).hexdigest(), {
        "device": stat.st_dev,
        "inode": stat.st_ino,
    }


def aggregate_trusted_fixture_runs(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return only explicitly reviewed synthetic software validations.

    This function is intentionally not a general promotion path for empirical
    or prospective results. Those require a separate governed workflow.
    """
    return [
        run
        for run in runs
        if run.get("status") == "COMPLETED"
        and run.get("classification") == "SYNTHETIC_SOFTWARE_VALIDATION"
        and run.get("quarantined") is not True
        and run.get("placeholder") is not True
        and run.get("numerical_certification_status") == "SYNTHETIC_VERIFIED"
        and run.get("manifest_verification") == "PASS"
        and run.get("independent_review_verdict") in {"PASS", "PASS_WITH_LIMITATIONS"}
        and isinstance(run.get("metrics"), dict)
        and bool(run["metrics"])
    ]
