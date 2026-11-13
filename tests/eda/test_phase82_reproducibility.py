"""Software-only tests for Phase 82 artifact hashing."""
from pathlib import Path

from research.quant.phase82.reproducibility import sha256_file, verify_entries


def test_hash_verifier_accepts_matching_bytes(tmp_path: Path):
    artifact = tmp_path / "artifact.txt"
    artifact.write_text("phase82")
    entries = {"artifact.txt": {"sha256": sha256_file(artifact), "bytes": artifact.stat().st_size}}
    assert verify_entries(tmp_path, entries) == [{
        "path": "artifact.txt", "status": "PASS", "sha256_matches": True, "bytes_match": True
    }]


def test_hash_verifier_rejects_changed_bytes(tmp_path: Path):
    artifact = tmp_path / "artifact.txt"
    artifact.write_text("original")
    entries = {"artifact.txt": {"sha256": sha256_file(artifact), "bytes": artifact.stat().st_size}}
    artifact.write_text("changed")
    result = verify_entries(tmp_path, entries)
    assert result[0]["status"] == "MISMATCH"


def test_hash_verifier_reports_missing_artifact(tmp_path: Path):
    result = verify_entries(tmp_path, {"missing.txt": {"sha256": "x", "bytes": 1}})
    assert result == [{"path": "missing.txt", "status": "MISSING"}]
