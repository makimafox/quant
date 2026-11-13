"""Build a SHA-256 inventory of Phase 83 artifacts and upstream evidence."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PHASE = ROOT / "research/quant/phase83"
EXCLUDED = {"reproducibility_manifest.json", "independent_audit.json", "independent_review.json"}
EXPLICIT = [
    "docs/CODEX_QUANT_PHASE83_GOLD_FORECASTING_TOURNAMENT.md",
    "research/features/data_use_authorization.json",
    "EDA_MISSION.md",
    "research/quant/phase78/dataset_eligibility.json",
    "research/quant/phase82/eligibility_result.json",
    "research/methodology/phase74/operation_eligibility.json",
    "src/quant/eda/features/benchmark/runner.py",
    "src/quant/eda/features/benchmark/models.py",
    "src/quant/eda/features/benchmark/evaluation.py",
    "tests/eda/test_phase83_snapshot_integrity.py",
    "tests/eda/test_phase83_price_tournament_runner.py",
    "tests/eda/test_phase82_price_targets.py",
    "tests/eda/test_phase72_temporal_runner.py",
    "tests/eda/test_phase72_model_adapters.py",
    "tests/eda/test_phase79_feature_pipeline.py",
    "tests/eda/test_phase79_models.py",
    "tests/eda/test_phase79_audit.py",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    paths = {
        path.relative_to(ROOT).as_posix()
        for path in PHASE.rglob("*")
        if path.is_file()
        and path.name not in EXCLUDED
        and "__pycache__" not in path.parts
    }
    paths.update(EXPLICIT)
    files = []
    missing = []
    for relative in sorted(paths):
        path = ROOT / relative
        if not path.is_file():
            missing.append(relative)
            continue
        files.append({"path": relative, "bytes": path.stat().st_size, "sha256": sha256(path)})
    manifest = {
        "phase": 83,
        "status": "COMPLETE_HASH_INVENTORY_EXCLUDING_SELF_AND_INDEPENDENT_AUDIT",
        "algorithm": "SHA-256",
        "snapshot_id": "787:787:",
        "file_count": len(files),
        "missing_explicit_paths": missing,
        "excluded": [
            "research/quant/phase83/reproducibility_manifest.json (self-reference)",
            "research/quant/phase83/independent_audit.json and agents/audit/independent_review.json (auditor outputs; avoid circular audit hashes)",
        ],
        "files": files,
    }
    output = PHASE / "reproducibility_manifest.json"
    output.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{output.relative_to(ROOT)}: {len(files)} files; missing={len(missing)}")


if __name__ == "__main__":
    main()
