"""Build a stable Phase 82 SHA-256/byte manifest without self-reference."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research/quant/phase82/reproducibility_manifest.json"
EXCLUDED = {
    "research/quant/phase82/reproducibility_manifest.json",
    "research/quant/phase82/independent_audit.json",
    "research/quant/phase82/agents/audit/independent_review.json",
}
EVIDENCE = [
    "research/features/data_use_authorization.json",
    "research/eligibility/phase73/pit_evidence.json",
    "research/methodology/phase74/operation_eligibility.json",
    "research/quant/phase78/dataset_eligibility.json",
    "research/quant/phase79/execution_results.json",
    "research/quant/phase80/snapshot_manifest.json",
    "research/quant/phase80/warehouse_inventory.json",
    "research/quant/phase80/dataset_coverage_matrix.json",
]


def main() -> None:
    paths: set[Path] = set()
    for base in (ROOT / "research/quant/phase82", ROOT / "reports/figures/phase82"):
        for path in base.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:
                paths.add(path)
    paths.update(ROOT / item for item in EVIDENCE)
    paths.add(ROOT / "docs/CODEX_QUANT_PHASE82_PARALLEL_GOLD_RESEARCH.md")
    paths.add(ROOT / "research/memory/research_state.json")
    artifacts = {}
    for path in sorted(paths):
        relative = str(path.relative_to(ROOT))
        if relative in EXCLUDED:
            continue
        artifacts[relative] = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "bytes": path.stat().st_size,
        }
    manifest = {
        "phase": 82,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "algorithm": "SHA-256",
        "snapshot_ids": {"market_cot_cross_asset": "787:787:", "macro_candidate_matrix": "783:783:"},
        "artifact_count": len(artifacts),
        "artifacts": artifacts,
        "exclusions": {
            "research/quant/phase82/reproducibility_manifest.json": "self-reference",
            "research/quant/phase82/independent_audit.json": "final audit references this manifest hash",
            "research/quant/phase82/agents/audit/independent_review.json": "independent review may reference this manifest; its source evidence hashes are recorded in the audit artifact",
        },
    }
    OUT.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)} with {len(artifacts)} artifacts")


if __name__ == "__main__":
    main()
