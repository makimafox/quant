"""Phase 85 evidence and figure integrity checks."""
from __future__ import annotations

import json
from pathlib import Path

from research.quant.phase82.reproducibility import verify_entries


ROOT = Path(__file__).resolve().parents[2]


def test_phase85_figure_manifest_claims_no_uncreated_or_empirical_figures():
    manifest = json.loads((ROOT / "reports/figures/phase85/figure_manifest.json").read_text())
    assert manifest["status"] == "NO_FIGURES_GENERATED"
    assert manifest["empirical_figures_permitted"] is False
    assert manifest["figures"] == []
    assert not list((ROOT / "reports/figures/phase85").glob("*.png"))
    assert not list((ROOT / "reports/figures/phase85").glob("*.svg"))
    assert not list((ROOT / "reports/figures/phase85").glob("*.pdf"))


def test_phase85_reproducibility_manifest_entries_match_bytes():
    manifest_path = ROOT / "research/quant/phase85/reproducibility_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    results = verify_entries(ROOT, manifest["entries"])
    assert results
    assert all(result["status"] == "PASS" for result in results)
