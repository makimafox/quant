"""Evidence classification regression checks for Phase 74 governance artifacts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GOV = ROOT / "research/governance/phase74"
METHOD = ROOT / "research/methodology/phase74"


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_partial_source_attribution_and_unknown_terms_are_not_promoted():
    rights = _json(GOV / "source_rights_matrix.json")
    by_id = {item["dataset_id"]: item for item in rights["datasets"]}
    for dataset_id in ("public.market_prices", "public.macro_indicators", "public.cot_positioning"):
        item = by_id[dataset_id]
        assert item["source_attribution_status"].startswith("PARTIAL")
        assert item["source_terms_or_license"].startswith("UNVERIFIED")
        assert item["pit_evidence"] == "UNKNOWN"
        assert item["rights"]["source_or_vendor_terms"]["training"] == "UNVERIFIED"
    derived = by_id["public.quant_daily_features"]
    assert derived["pit_evidence"] == "UNKNOWN"
    assert derived["rights"]["descriptive_research"] == "UNVERIFIED"
    view = by_id["public.view_gold_eda_daily"]
    assert view["inherits_from"] == "public.quant_daily_features"
    assert view["rights"]["training"] == "UNVERIFIED"


def test_provenance_evidence_hashes_match_local_source_artifacts():
    evidence = _json(GOV / "provenance_evidence.json")
    for relative_path, record in evidence["evidence_files"].items():
        path = ROOT / relative_path
        assert path.is_file()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]


def test_methodology_keeps_ml_and_prospective_readiness_separate():
    spec = _json(METHOD / "research_mode_specification.json")
    modes = {item["mode_id"]: item for item in spec["modes"]}
    assert set(modes) == {
        "DESCRIPTIVE", "RETROSPECTIVE_EXPLORATORY", "HISTORICAL_PIT_VALID", "PROSPECTIVE_VALIDATION"
    }
    assert modes["DESCRIPTIVE"]["allowed_claim_levels"] == ["DESCRIPTIVE_ONLY"]
    assert "BLOCKED" in modes["RETROSPECTIVE_EXPLORATORY"]["readiness"]
    assert "PROTOCOL_ONLY" in modes["PROSPECTIVE_VALIDATION"]["readiness"]
    assert "future sealed cohort" in " ".join(
        modes["PROSPECTIVE_VALIDATION"]["required_evidence"]
    )
    assert "mature outcomes" in " ".join(modes["PROSPECTIVE_VALIDATION"]["required_evidence"])
