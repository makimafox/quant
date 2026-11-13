"""Phase 74 protocol figure naming, metadata, and hash controls."""
from __future__ import annotations

import importlib.util
import hashlib
import json
import re
import struct
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GENERATOR = ROOT / "research/benchmarks/phase74/generate_figures.py"
FIGURE_MANIFEST = ROOT / "reports/figures/phase74/figure_manifest.json"


def _module():
    spec = importlib.util.spec_from_file_location("phase74_generate_figures", GENERATOR)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_phase74_figure_name_is_date_scoped_and_versioned_without_overwrite(tmp_path):
    module = _module()
    stem, version = module._figure_stem(tmp_path, "2026-11-13", "source_provenance_matrix")
    assert stem == "2026-11-13_phase74_source_provenance_matrix"
    assert version == 1
    original = tmp_path / f"{stem}.png"
    original.write_bytes(b"prior-artifact")
    next_stem, next_version = module._figure_stem(tmp_path, "2026-11-13", "source_provenance_matrix")
    assert next_stem == f"{stem}_v2"
    assert next_version == 2
    assert original.read_bytes() == b"prior-artifact"
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        module._figure_stem(tmp_path, "20261113", "source_provenance_matrix")


def test_phase74_output_hash_verification_detects_changed_export(tmp_path):
    module = _module()
    artifact = tmp_path / "figure.svg"
    artifact.write_text("<svg/>", encoding="utf-8")
    hashes = {"figure.svg": module._sha(artifact)}
    module._verify_output_hashes(tmp_path, hashes)
    artifact.write_text("<svg>changed</svg>", encoding="utf-8")
    with pytest.raises(RuntimeError, match="hash verification failed"):
        module._verify_output_hashes(tmp_path, hashes)


def test_phase74_metadata_json_is_deterministic_for_fixed_evidence():
    module = _module()
    manifest = {"phase": 74, "generated_at_utc": "2026-11-13T05:00:00Z",
                "figures": [{"figure_id": "pit_evidence_limitations", "type": "PROTOCOL"}]}
    reversed_manifest = {"figures": manifest["figures"], "generated_at_utc": manifest["generated_at_utc"],
                         "phase": manifest["phase"]}
    assert module._canonical_json(manifest) == module._canonical_json(reversed_manifest)
    assert module._canonical_json(manifest).startswith('{\n  "figures"')
    with pytest.raises(ValueError):
        module._canonical_json({"invalid": float("nan")})


def test_phase74_manifest_names_and_png_svg_pdf_exports_are_hash_verified():
    manifest = json.loads(FIGURE_MANIFEST.read_text(encoding="utf-8"))
    latest = [item for item in manifest["figures"]
              if item["generated_at_utc"] == manifest["generated_at_utc"]]
    expected = {
        "source_provenance_matrix", "research_mode_comparison", "rights_operation_matrix",
        "pit_evidence_limitations", "exploratory_ml_eligibility", "research_execution_boundaries",
    }
    assert {item["figure_id"] for item in latest} == expected
    assert len(latest) == 6
    date = manifest["generated_at_utc"][:10]
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", date)
    for figure in latest:
        assert figure["phase"] == 74
        assert figure["type"] == "PROTOCOL"
        assert figure["sample_size"] is None
        outputs = figure["output_paths"]
        assert len(outputs) == 3
        assert {Path(path).suffix for path in outputs} == {".png", ".svg", ".pdf"}
        stems = {Path(path).stem for path in outputs}
        assert len(stems) == 1
        stem = stems.pop()
        assert re.fullmatch(rf"{date}_phase74_[a-z0-9_]+(?:_v\d+)?", stem)
        assert "PROTOCOL" in " ".join(figure["limitations"])
        for rel in outputs:
            path = ROOT / rel
            assert path.stat().st_size > 1000
            assert hashlib.sha256(path.read_bytes()).hexdigest() == figure["output_hashes"][rel]
            if path.suffix == ".png":
                payload = path.read_bytes()
                pos = payload.index(b"pHYs")
                x_ppm, y_ppm, unit = struct.unpack(">IIB", payload[pos + 4:pos + 13])
                assert unit == 1 and min(x_ppm, y_ppm) * .0254 >= 299
            elif path.suffix == ".svg":
                assert b"<svg" in path.read_bytes()[:2000]
            else:
                assert path.read_bytes().startswith(b"%PDF-")
        for source, digest in figure["source_hashes"].items():
            assert hashlib.sha256((ROOT / source).read_bytes()).hexdigest() == digest
