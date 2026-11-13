"""Integrity and provenance checks for Phase 71 scientific figure exports."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = ROOT / "reports/figures/phase71_figure_manifest.json"
GENERATOR_PATH = ROOT / "research/benchmarks/phase71/generate_figures.py"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def _png_dpi(path: Path) -> tuple[float, float]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    offset = data.index(b"pHYs")
    x_ppm, y_ppm, unit = struct.unpack(">IIB", data[offset + 4 : offset + 13])
    assert unit == 1, "PNG pHYs must use pixels per meter"
    return x_ppm * 0.0254, y_ppm * 0.0254


def test_phase71_figure_naming_and_manifest_integrity() -> None:
    manifest = _manifest()
    generation_date = manifest["generated_at_utc"][:10]
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", generation_date)
    source_hashes = {item["path"]: item["sha256"] for item in manifest["source_artifacts"]}
    assert source_hashes
    for source, expected in source_hashes.items():
        assert _sha(ROOT / source) == expected

    assert len(manifest["figures"]) == 6
    figure_names = set()
    for figure in manifest["figures"]:
        figure_names.add(figure["figure_name"])
        assert figure["source_artifacts"] == list(source_hashes)
        assert figure["source_artifact_hashes"] == source_hashes
        assert figure["generation_configuration"]["output_directory"] == "reports/figures/phase71"
        assert figure["figure_type"] in {"EMPIRICAL", "PROTOCOL"}
        assert len(figure["files"]) == 3
        stems = set()
        extensions = set()
        for output in figure["files"]:
            path = ROOT / output["path"]
            assert path.parent == ROOT / "reports/figures/phase71"
            assert re.fullmatch(rf"{generation_date}_phase71_[a-z0-9_]+", path.stem)
            stems.add(path.stem)
            extensions.add(path.suffix)
            assert path.is_file() and path.stat().st_size > 1000
            assert _sha(path) == output["sha256"]
            if path.suffix == ".png":
                assert min(_png_dpi(path)) >= 299
        assert len(stems) == 1
        assert extensions == {".png", ".svg", ".pdf"}
    assert figure_names == {
        "feature_eligibility_matrix",
        "dataset_coverage_missingness",
        "curated_feature_selection",
        "chronological_evaluation_protocol",
        "research_readiness_gaps",
        "feature_redundancy_overview",
    }
    prior_manifest = ROOT / "research/benchmarks/phase71/prior_render_2026-11-12/figure_manifest.json"
    prior = json.loads(prior_manifest.read_text(encoding="utf-8"))
    for figure in prior["figures"]:
        for output in figure["files"]:
            assert _sha(ROOT / output["path"]) == output["sha256"]
    eligibility_figure = next(item for item in manifest["figures"] if item["figure_name"] == "feature_eligibility_matrix")
    eligibility_svg = ROOT / next(item["path"] for item in eligibility_figure["files"] if item["path"].endswith(".svg"))
    svg_text = eligibility_svg.read_text(encoding="utf-8")
    assert "candle_body_range_fraction  ·  ohlc_structure  ·  market" in svg_text
    assert "macro_change_acceleration  ·  macro_dynamics  ·  macro" in svg_text
    assert "cot_net_position_change  ·  cot_positioning  ·  COT" in svg_text
    assert _sha(GENERATOR_PATH) == manifest["generator_sha256"]


def test_same_date_generator_run_reuses_verified_exports(monkeypatch) -> None:
    manifest = _manifest()
    spec = importlib.util.spec_from_file_location("phase71_figure_generator", GENERATOR_PATH)
    assert spec and spec.loader
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    monkeypatch.setattr(generator, "DATE", manifest["generated_at_utc"][:10])

    before_manifest = MANIFEST_PATH.read_bytes()
    before_files = {
        item["path"]: _sha(ROOT / item["path"])
        for figure in manifest["figures"]
        for item in figure["files"]
    }
    assert generator.existing_outputs_match(generator.input_hashes())
    generator.main()
    assert MANIFEST_PATH.read_bytes() == before_manifest
    assert before_files == {
        path: _sha(ROOT / path) for path in before_files
    }


def test_phase71_reproducibility_manifest_hashes_artifacts_and_code() -> None:
    path = ROOT / "research/benchmarks/phase71/reproducibility_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    generated = {item["path"]: item["sha256"] for item in manifest["generated_artifacts"]}
    required_artifacts = {
        "research/benchmarks/phase71/benchmark_specification.json",
        "research/benchmarks/phase71/feature_selection.json",
        "research/benchmarks/phase71/eligibility_matrix.json",
        "research/benchmarks/phase71/research_readiness.json",
        "reports/figures/phase71_figure_manifest.json",
    }
    assert required_artifacts <= generated.keys()
    for artifact, digest in generated.items():
        assert _sha(ROOT / artifact) == digest
    assert manifest["benchmark_specification_sha256"] == generated[
        "research/benchmarks/phase71/benchmark_specification.json"
    ]
    assert manifest["figure_manifest_sha256"] == generated[
        "reports/figures/phase71_figure_manifest.json"
    ]

    code = {item["path"]: item["sha256"] for item in manifest["implementation_code"]}
    required_code = {
        "src/quant/eda/features/benchmark/matrix.py",
        "src/quant/eda/features/matrix_builder.py",
        "src/quant/eda/features/benchmark/specification.py",
        "src/quant/eda/features/benchmark/eligibility.py",
        "src/quant/eda/features/benchmark/validation.py",
        "research/benchmarks/phase71/generate_figures.py",
    }
    assert required_code == code.keys()
    for implementation, digest in code.items():
        assert _sha(ROOT / implementation) == digest
