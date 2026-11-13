"""Provenance, naming, DPI, and overwrite behavior for Phase 72 diagrams."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GENERATOR_PATH = ROOT / "research/benchmarks/phase72/generate_figures.py"
FIGURE_MANIFEST = ROOT / "reports/figures/phase72/figure_manifest.json"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_generator():
    spec = importlib.util.spec_from_file_location("phase72_generate_figures", GENERATOR_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _png_dpi(path: Path) -> tuple[float, float]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    chunk = data.index(b"pHYs")
    x_ppm, y_ppm, unit = struct.unpack(">IIB", data[chunk + 4 : chunk + 13])
    assert unit == 1
    return x_ppm * 0.0254, y_ppm * 0.0254


def test_phase72_figure_manifest_and_exports_are_hash_verified() -> None:
    manifest = json.loads(FIGURE_MANIFEST.read_text(encoding="utf-8"))
    reproducibility_path = ROOT / "research/benchmarks/phase72/reproducibility_manifest.json"
    reproducibility = json.loads(reproducibility_path.read_text(encoding="utf-8"))
    assert reproducibility["figure_manifest"]["sha256"] == _sha(FIGURE_MANIFEST)
    for artifact in reproducibility["generated_artifacts"]:
        assert _sha(ROOT / artifact["path"]) == artifact["sha256"]
    phase74_implementation = json.loads(
        (ROOT / "research/benchmarks/phase74/implementation_manifest.json").read_text(encoding="utf-8")
    )
    current_implementation = {
        item["path"]: item["sha256"] for item in phase74_implementation["implementation_code"]
    }
    # Phase 72 hashes are historical provenance. Phase 74 extends the runner,
    # so its current bytes are verified against the newer implementation manifest.
    for artifact in reproducibility["implementation_code"]:
        if artifact["path"] == "src/quant/eda/features/benchmark/runner.py":
            assert current_implementation[artifact["path"]] == _sha(ROOT / artifact["path"])
            assert current_implementation[artifact["path"]] != artifact["sha256"]
        else:
            assert _sha(ROOT / artifact["path"]) == artifact["sha256"]
    generation_date = manifest["generated_at_utc"][:10]
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", generation_date)
    assert manifest["figure_directory"] == "reports/figures/phase72"
    assert len(manifest["figures"]) == 6
    for source in manifest["source_artifacts"]:
        if source["path"] == "src/quant/eda/features/benchmark/runner.py":
            assert source["sha256"] == next(
                item["sha256"] for item in reproducibility["implementation_code"]
                if item["path"] == source["path"]
            )
            assert current_implementation[source["path"]] == _sha(ROOT / source["path"])
        else:
            assert _sha(ROOT / source["path"]) == source["sha256"]
    names = set()
    for entry in manifest["figures"]:
        names.add(entry["figure_name"])
        assert entry["figure_type"] in {"PROTOCOL", "EMPIRICAL"}
        assert entry["figure_type"] == ("EMPIRICAL" if entry["figure_name"] == "research_eligibility_gates" else "PROTOCOL")
        assert len(entry["outputs"]) == 3
        stems, suffixes = set(), set()
        for output in entry["outputs"]:
            rel = Path(output["relative_path"])
            path = ROOT / rel
            assert rel.parent == Path("reports/figures/phase72")
            assert output["absolute_path"] == str(path.resolve())
            assert re.fullmatch(rf"{generation_date}_phase72_[a-z0-9_]+(?:_v\d+)?", path.stem)
            assert path.is_file() and path.stat().st_size > 1000
            assert _sha(path) == output["sha256"]
            stems.add(path.stem); suffixes.add(path.suffix)
            if path.suffix == ".png":
                assert min(_png_dpi(path)) >= 299
            elif path.suffix == ".svg":
                assert b"<svg" in path.read_bytes()[:2000]
            elif path.suffix == ".pdf":
                assert path.read_bytes().startswith(b"%PDF-")
        assert len(stems) == 1
        assert suffixes == {".png", ".svg", ".pdf"}
    assert names == {
        "feature_to_model_architecture",
        "temporal_leakage_boundaries",
        "model_adapter_compatibility",
        "research_eligibility_gates",
        "experiment_lifecycle",
        "reproducibility_lineage",
    }
    gate_figure = next(f for f in manifest["figures"] if f["figure_name"] == "research_eligibility_gates")
    assert gate_figure["figure_type"] == "EMPIRICAL"
    assert {item["dataset_id"] for item in gate_figure["dataset_instrument_scope"]} == {
        "public.market_prices", "public.macro_indicators", "public.cot_positioning"
    }
    assert all("UNKNOWN" in states.values() for states in gate_figure["metadata"]["gate_states"].values())
    assert all(states["G8 independent audit"] == "N/A" for states in gate_figure["metadata"]["gate_states"].values())
    assert all(states["G6 interval integrity"] == "BLOCKED" for states in gate_figure["metadata"]["gate_states"].values())


def test_versioned_exports_preserve_collisions_without_overwriting(tmp_path, monkeypatch) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    generator = _load_generator()
    monkeypatch.setattr(generator, "OUT", tmp_path)
    prior = tmp_path / "2026-11-12_phase72_feature_to_model_architecture.png"
    prior.write_bytes(b"preserve prior artifact")
    prior_hash = _sha(prior)
    assert generator._existing_version("2026-11-12") == 2
    prior_v2 = tmp_path / "2026-11-12_phase72_temporal_leakage_boundaries_v2.svg"
    prior_v2.write_bytes(b"preserve prior versioned artifact")
    prior_v2_hash = _sha(prior_v2)
    assert generator._existing_version("2026-11-12") == 3

    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    generated = generator._save(fig, "feature_to_model_architecture", "2026-11-12", 2)
    assert {p.suffix for p in generated} == {".png", ".svg", ".pdf"}
    assert all("_v2." in p.name and p.is_file() for p in generated)
    assert _sha(prior) == prior_hash
    assert _sha(prior_v2) == prior_v2_hash
