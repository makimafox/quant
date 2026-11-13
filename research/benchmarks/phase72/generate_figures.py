"""Generate Phase 72 protocol figures and an evidence-backed gate matrix.

The script reads verified Phase 71 artifacts and Phase 72 software contracts. It
never opens the warehouse, constructs empirical targets, fits models, or reads
predictions. Protocol diagrams are specifications, not experimental results.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

from quant.eda.features.benchmark.figure_export import export_figure

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "reports/figures/phase72"
FIGURE_MANIFEST = OUT / "figure_manifest.json"
PHASE71_ROOT = ROOT / "research/benchmarks/phase71"
PHASE71_FIGURE_MANIFEST = ROOT / "reports/figures/phase71_figure_manifest.json"
PHASE71_SNAPSHOT = ROOT / "research/features/matrices/2026-11-13_snapshot_783"
PHASE71_QUALITY = ROOT / "research/features/quality/feature_quality_registry.json"
PHASE72_ROOT = ROOT / "research/benchmarks/phase72"
REPRO_MANIFEST = PHASE72_ROOT / "reproducibility_manifest.json"

FIGURE_NAMES = (
    "feature_to_model_architecture",
    "temporal_leakage_boundaries",
    "model_adapter_compatibility",
    "research_eligibility_gates",
    "experiment_lifecycle",
    "reproducibility_lineage",
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _date_stamp() -> tuple[str, str]:
    now = datetime.now(timezone.utc)
    return now.strftime("%Y-%m-%d"), now.isoformat(timespec="seconds").replace("+00:00", "Z")


def _source_paths() -> list[Path]:
    paths = [
        PHASE71_SNAPSHOT / "manifest.json",
        PHASE71_QUALITY,
        PHASE71_ROOT / "benchmark_specification.json",
        PHASE71_ROOT / "eligibility_matrix.json",
        PHASE71_FIGURE_MANIFEST,
    ]
    for rel in (
        "src/quant/eda/features/benchmark/matrix.py",
        "src/quant/eda/features/benchmark/specification.py",
        "src/quant/eda/features/benchmark/validation.py",
        "src/quant/eda/features/benchmark/eligibility.py",
        "src/quant/eda/features/benchmark/figure_export.py",
        "src/quant/eda/features/benchmark/models.py",
        "src/quant/eda/features/benchmark/preprocessing.py",
        "src/quant/eda/features/benchmark/splits.py",
        "src/quant/eda/features/benchmark/runner.py",
        "src/quant/eda/features/benchmark/evaluation.py",
        "research/benchmarks/phase72/benchmark_runner_specification.json",
        "research/benchmarks/phase72/model_adapter_registry.json",
        "research/benchmarks/phase72/eligibility_results.json",
    ):
        path = ROOT / rel
        if path.is_file():
            paths.append(path)
    return list(dict.fromkeys(paths))


def _verified_inputs() -> tuple[dict[str, str], dict[str, Any], dict[str, Any]]:
    from quant.eda.features.quality.diagnostics import verify_matrix_bundle

    bundle_verification = verify_matrix_bundle(PHASE71_SNAPSHOT)
    snapshot_manifest = _json(PHASE71_SNAPSHOT / "manifest.json")
    q = _json(PHASE71_QUALITY)
    phase71_eligibility = _json(PHASE71_ROOT / "eligibility_matrix.json")
    if phase71_eligibility.get("source_snapshot_id") != snapshot_manifest.get("database_snapshot_id"):
        raise ValueError("Phase 71 eligibility artifact does not match verified snapshot")
    if phase71_eligibility.get("source_manifest_sha256") != sha(PHASE71_SNAPSHOT / "manifest.json"):
        raise ValueError("Phase 71 eligibility artifact has a stale source manifest hash")
    if q.get("source_snapshot_id") != snapshot_manifest.get("database_snapshot_id"):
        raise ValueError("feature quality registry does not match verified snapshot")
    if q.get("source_matrix_hashes") != bundle_verification["matrix_sha256"]:
        raise ValueError("feature quality registry matrix hashes do not match verified snapshot")
    sources = {str(p.relative_to(ROOT)): sha(p) for p in _source_paths()}
    phase72_eligibility_path = PHASE72_ROOT / "eligibility_results.json"
    if phase72_eligibility_path.is_file():
        phase72_eligibility = _json(phase72_eligibility_path)
        if phase72_eligibility.get("source_snapshot_id") not in {None, snapshot_manifest.get("database_snapshot_id")}:
            raise ValueError("Phase 72 eligibility results identify a different snapshot")
        if not phase72_eligibility.get("datasets"):
            raise ValueError("Phase 72 eligibility results have no dataset evidence")
        phase71_eligibility = phase72_eligibility
    instrument_scope: dict[str, set[str]] = {}
    for feature in q.get("features", []):
        dataset_id = feature.get("source_dataset")
        if dataset_id:
            instrument_scope.setdefault(dataset_id, set()).update(map(str, feature.get("applicable_instruments", [])))
    phase71_eligibility["instrument_scope"] = [
        {"dataset_id": dataset_id, "instruments_or_series": sorted(values)}
        for dataset_id, values in sorted(instrument_scope.items())
    ]
    return sources, snapshot_manifest, phase71_eligibility


def _code_revision() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True, check=True
    ).stdout.strip()


def _font() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.titlesize": 13, "figure.facecolor": "white",
        "axes.facecolor": "#fbfcfe", "savefig.facecolor": "white",
        "axes.spines.top": False, "axes.spines.right": False,
        "svg.fonttype": "none",
    })


def _box(ax, xy, width, height, title, subtitle, *, color="#326a8c", edge=None):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        linewidth=1.1, edgecolor=edge or color, facecolor=color, alpha=.96,
    )
    ax.add_patch(patch)
    ax.text(x + width / 2, y + height * .63, title, ha="center", va="center", color="white", weight="bold", fontsize=7.4)
    ax.text(x + width / 2, y + height * .30, subtitle, ha="center", va="center", color="white", fontsize=5.8)


def _arrow(ax, start, end, *, color="#455468", style="-|>", dashed=False):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle=style, mutation_scale=12, linewidth=1.4,
        linestyle="--" if dashed else "-", color=color,
    ))


def _architecture() -> tuple[plt.Figure, dict[str, Any]]:
    runner_path = ROOT / "src/quant/eda/features/benchmark/runner.py"
    runner_source = runner_path.read_text(encoding="utf-8") if runner_path.is_file() else ""
    implemented = {
        "curated matrix": (ROOT / "src/quant/eda/features/benchmark/matrix.py").is_file(),
        "eligibility gates": (ROOT / "src/quant/eda/features/benchmark/eligibility.py").is_file(),
        "target construction": "TargetBuilder" in runner_source,
        "chronological split": (ROOT / "src/quant/eda/features/benchmark/splits.py").is_file(),
        "train-only preprocessing": (ROOT / "src/quant/eda/features/benchmark/preprocessing.py").is_file(),
        "model adapter": (ROOT / "src/quant/eda/features/benchmark/models.py").is_file(),
        "prediction": ".predict(" in runner_source,
        "metric evaluation": "compute_metrics(" in runner_source,
        "independent audit": False,
    }
    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax.set_xlim(0, 13); ax.set_ylim(0, 4.8); ax.axis("off")
    stages = [
        ("Curated\nfeature matrix", "implemented", "#238b70"),
        ("Eligibility\ngates", "implemented", "#238b70"),
        ("Target\nconstruction", "implemented, gated", "#d59b26" if implemented["target construction"] else "#b45353"),
        ("Chronological\nsplit", "implemented", "#238b70"),
        ("Train-only\npreprocessing", "implemented", "#238b70"),
        ("Model\nadapter", "software only", "#238b70"),
        ("Prediction", "run blocked", "#d59b26" if implemented["prediction"] else "#b45353"),
        ("Metric\nevaluation", "software only", "#d59b26" if implemented["metric evaluation"] else "#b45353"),
        ("Independent\naudit", "after results", "#d59b26"),
    ]
    x0, box_w, gap, y, h = .2, 1.12, .31, 2.55, 1.25
    for i, (title, sub, color) in enumerate(stages):
        x = x0 + i * (box_w + gap)
        _box(ax, (x, y), box_w, h, title, sub, color=color)
        if i < len(stages) - 1:
            _arrow(ax, (x + box_w + .02, y + h / 2), (x + box_w + gap - .02, y + h / 2))
    ax.text(6.5, 4.28, "Feature-to-model pipeline · software path vs empirical authorization", ha="center", fontsize=14, weight="bold")
    ax.text(6.5, 1.63, "Empirical target, prediction, and scoring operations remain gated by dataset, timing, rights, and exposure evidence.", ha="center", fontsize=9)
    ax.text(6.5, 1.22, "Implemented components establish PIPELINE_SOFTWARE_VERIFIED only; they do not establish MODEL_VALIDATED.", ha="center", fontsize=8)
    ax.text(6.5, .72, "No target labels, empirical fits, predictions, or performance results are generated by this figure pipeline.", ha="center", fontsize=8)
    return fig, {"component_status": implemented, "type": "PROTOCOL", "sample_size": None}


def _temporal_boundaries() -> tuple[plt.Figure, dict[str, Any]]:
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.set_xlim(0, 12); ax.set_ylim(0, 5.2); ax.axis("off")
    ax.set_title("Temporal leakage boundaries · schematic, timestamps unverified", loc="left", fontsize=14, pad=15)
    yline = 3.75
    ax.plot([.6, 11.35], [yline, yline], color="#455468", linewidth=2)
    points = [
        (.9, "Feature\nobservation", "observation time", "#326a8c"),
        (3.0, "Feature\navailable-at", "unverified", "#d59b26"),
        (4.7, "Prediction\ncutoff", "follows availability", "#6c6fa8"),
        (7.0, "Target\ninterval starts", "after prediction cutoff", "#4d9078"),
        (10.1, "Target\nrealized", "target interval end", "#b45353"),
    ]
    for x, title, note, color in points:
        ax.scatter([x], [yline], s=95, color=color, zorder=4)
        ax.text(x, yline + .45, title, ha="center", va="bottom", fontsize=9, weight="bold")
        ax.text(x, yline - .58, note, ha="center", va="top", fontsize=7.2)
    _arrow(ax, (2.98, 2.4), (4.65, 2.4), color="#d59b26")
    _arrow(ax, (4.72, 2.4), (6.96, 2.4), color="#4d9078")
    ax.text(3.8, 2.6, "availability evidence required", ha="center", fontsize=6.8)
    ax.text(5.8, 2.6, "decision boundary", ha="center", fontsize=6.8)
    # Split bands are schematic; no dates or observation counts are asserted.
    bands = [(1.1, 3.0, "TRAIN", "#326a8c"), (4.45, 1.9, "VALIDATION", "#4d9078"), (7.8, 2.3, "TEST", "#6c6fa8")]
    for x, width, label, color in bands:
        ax.barh(.83, width, left=x, height=.38, color=color)
        ax.text(x + width / 2, .83, label, color="white", ha="center", va="center", fontsize=8)
    ax.axvline(4.1, .08, .24, color="#d59b26", linestyle="--", linewidth=1.5)
    ax.axvline(7.45, .08, .24, color="#d59b26", linestyle="--", linewidth=1.5)
    ax.text(5.9, .2, "purge / embargo at boundaries; actual length depends on target horizon and overlap", ha="center", fontsize=7.5)
    ax.text(6, 4.95, "Missing availability, cutoff, or target-time evidence is rejected; observation dates are never substituted.", ha="center", fontsize=8.5)
    return fig, {"type": "PROTOCOL", "sample_size": None, "time_values": "schematic only; no real timestamps"}


def _compatibility() -> tuple[plt.Figure, dict[str, Any]]:
    models = ["Training mean", "Persistence", "Ridge", "Logistic regression", "EWMA"]
    targets = ["Continuous return", "Volatility", "Direction / class"]
    allowed = np.array([[1, 1, 0], [1, 1, 0], [1, 1, 0], [0, 0, 1], [0, 1, 0]])
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    cmap = matplotlib.colors.ListedColormap(["#e4e9f0", "#238b70"])
    ax.imshow(allowed, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(len(targets)), targets); ax.set_yticks(range(len(models)), models)
    for i in range(len(models)):
        for j in range(len(targets)):
            ax.text(j, i, "compatible" if allowed[i, j] else "—", ha="center", va="center", fontsize=8)
    ax.set_title("Model adapter compatibility · protocol map only", pad=16)
    ax.set_xlabel("Compatibility depends on target schema and authorization")
    fig.text(.5, .02, "No fit, prediction, or performance result is shown. Persistence is defined only where a prior compatible value exists.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .05, 1, 1))
    return fig, {"type": "PROTOCOL", "sample_size": None, "models": models, "target_types": targets}


def _gate_states(eligibility: dict[str, Any]) -> dict[str, dict[str, str]]:
    # These are operation-specific evidence states. Feature engineering rights
    # do not imply predictive-use authorization.
    states: dict[str, dict[str, str]] = {}
    for dataset in eligibility.get("datasets", []):
        gates = dataset.get("gates", {})
        def status(*names: str) -> str:
            for name in names:
                value = gates.get(name)
                if isinstance(value, dict) and isinstance(value.get("status"), str):
                    return value["status"]
                if isinstance(value, str):
                    return value
            return "UNKNOWN"

        def display(value: str) -> str:
            return {"PASS": "PASS", "VERIFIED": "PASS", "NOT_APPLICABLE": "N/A",
                    "FAIL": "BLOCKED", "BLOCKED": "BLOCKED", "NOT_ELIGIBLE": "BLOCKED",
                    "UNKNOWN": "UNKNOWN", "NOT_AUTHORIZED_OR_EXECUTED": "BLOCKED"}.get(value, "UNKNOWN")

        states[dataset["dataset_id"]] = {
            "G1 engineering": display(status("G1_feature_engineering_verified", "G1_feature_engineering")),
            "G2 lineage": display(status("G2_source_lineage_verified", "G2_source_lineage")),
            "G3 PIT timing": display(status("G3_historical_pit_verified", "G3_historical_PIT_availability")),
            "G4 predictive rights": display(status("G4_dataset_and_operation_authorized", "G4_data_use_authorization_predictive_modeling")),
            "G5 target eligibility": display(status("G5_target_construction_eligible", "G5_target_construction")),
            "G6 interval integrity": display(status("G6_evaluation_interval_integrity_verified", "G6_evaluation_interval_exposure")),
            "G7 model execution": display(status("G7_model_execution_eligible", "G7_model_execution")),
            "G8 independent audit": display(status("G8_independent_research_audit")) if "G8_independent_research_audit" in gates else "N/A",
        }
    return states


def _eligibility(eligibility: dict[str, Any]) -> tuple[plt.Figure, dict[str, Any]]:
    states = _gate_states(eligibility)
    datasets = list(states)
    gates = list(next(iter(states.values()))) if states else []
    status_code = {"UNKNOWN": 0, "N/A": 1, "PASS": 2, "BLOCKED": 3}
    colors = ["#d8dee9", "#8b95a5", "#238b70", "#b45353"]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.imshow([[status_code[states[d][g]] for d in datasets] for g in gates], aspect="auto", cmap=matplotlib.colors.ListedColormap(colors), vmin=0, vmax=3)
    ax.set_xticks(range(len(datasets)), [d.removeprefix("public.") for d in datasets], rotation=12)
    ax.set_yticks(range(len(gates)), gates)
    for i, gate in enumerate(gates):
        for j, dataset in enumerate(datasets):
            ax.text(j, i, states[dataset][gate], ha="center", va="center", fontsize=7.2)
    ax.set_title("Research eligibility gates · current Phase 71 evidence", pad=14)
    ax.set_xlabel("Gate statuses are per dataset and operation; unknown is not a pass")
    fig.text(.5, .015, "G8 is N/A: no empirical evaluation exists to audit. This matrix does not authorize execution.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .04, 1, 1))
    return fig, {"type": "EMPIRICAL", "sample_size": len(datasets), "gate_states": states}


def _lifecycle() -> tuple[plt.Figure, dict[str, Any]]:
    fig, ax = plt.subplots(figsize=(11.5, 5.1))
    ax.set_xlim(0, 11.5); ax.set_ylim(0, 5.1); ax.axis("off")
    ax.set_title("Experiment lifecycle · execution and audit gates", loc="left", fontsize=14)
    steps = [("Specification", "schema valid", "#326a8c"), ("Eligibility", "G1–G7 evidence", "#4d9078"), ("Execution", "gated / blocked", "#b45353"), ("Metrics", "after run", "#6c6fa8"), ("Evidence", "manifest + files", "#326a8c"), ("Independent\naudit", "G8 after results", "#d59b26"), ("Research\ndecision", "separate from code", "#238b70")]
    widths, gap, y, h = 1.28, .32, 3.25, 1.05
    for i, (title, sub, color) in enumerate(steps):
        x = .25 + i * (widths + gap)
        _box(ax, (x, y), widths, h, title, sub, color=color)
        if i < len(steps) - 1:
            _arrow(ax, (x + widths + .02, y + h / 2), (x + widths + gap - .02, y + h / 2))
    ax.annotate("gate fail / unknown", xy=(2.35, 3.05), xytext=(2.35, 1.95), ha="center", fontsize=8,
                arrowprops={"arrowstyle": "-|>", "color": "#b45353", "linestyle": "--"})
    ax.text(2.35, 1.65, "EMPIRICAL_EXECUTION_BLOCKED\nNo target read, fit, or prediction", ha="center", va="top", color="#9f3030", fontsize=8)
    ax.annotate("audit fail", xy=(9.6, 3.05), xytext=(9.6, 1.95), ha="center", fontsize=8,
                arrowprops={"arrowstyle": "-|>", "color": "#b45353", "linestyle": "--"})
    ax.text(9.6, 1.65, "Findings cannot be accepted\nuntil defects are resolved", ha="center", va="top", color="#9f3030", fontsize=8)
    ax.text(5.75, .5, "Pipeline implementation and software verification are not empirical evaluation or model validation.", ha="center", fontsize=8.5)
    return fig, {"type": "PROTOCOL", "sample_size": None}


def _lineage() -> tuple[plt.Figure, dict[str, Any]]:
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.set_xlim(0, 11); ax.set_ylim(0, 4.6); ax.axis("off")
    ax.set_title("Reproducibility and evidence lineage · no empirical run artifacts", loc="left", fontsize=14)
    nodes = [
        ("Warehouse\nsnapshot", "verified snapshot", "#326a8c"),
        ("Feature\nmanifest", "feature lineage", "#326a8c"),
        ("Experiment\nspecification", "candidate protocol", "#6c6fa8"),
        ("Model\nconfiguration", "adapter + train-fit", "#4d9078"),
        ("Evaluation\nartifacts", "absent", "#b45353"),
        ("Figure\nmanifest", "six Phase 72 outputs", "#d59b26"),
        ("Audit\nresult", "software only", "#8b95a5"),
    ]
    x0, bw, gap, y, h = .1, 1.32, .25, 2.25, 1.1
    for i, (title, subtitle, color) in enumerate(nodes):
        x = x0 + i * (bw + gap)
        _box(ax, (x, y), bw, h, title, subtitle, color=color)
        if i < len(nodes) - 1:
            _arrow(ax, (x + bw + .02, y + h / 2), (x + bw + gap - .02, y + h / 2), dashed=(i == 3))
    ax.text(5.5, 4.05, "Hashes bind recorded artifacts; they do not prove rights, PIT validity, or predictive performance.", ha="center", fontsize=9)
    ax.text(8.7, 1.35, "Red dashed edge marks absent model/evaluation outputs.", ha="center", fontsize=8, color="#9f3030")
    return fig, {"type": "PROTOCOL", "sample_size": None}


def _render_key(source_hashes: dict[str, str]) -> bool:
    if not FIGURE_MANIFEST.is_file():
        return False
    try:
        manifest = _json(FIGURE_MANIFEST)
        if manifest.get("generator_sha256") != sha(Path(__file__)):
            return False
        if {s["path"]: s["sha256"] for s in manifest["source_artifacts"]} != source_hashes:
            return False
        for fig in manifest["figures"]:
            for output in fig["outputs"]:
                p = ROOT / output["relative_path"]
                if not p.is_file() or sha(p) != output["sha256"]:
                    return False
        return {f["figure_name"] for f in manifest["figures"]} == set(FIGURE_NAMES)
    except (KeyError, OSError, ValueError, TypeError):
        return False


def _preserve_prior_manifest() -> None:
    """Archive a superseded manifest by content hash before publishing a new one."""
    if not FIGURE_MANIFEST.is_file():
        return
    digest = sha(FIGURE_MANIFEST)
    archive_dir = PHASE72_ROOT / "prior_manifests"
    archive_dir.mkdir(parents=True, exist_ok=True)
    archived = archive_dir / f"figure_manifest_{digest[:16]}.json"
    if archived.exists():
        if sha(archived) != digest:
            raise RuntimeError(f"prior manifest archive collision: {archived}")
        return
    shutil.copy2(FIGURE_MANIFEST, archived)


def _existing_version(date: str) -> int:
    # Keep the version suffix out of the descriptive-name match. A greedy
    # `[a-z0-9_]+` consumes `_v2` and would incorrectly choose version 2 again.
    pattern = re.compile(rf"^{re.escape(date)}_phase72_[a-z0-9_]+?(?:_v(\d+))?\.(?:png|svg|pdf)$")
    found = False
    max_version = 1
    if OUT.exists():
        for p in OUT.iterdir():
            m = pattern.match(p.name)
            if m:
                found = True
                max_version = max(max_version, int(m.group(1) or 1))
    return max_version + 1 if found else 1


def _save(fig: plt.Figure, name: str, date: str, version: int) -> list[Path]:
    suffix = "" if version == 1 else f"_v{version}"
    stem = f"{date}_phase72_{name}{suffix}"
    paths = [OUT / f"{stem}.{ext}" for ext in ("png", "svg", "pdf")]
    outputs = export_figure(fig, output_directory=OUT, basename=stem, dpi=300)
    return [Path(output["path"]) for output in outputs]


def main() -> dict[str, Any]:
    OUT.mkdir(parents=True, exist_ok=True)
    PHASE72_ROOT.mkdir(parents=True, exist_ok=True)
    _font()
    sources, snapshot_manifest, eligibility = _verified_inputs()
    date, stamp = _date_stamp()
    if _render_key(sources):
        current = _json(FIGURE_MANIFEST)
        # Verified, complete outputs from these exact sources/config/code are reused.
        _write_repro_manifest(sources, current, stamp)
        return current

    version = _existing_version(date)
    _preserve_prior_manifest()
    builders = (
        _architecture,
        _temporal_boundaries,
        _compatibility,
        lambda: _eligibility(eligibility),
        _lifecycle,
        _lineage,
    )
    entries = []
    for name, builder in zip(FIGURE_NAMES, builders, strict=True):
        fig, metadata = builder()
        paths = _save(fig, name, date, version)
        entries.append({
            "figure_id": f"PHASE72-{name.upper()}",
            "figure_name": name,
            "research_phase": 72,
            "figure_type": metadata["type"],
            "generated_at_utc": stamp,
            "dataset_instrument_scope": eligibility.get("instrument_scope", []) if name == "research_eligibility_gates" else [],
            "source_artifacts": [{"path": p, "sha256": h} for p, h in sources.items()],
            "generation_configuration": {
                "backend": "Agg", "font": "DejaVu Sans", "png_dpi": 300,
                "date_prefix_utc": date, "version": version,
            },
            "sample_size": metadata.get("sample_size"),
            "code_revision": _code_revision(),
            "interpretation": _interpretation(name),
            "limitations": _limitations(name),
            "metadata": {k: v for k, v in metadata.items() if k not in {"type", "sample_size"}},
            "outputs": [
                {"relative_path": str(p.relative_to(ROOT)), "absolute_path": str(p.resolve()), "sha256": sha(p), "dpi": 300 if p.suffix == ".png" else None}
                for p in paths
            ],
        })
    manifest = {
        "schema_version": 1,
        "research_phase": 72,
        "generated_at_utc": stamp,
        "code_revision": _code_revision(),
        "generator_path": str(Path(__file__).relative_to(ROOT)),
        "generator_sha256": sha(Path(__file__)),
        "source_artifacts": [{"path": p, "sha256": h} for p, h in sources.items()],
        "figure_directory": "reports/figures/phase72",
        "figures": entries,
        "limitations": [
            "No target labels, empirical model fits, predictions, or performance figures were generated.",
            "Protocol boundaries are schematic and do not imply holdout eligibility.",
            "Gate evidence is limited to existing internal artifacts; unknown states remain unknown.",
        ],
    }
    _write_json(FIGURE_MANIFEST, manifest)
    _write_repro_manifest(sources, manifest, stamp)
    return manifest


def _interpretation(name: str) -> str:
    return {
        "feature_to_model_architecture": "Implemented software path and blocked empirical operations; this does not show a completed experiment.",
        "temporal_leakage_boundaries": "Schematic timestamp ordering; historical availability and target times are unverified.",
        "model_adapter_compatibility": "Target-to-model compatibility proposal only; no model was fitted or scored.",
        "research_eligibility_gates": "Current per-dataset evidence states. Unknown and blocked remain distinct; no execution authorization is implied.",
        "experiment_lifecycle": "Protocol for moving from specification to evidence and post-result independent audit.",
        "reproducibility_lineage": "Proposed evidence links; evaluation and prediction artifacts are explicitly absent.",
    }[name]


def _limitations(name: str) -> list[str]:
    base = ["Not a predictive result or model validation."]
    if name == "research_eligibility_gates":
        base.extend(["Owner attestation does not independently establish predictive-use rights.", "Historical source availability clocks remain unverified."])
    if name == "temporal_leakage_boundaries":
        base.append("No source publication timestamps or real split dates are depicted.")
    if name == "reproducibility_lineage":
        base.append("Experiment result artifacts do not exist because empirical execution is blocked.")
    return base


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_repro_manifest(sources: dict[str, str], figure_manifest: dict[str, Any], stamp: str) -> None:
    source_repro = [*figure_manifest["source_artifacts"]]
    code_paths = [
        "research/benchmarks/phase72/generate_figures.py",
        *[p for p in (
            "src/quant/eda/features/benchmark/matrix.py",
            "src/quant/eda/features/matrix_builder.py",
            "src/quant/eda/features/benchmark/figure_export.py",
            "src/quant/eda/features/benchmark/specification.py",
            "src/quant/eda/features/benchmark/models.py",
            "src/quant/eda/features/benchmark/preprocessing.py",
            "src/quant/eda/features/benchmark/splits.py",
            "src/quant/eda/features/benchmark/runner.py",
            "src/quant/eda/features/benchmark/evaluation.py",
            "src/quant/eda/features/benchmark/eligibility.py",
            "src/quant/eda/features/benchmark/validation.py",
        ) if (ROOT / p).is_file()],
    ]
    generated_paths = [FIGURE_MANIFEST]
    for rel in (
        "research/benchmarks/phase72/model_adapter_registry.json",
        "research/benchmarks/phase72/benchmark_runner_specification.json",
        "research/benchmarks/phase72/eligibility_results.json",
        "research/benchmarks/phase72/software_verification.json",
    ):
        path = ROOT / rel
        if path.is_file():
            generated_paths.append(path)
    generated = [{"path": str(p.relative_to(ROOT)), "sha256": sha(p)} for p in generated_paths]
    generated.extend({"path": o["relative_path"], "sha256": o["sha256"]} for f in figure_manifest["figures"] for o in f["outputs"])
    _write_json(REPRO_MANIFEST, {
        "schema_version": 1,
        "research_phase": 72,
        "generated_at_utc": stamp,
        "code_revision": figure_manifest["code_revision"],
        "source_artifacts": source_repro,
        "implementation_code": [{"path": p, "sha256": sha(ROOT / p)} for p in code_paths],
        "generated_artifacts": generated,
        "figure_manifest": {"path": str(FIGURE_MANIFEST.relative_to(ROOT)), "sha256": sha(FIGURE_MANIFEST)},
        "execution_status": "SOFTWARE_AND_PROTOCOL_ARTIFACTS_ONLY; NO_EMPIRICAL_TARGETS_OR_MODELS",
    })


if __name__ == "__main__":
    main()
