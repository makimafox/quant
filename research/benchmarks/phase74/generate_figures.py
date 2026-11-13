"""Create Phase 74 protocol figures from local governance and methodology artifacts.

No warehouse, external source, target, model fit, prediction, or score is read.
All figures are protocol diagrams, not empirical findings.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import textwrap
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from quant.eda.features.benchmark.figure_export import export_figure

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "reports/figures/phase74"
GOV = ROOT / "research/governance/phase74"
METHOD = ROOT / "research/methodology/phase74"
PHASE73 = ROOT / "research/eligibility/phase73"
FIGURES = (
    "source_provenance_matrix",
    "research_mode_comparison",
    "rights_operation_matrix",
    "pit_evidence_limitations",
    "exploratory_ml_eligibility",
    "research_execution_boundaries",
)


def _figure_stem(output_dir: Path, date: str, figure_id: str) -> tuple[str, int]:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
        raise ValueError("figure date must use YYYY-MM-DD")
    if figure_id not in FIGURES:
        raise ValueError("unknown Phase 74 figure id")
    base = f"{date}_phase74_{figure_id}"
    version = 1
    while any((output_dir / f"{base if version == 1 else base + '_v' + str(version)}.{ext}").exists()
              for ext in ("png", "svg", "pdf")):
        version += 1
    return (base if version == 1 else f"{base}_v{version}"), version


def _canonical_json(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _verify_output_hashes(root: Path, hashes: dict[str, str]) -> None:
    for relative_path, expected in hashes.items():
        path = root / relative_path
        if _sha(path) != expected:
            raise RuntimeError(f"output hash verification failed: {relative_path}")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _date() -> tuple[str, str]:
    now = datetime.now(timezone.utc)
    return now.strftime("%Y-%m-%d"), now.isoformat(timespec="seconds").replace("+00:00", "Z")


def _font() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 13,
        "figure.facecolor": "white", "axes.facecolor": "#f7f9fc",
        "savefig.facecolor": "white", "axes.spines.top": False,
        "axes.spines.right": False, "svg.fonttype": "none",
    })


def _status_color(value: str) -> str:
    value = value.upper()
    if value in {"AUTHORIZED", "AVAILABLE", "VERIFIED", "PASS"}:
        return "#287a63"
    if value in {"UNVERIFIED", "UNKNOWN", "PARTIAL", "BLOCKED", "PROHIBITED", "RESTRICTED", "FAIL"}:
        return "#b85050"
    return "#a77a22"


def _box(ax, x, y, w, h, title, body, color="#326a8c", title_size=10, body_size=8):
    shape = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.025,rounding_size=.04",
                           linewidth=1.0, edgecolor=color, facecolor=color, alpha=.96)
    ax.add_patch(shape)
    ax.text(x + w / 2, y + h * .68, title, ha="center", va="center", color="white",
            fontsize=title_size, weight="bold", wrap=True)
    ax.text(x + w / 2, y + h * .30, body, ha="center", va="center", color="white",
            fontsize=body_size, wrap=True)


def _arrow(ax, a, b, color="#596579", dashed=False):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12,
                                 linewidth=1.4, color=color,
                                 linestyle="--" if dashed else "-"))


def _source_figure(rights: dict[str, Any]):
    rows = rights["datasets"]
    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.axis("off")
    ax.set_title("Repository-documented source provenance · attribution is partial", loc="left", pad=18)
    columns = ["Dataset", "Recorded source\nattribution", "Collection evidence", "PIT evidence"]
    cells = []
    for item in rows:
        observations = item.get("observations", [])
        sources = sorted({str(o.get("source_id", "Unspecified")) for o in observations})
        attribution = item.get("source_attribution_status", "Derived / incomplete")
        mechanism_by_dataset = {
            "public.market_prices": "tvDatafeed for OANDA metals; yfinance history for other symbols.",
            "public.macro_indicators": "FRED graph CSV endpoint, requested by series ID.",
            "public.cot_positioning": "CFTC-labelled COT adapter; program identity remains unverified.",
            "public.quant_daily_features": "Internal derived table with multiple source dependencies.",
            "public.view_gold_eda_daily": "Derived PostgreSQL view; not independent observations.",
        }
        mechanism = textwrap.fill(mechanism_by_dataset.get(item["dataset_id"], "See linked evidence."),
                                  width=48, break_long_words=False)
        cells.append([item["dataset_id"], textwrap.fill(", ".join(sources), width=24), mechanism,
                      item.get("pit_evidence", "UNKNOWN")])
    table = ax.table(cellText=cells, colLabels=columns, cellLoc="left", colLoc="left",
                     colWidths=[.20, .20, .45, .15], bbox=[0, .15, 1, .76])
    table.auto_set_font_size(False); table.set_fontsize(8); table.scale(1, 1.5)
    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_facecolor("#29445f"); cell.set_text_props(color="white", weight="bold")
        elif r % 2:
            cell.set_facecolor("#edf2f7")
        else:
            cell.set_facecolor("white")
    ax.text(.01, .07, "Source labels and adapter code document attribution/mechanism only; they do not establish provider terms or historical extraction for every row.",
            transform=ax.transAxes, fontsize=8, color="#374151", wrap=True)
    return fig, {"type": "PROTOCOL", "sample_size": None,
                 "interpretation": "Repository evidence maps attribution and collection adapters; source rights and historical availability remain separately unresolved."}


def _mode_figure(spec: dict[str, Any]):
    modes = spec["modes"]
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_xlim(0, 12); ax.set_ylim(0, 6); ax.axis("off")
    ax.set_title("Four research modes · evidence gates set the claim ceiling", loc="left", pad=14)
    positions = [(0.35, 3.35), (6.25, 3.35), (.35, .75), (6.25, .75)]
    colors = ["#287a63", "#a77a22", "#b85050", "#326a8c"]
    for mode, (x, y), color in zip(modes, positions, colors):
        title = mode.get("mode_id", mode.get("mode", "MODE"))
        claim = "\n".join(mode.get("allowed_claim_levels", [])) or "No claim"
        readiness = mode.get("readiness", "")
        if title == "DESCRIPTIVE":
            detail = "Available within recorded owner-attested scope\nPIT is reported separately"
        elif title == "RETROSPECTIVE_EXPLORATORY":
            detail = "ML blocked: operation rights unverified\nNeeds target, training, evaluation rights"
        elif title == "HISTORICAL_PIT_VALID":
            detail = "Blocked: PIT, rights, target, exposure\nall require verified evidence"
        else:
            detail = "Protocol only: no eligible future cohort\nRights, capture, freeze and audit required"
        body = f"Claim: {claim}\n{detail}"
        _box(ax, x, y, 5.35, 1.85, title, body, color, title_size=10, body_size=7.5)
    ax.text(6, .25, "Mode names never grant rights. Unknown PIT blocks historical prediction-time claims; missing ML rights block targets, fitting, and scoring.",
            ha="center", fontsize=8, color="#374151", wrap=True)
    return fig, {"type": "PROTOCOL", "sample_size": None,
                 "interpretation": "Research modes separate descriptive, exploratory, historical PIT-valid, and prospective evidence requirements."}


def _rights_figure(rights: dict[str, Any]):
    operations = ["descriptive_research", "feature_engineering", "exploratory_ml",
                  "target_construction", "training", "evaluation", "publication_or_export"]
    labels = ["Descriptive", "Feature\nengineering", "Exploratory\nML", "Target\nconstruction",
              "Training", "Evaluation", "Publish /\nexport"]
    datasets = rights["datasets"]
    fig, ax = plt.subplots(figsize=(12, 5.8))
    ax.set_title("Operation-specific authorization evidence · owner scope is not vendor rights", loc="left", pad=16)
    ax.set_xlim(-.5, len(operations) - .5); ax.set_ylim(len(datasets) - .5, -.7)
    ax.set_xticks(range(len(operations)), labels); ax.set_yticks(range(len(datasets)), [d["dataset_id"] for d in datasets])
    ax.tick_params(axis="x", labelsize=8); ax.tick_params(axis="y", labelsize=8)
    for y, item in enumerate(datasets):
        rights_scope = item.get("rights", {})
        internal = rights_scope.get("internal_owner_attested_scope", {})
        source = rights_scope.get("source_or_vendor_terms", {})
        for x, op in enumerate(operations):
            state = internal.get(op, source.get(op, rights_scope.get(op, "UNVERIFIED")) )
            ax.scatter(x, y, s=580, marker="s", color=_status_color(state), edgecolor="white", linewidth=1.5)
            ax.text(x, y, state.replace("AUTHORIZED", "OWNER\nATTESTED"), color="white", ha="center", va="center",
                    fontsize=5.4, weight="bold")
    ax.grid(False)
    for edge in ax.spines.values(): edge.set_visible(False)
    ax.text(.0, -0.17, "Green = explicit owner-attested internal scope only; red = unresolved/restricted. Vendor terms remain unverified.",
            transform=ax.transAxes, fontsize=8, color="#374151")
    fig.tight_layout()
    return fig, {"type": "PROTOCOL", "sample_size": None,
                 "interpretation": "The matrix distinguishes registered internal descriptive permission from unresolved provider terms and predictive operations."}


def _pit_figure(pit: dict[str, Any]):
    datasets = pit.get("datasets", [])
    fig, ax = plt.subplots(figsize=(12, 5.1))
    ax.set_xlim(0, 12); ax.set_ylim(0, 5.1); ax.axis("off")
    ax.set_title("PIT evidence limitations · observation date is not availability time", loc="left", pad=16)
    stages = [(1.0, "Observation\nlabel", "stored", "#326a8c"),
              (4.0, "Publication /\nfirst available", "unknown", "#b85050"),
              (7.2, "Prediction\ncutoff", "not comparable", "#a77a22"),
              (10.4, "Revision /\nvintage", "history missing", "#b85050")]
    y = 3.25
    for x, title, subtitle, color in stages:
        _box(ax, x - .75, y, 1.5, 1.0, title, subtitle, color, title_size=8, body_size=7)
    for i in range(3): _arrow(ax, (stages[i][0] + .85, y + .5), (stages[i+1][0] - .85, y + .5), dashed=True)
    names = [d.get("dataset_id", "dataset") for d in datasets]
    status = [d.get("timestamp_claims", {}).get("source_available_at", {}).get("status", "UNKNOWN") for d in datasets]
    ax.text(6, 2.2, "Source availability evidence status", ha="center", fontsize=10, weight="bold")
    ax.text(6, 1.68, " · ".join(f"{n}: {s}" for n, s in zip(names, status)) or "Phase 73: historical PIT blocked for all predictive datasets",
            ha="center", fontsize=8, wrap=True)
    ax.text(6, .8, "Chronological ordering and causal math do not prove what a researcher could know at that historical cutoff.",
            ha="center", fontsize=9, color="#374151", wrap=True)
    return fig, {"type": "PROTOCOL", "sample_size": None,
                 "interpretation": "Historical source availability and revision histories are unknown; no timestamp is inferred from observation labels or ingestion times."}


def _ml_figure(method: dict[str, Any]):
    mode = next(m for m in method["modes"] if m.get("mode_id", m.get("mode")) == "RETROSPECTIVE_EXPLORATORY")
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    ax.set_xlim(0, 11.5); ax.set_ylim(0, 5.2); ax.axis("off")
    ax.set_title("Exploratory ML eligibility · operation rights unresolved", loc="left", pad=16)
    stages = [
        ("Dataset use", "owner scope only", "#a77a22"),
        ("Target\nconstruction", "UNVERIFIED", "#b85050"),
        ("Model\ntraining", "UNVERIFIED", "#b85050"),
        ("Evaluation /\nscoring", "UNVERIFIED", "#b85050"),
    ]
    xs = [.3, 3.15, 6.0, 8.85]
    for i, (title, sub, color) in enumerate(stages):
        _box(ax, xs[i], 2.55, 2.25, 1.25, title, sub, color, title_size=8.5, body_size=7.5)
        if i < 3: _arrow(ax, (xs[i] + 2.28, 3.18), (xs[i+1] - .05, 3.18), color="#b85050")
    ax.text(5.75, 1.6, mode.get("readiness", "BLOCKED"), ha="center", color="#9f3434", weight="bold", fontsize=10, wrap=True)
    ax.text(5.75, .8, "No empirical target, model fit, prediction, or score is authorized by a retrospective-exploratory label.",
            ha="center", fontsize=9, wrap=True)
    return fig, {"type": "PROTOCOL", "sample_size": None,
                 "interpretation": "The current authorization record does not clear target construction, training, or evaluation, so empirical exploratory ML remains blocked."}


def _execution_figure():
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.set_xlim(0, 12); ax.set_ylim(0, 4.8); ax.axis("off")
    ax.set_title("Research execution boundary · claim and operation gates precede data access", loc="left", pad=16)
    stages = [
        ("Request", "dataset · operation\nmode · claim", "#326a8c"),
        ("Rights", "scoped evidence\nper operation", "#b85050"),
        ("PIT / target", "only for claims\nthat require them", "#a77a22"),
        ("Exposure", "integrity / future\ncohort checks", "#a77a22"),
        ("Execution", "only after every\nrequired gate", "#287a63"),
    ]
    xs = [.25, 2.65, 5.05, 7.45, 9.85]
    for i, (title, sub, color) in enumerate(stages):
        _box(ax, xs[i], 2.0, 1.85, 1.35, title, sub, color, title_size=9, body_size=7)
        if i < 4: _arrow(ax, (xs[i] + 1.88, 2.68), (xs[i+1] - .05, 2.68))
    ax.text(6, 1.2, "Any missing, unknown, contradicted, mismatched, or restricted evidence fails closed for that operation or claim.",
            ha="center", fontsize=9, color="#374151", wrap=True)
    ax.text(6, .55, "Descriptive operations can proceed with unknown PIT when descriptive authorization is recorded; their claim remains DESCRIPTIVE_ONLY.",
            ha="center", fontsize=8, color="#374151", wrap=True)
    return fig, {"type": "PROTOCOL", "sample_size": None,
                 "interpretation": "Mode selection never grants permission; eligibility is evaluated for the requested operation and claim before execution."}


def main() -> None:
    _font()
    rights_path = GOV / "source_rights_matrix.json"
    prov_path = GOV / "provenance_evidence.json"
    method_path = METHOD / "research_mode_specification.json"
    operation_path = METHOD / "operation_eligibility.json"
    limitations_path = METHOD / "research_limitations.json"
    pit_path = PHASE73 / "pit_evidence.json"
    rights, prov, method = _json(rights_path), _json(prov_path), _json(method_path)
    operation, limitations, pit = _json(operation_path), _json(limitations_path), _json(pit_path)
    source_paths = [rights_path, prov_path, method_path, operation_path, limitations_path, pit_path,
                    ROOT / "research/features/data_use_authorization.json",
                    ROOT / "research/eligibility/phase73/dataset_eligibility_matrix.json",
                    ROOT / "research/eligibility/phase73/evaluation_integrity.json",
                    ROOT / "docs/CODEX_QUANT_PHASE74_SCRAPED_DATA_RESEARCH_POLICY.md",
                    Path(__file__), ROOT / "src/quant/eda/features/benchmark/figure_export.py",
                    ROOT / "src/quant/eda/features/benchmark/runner.py",
                    ROOT / "src/quant/eda/features/benchmark/research_modes.py",
                    ROOT / "src/quant/eda/features/benchmark/eligibility.py"]
    sources = {str(p.relative_to(ROOT)): _sha(p) for p in source_paths}
    renderers = [_source_figure(rights), _mode_figure(method), _rights_figure(rights),
                 _pit_figure(pit), _ml_figure(method), _execution_figure()]
    date, timestamp = _date()
    OUT.mkdir(parents=True, exist_ok=True)
    figure_records = []
    for fig_id, (figure, metadata) in zip(FIGURES, renderers):
        figure.text(.995, .006, "PROTOCOL", ha="right", va="bottom", fontsize=7,
                    weight="bold", color="#29445f")
        stem, version = _figure_stem(OUT, date, fig_id)
        exported = export_figure(figure, output_directory=OUT, basename=stem, dpi=300)
        output_paths = [str(item["path"].relative_to(ROOT)) for item in exported]
        figure_records.append({
            "figure_id": fig_id, "phase": 74, "generated_at_utc": timestamp,
            "source_paths": list(sources), "source_hashes": sources,
            "output_paths": output_paths,
            "output_hashes": {str(item["path"].relative_to(ROOT)): item["sha256"] for item in exported},
            "scope": "Repository-local provenance, authorization, and research protocol evidence; no empirical model outcomes.",
            "configuration": {"dpi": 300, "matplotlib_backend": "Agg", "version": version},
            "type": metadata["type"], "sample_size": metadata["sample_size"],
            "code_revision": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                             check=True, capture_output=True, text=True).stdout.strip(),
            "interpretation": metadata["interpretation"],
            "limitations": [
                "PROTOCOL figure: displays evidence classifications and requirements, not empirical performance.",
                "Repository-local source labels and owner attestation do not independently establish provider terms.",
                "Unknown historical availability remains unknown; no availability timestamps are inferred.",
            ],
        })
    manifest = {"schema_version": 1, "phase": 74, "generated_at_utc": timestamp,
                "code_revision": figure_records[0]["code_revision"], "figures": figure_records}
    manifest_path = OUT / "figure_manifest.json"
    if manifest_path.exists():
        existing = _json(manifest_path)
        previous = list(existing.get("figures", []))
        for prior in existing.get("prior_versions", []):
            previous.extend(prior.get("figures", []))
        manifest["figures"] = previous + figure_records
    manifest_path.write_text(_canonical_json(manifest), encoding="utf-8")
    # Keep figure-generation provenance validation deterministic and explicit.
    for figure in figure_records:
        _verify_output_hashes(ROOT, figure["output_hashes"])
    print(json.dumps({"generated_at_utc": timestamp, "figures": len(figure_records),
                      "outputs": [f["output_paths"] for f in figure_records]}, indent=2))


if __name__ == "__main__":
    main()
