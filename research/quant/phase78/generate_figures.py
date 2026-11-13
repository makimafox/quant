"""Generate evidence-backed, protocol-only Phase 78 figures.

No empirical observations or performance results are read by this script.
Existing exports are never overwritten; a version suffix is used on collision.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "reports/figures/phase78"
OUT.mkdir(parents=True, exist_ok=True)
PHASE = ROOT / "research/quant/phase78"
SOURCES = [
    "research/quant/phase78/dataset_eligibility.json",
    "research/quant/phase78/experiment_specification.json",
    "research/quant/phase78/model_experiment.json",
    "research/quant/phase78/feature_ablation.json",
    "research/quant/phase78/research_decisions.json",
    "research/quant/phase78/evaluation_audit.json",
]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(fig, figure_id: str, title: str, interpretation: str, limitation: str):
    date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    base = f"{date}_phase78_{figure_id}"
    version = 1
    while any((OUT / f"{base}{'' if version == 1 else f'_v{version}'}.{ext}").exists()
              for ext in ("png", "svg", "pdf")):
        version += 1
    stem = base if version == 1 else f"{base}_v{version}"
    fig.savefig(OUT / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    return {
        "figure_id": f"phase78_{figure_id}",
        "generation_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_paths": SOURCES + ["research/quant/phase78/generate_figures.py"],
        "source_sha256": {p: sha(ROOT / p) for p in SOURCES + ["research/quant/phase78/generate_figures.py"]},
        "output_paths": [f"reports/figures/phase78/{stem}.{ext}" for ext in ("png", "svg", "pdf")],
        "output_sha256": {f"reports/figures/phase78/{stem}.{ext}": sha(OUT / f"{stem}.{ext}") for ext in ("png", "svg", "pdf")},
        "dataset_instrument_scope": "Repository eligibility evidence; no empirical modeling dataset/instrument selected.",
        "configuration": {"type": "PROTOCOL", "dpi_png": 300, "font_family": "DejaVu Sans"},
        "figure_type": "PROTOCOL",
        "sample_size": None,
        "code_revision": __import__("subprocess").run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
        "title": title,
        "interpretation": interpretation,
        "limitations": limitation,
    }


def box(ax, xy, width, height, text, color="#eaf1f8", edge="#243b53", fontsize=10):
    patch = FancyBboxPatch(xy, width, height, boxstyle="round,pad=0.03,rounding_size=0.04",
                           linewidth=1.2, edgecolor=edge, facecolor=color)
    ax.add_patch(patch)
    ax.text(xy[0] + width/2, xy[1] + height/2, text, ha="center", va="center", fontsize=fontsize, wrap=True)


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    manifest_path = OUT / "figure_manifest.json"
    previous_manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    previous_figures = previous_manifest.get("figures", []) + previous_manifest.get("superseded_exports", [])
    figures = []

    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    ax.axis("off")
    ax.set_xlim(0, 10); ax.set_ylim(0, 5)
    ax.text(0.2, 4.55, "Dataset eligibility — Phase 78", fontsize=18, weight="bold", color="#17324d")
    ax.text(0.2, 4.14, "Phase 74 predictive execution gates (current evidence)", fontsize=10, color="#52677d")
    rows = [("G1 · feature engineering", "PASS*", "#d9f0e2"), ("G2 · source lineage", "PASS*", "#d9f0e2"),
            ("G3 · historical PIT", "UNKNOWN", "#fff0cc"), ("G4 · predictive rights", "UNKNOWN", "#fff0cc"),
            ("G5 · target permission", "UNKNOWN", "#fff0cc"), ("G6 · evaluation interval", "FAIL", "#f8d7da"),
            ("G7 · model execution", "UNKNOWN", "#fff0cc")]
    for i, (label, status, color) in enumerate(rows):
        y = 3.65 - i*.45
        ax.text(.35, y, label, va="center", fontsize=10)
        box(ax, (6.2, y-.16), 2.3, .32, status, color, edge="#66788a", fontsize=9)
    ax.text(.35, .30, "* PASS applies only to previously verified matrices; it does not establish predictive eligibility.", fontsize=8, color="#52677d")
    figures.append(save(fig, "dataset_eligibility", "Dataset eligibility", "No reviewed dataset passes the complete predictive gate set.", "Evidence is repository-local; no new full warehouse scan was performed."))

    fig, ax = plt.subplots(figsize=(11, 4.6)); ax.axis("off"); ax.set_xlim(0, 11); ax.set_ylim(0, 4.6)
    ax.text(.2, 4.15, "Frozen experiment protocol — execution blocked", fontsize=17, weight="bold", color="#17324d")
    box(ax, (.3, 2.5), 2.1, 1.0, "Candidate task\n5-row realized volatility", "#eaf1f8")
    box(ax, (3.0, 2.5), 2.1, 1.0, "Baselines\ntraining mean · EWMA", "#eaf1f8")
    box(ax, (5.7, 2.5), 2.1, 1.0, "Candidate\nRidge α = 1", "#eaf1f8")
    box(ax, (8.4, 2.5), 2.1, 1.0, "Compare\nQLIKE · MAE · RMSE", "#eaf1f8")
    for x in (2.45, 5.15, 7.85):
        ax.annotate("", xy=(x+.45, 3), xytext=(x, 3), arrowprops={"arrowstyle":"->", "lw":1.4, "color":"#52677d"})
    box(ax, (2.6, .75), 5.8, .85, "BLOCKED BEFORE TARGET CONSTRUCTION\nG3/G4/G5/G7 UNKNOWN · G6 FAIL", "#f8d7da", edge="#a33a45", fontsize=11)
    ax.text(.3, .25, "No empirical labels, fits, scores or performance curves are represented.", fontsize=9, color="#52677d")
    figures.append(save(fig, "experiment_design", "Experiment design", "The protocol reuses existing Phase 72 adapters and remains gated before target construction.", "Candidate dataset, instrument, snapshot, feature IDs and fold dates are unset."))

    fig, ax = plt.subplots(figsize=(10.5, 4.1)); ax.axis("off"); ax.set_xlim(0, 10.5); ax.set_ylim(0, 4.1)
    ax.text(.2, 3.65, "Chronological evaluation — protocol schematic", fontsize=17, weight="bold", color="#17324d")
    ax.text(.2, 3.25, "Illustrative order only; no observed sample sizes or dates", fontsize=9, color="#52677d")
    y, h = 2.0, .72
    box(ax, (.35, y), 4.6, h, "TRAIN · fit preprocessing and model", "#d9f0e2")
    box(ax, (5.65, y), 1.7, h, "VALIDATION", "#fff0cc")
    box(ax, (8.05, y), 2.0, h, "FINAL TEST\nexposure status\nmust be verified", "#eaf1f8", fontsize=8)
    ax.text(5.3, 2.92, "5-row purge + embargo", ha="center", va="center", fontsize=7, color="#a33a45")
    ax.text(7.7, 2.92, "5-row purge + embargo", ha="center", va="center", fontsize=7, color="#a33a45")
    ax.annotate("time →", xy=(10.0, 1.4), xytext=(.4, 1.4), arrowprops={"arrowstyle":"->", "lw":1.5, "color":"#52677d"}, va="center", color="#52677d")
    ax.text(.4, .65, "Feature available by cutoff · target strictly future · no shuffling · train-only preprocessing", fontsize=9, color="#17324d")
    figures.append(save(fig, "chronological_splits", "Chronological splits", "Splits must be forward in time and apply target-horizon purging and embargo.", "Schematic is not an executed split and does not establish eligible interval boundaries."))

    fig, ax = plt.subplots(figsize=(9.2, 4.6)); ax.axis("off"); ax.set_xlim(0, 9.2); ax.set_ylim(0, 4.6)
    ax.text(.3, 4.05, "Phase 78 research decision", fontsize=18, weight="bold", color="#17324d")
    box(ax, (.45, 2.25), 8.3, 1.1, "NO ELIGIBLE DATASET", "#fff0cc", edge="#ad7a00", fontsize=19)
    ax.text(.6, 1.7, "0 of 5 reviewed warehouse relations pass predictive eligibility", fontsize=11, color="#17324d")
    ax.text(.6, 1.15, "No targets constructed · no models fitted · no scores generated", fontsize=10, color="#52677d")
    ax.text(.6, .55, "Resume after verified rights + PIT timing + target contract + eligible evaluation isolation", fontsize=9, color="#52677d")
    figures.append(save(fig, "research_decision_summary", "Research decision summary", "The defensible Phase 78 outcome is an eligibility block, not a predictive finding.", "No statement is made about predictive performance; owner attestation alone does not clear the gates."))

    all_versions = previous_figures + figures
    latest_by_id = {item["figure_id"]: item for item in all_versions}
    final_figures = list(latest_by_id.values())
    final_paths = {path for item in final_figures for path in item["output_paths"]}
    superseded = []
    for item in all_versions:
        if any(path not in final_paths for path in item["output_paths"]):
            old = dict(item)
            old["superseded"] = True
            old["superseded_reason"] = "A later protocol export fixes layout or records updated generator provenance; these original files and hashes are preserved."
            superseded.append(old)
    manifest = {
        "phase": 78,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "figure_count": len(final_figures),
        "figures": final_figures,
        "superseded_exports": superseded,
        "limitations": ["All exports are protocol figures; no empirical model performance was observed.", "PNG, SVG and PDF variants share a basename and are hash-recorded."],
    }
    (OUT / "figure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"figure_count": len(figures), "manifest": "reports/figures/phase78/figure_manifest.json"}))


if __name__ == "__main__":
    main()
