"""Render Phase 73 evidence summaries and prospective protocols, never results."""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from quant.eda.features.benchmark.figure_export import export_figure

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "research/eligibility/phase73"
OUT = ROOT / "reports/figures/phase73"
DATE = datetime.now(timezone.utc).strftime("%Y-%m-%d")
NOW = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
DATASETS = ["market_prices", "macro_indicators", "cot_positioning", "quant_daily_features"]
LABELS = ["Market prices", "Macro indicators", "COT positioning", "Derived daily features"]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(name: str) -> dict:
    return json.loads((EVIDENCE / name).read_text())


def box(ax, x, y, w, h, title, sub="", color="#2f6f8f"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.03,rounding_size=.04",
                               facecolor=color, edgecolor=color, alpha=.96))
    ax.text(x+w/2, y+h*.62, title, ha="center", va="center", color="white", weight="bold", fontsize=8)
    if sub:
        ax.text(x+w/2, y+h*.27, sub, ha="center", va="center", color="white", fontsize=6.6)


def arrow(ax, a, b, color="#536579", dashed=False):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, linewidth=1.5,
                                 color=color, linestyle="--" if dashed else "-"))


def pit_coverage(pit):
    keys = ["observation_time", "source_publication_time", "source_available_at", "warehouse_ingested_at", "prediction_cutoff"]
    title = ["Observation", "Publication", "Available at", "Warehouse ingest", "Prediction cutoff"]
    fig, ax = plt.subplots(figsize=(12, 5.2))
    codes = {"VERIFIED": 2, "PARTIALLY_VERIFIED": 1, "UNVERIFIED": 0, "CONTRADICTED": -1, "NOT_APPLICABLE": 3}
    colors = ["#ba5353", "#dda63a", "#c95d55", "#68a58c"]
    mat = np.array([[codes[row["timestamp_claims"].get(k, {}).get("status", "UNVERIFIED")] for k in keys]
                    for row in pit["datasets"]])
    ax.imshow(mat, cmap=matplotlib.colors.ListedColormap(["#b84d4d", "#dca43c", "#9eb1bd", "#4b9679"]), vmin=-1, vmax=2, aspect="auto")
    ax.set_xticks(range(len(keys)), title)
    ax.set_yticks(range(len(pit["datasets"])), [x.replace("public.", "") for x in DATASETS])
    labels = {-1: "Contradicted", 0: "Unverified", 1: "Partial", 2: "Verified"}
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, labels[int(mat[i, j])], ha="center", va="center", fontsize=7, color="white" if mat[i,j] in (-1,2) else "#17212b", weight="bold")
    ax.set_title("Historical PIT evidence coverage · snapshot 783:783:", loc="left", weight="bold", fontsize=13)
    ax.tick_params(length=0); ax.set_xticklabels(title, rotation=12, ha="right")
    fig.text(.01, .01, "Current evidence inventory only. An observation label or ingestion timestamp does not establish source availability at a prediction cutoff.", fontsize=8)
    fig.tight_layout(rect=(0, .07, 1, 1))
    return fig, {"type": "EMPIRICAL", "sample_size": None, "scope": "Four local datasets; evidence status categories, no observation sample count."}


def rights_matrix(rights):
    operations = ["descriptive_research", "feature_engineering", "predictive_target_construction", "model_training", "model_evaluation", "research_publication_or_export"]
    names = ["Descriptive", "Feature engineering", "Target construction", "Training", "Evaluation", "Publication / export"]
    rows = {r["operation"]: r for r in rights["operation_decisions"]}
    value = []
    for op in operations:
        row = rows[op]
        value.append(1 if row["status"] == "PARTIALLY_VERIFIED" else 0 if row["status"] == "UNVERIFIED" else -1)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    colors = ["#dca43c" if v == 1 else "#b84d4d" for v in value]
    ax.barh(names, [1]*len(names), color=colors, height=.66)
    labels = ["PARTIAL · owner attested" if v == 1 else "UNVERIFIED · blocked" for v in value]
    for y, label in enumerate(labels): ax.text(.03, y, label, va="center", color="white", weight="bold", fontsize=9)
    ax.set_xlim(0, 1); ax.set_xticks([]); ax.invert_yaxis(); ax.set_title("Operation-specific rights evidence", loc="left", weight="bold", fontsize=13)
    ax.spines[:].set_visible(False)
    fig.text(.01, .01, "Source/vendor rights are not independently verified. Owner attestation for descriptive work is not extended to predictive operations or export.", fontsize=8)
    fig.tight_layout(rect=(0, .07, 1, 1))
    return fig, {"type": "EMPIRICAL", "sample_size": None, "scope": "Repository authorization record states; not a count of contracts."}


def holdout_timeline(exposure):
    fig, ax = plt.subplots(figsize=(11, 5.2))
    intervals = [
        ("XAUUSD", "2016-11-06", "2024-11-19", "Phase 15.3 input/development sample; 5,322 scored origins", "#b84d4d"),
        ("^GSPC", "2019-11-25", "2025-04-02", "Phase 28.2 validation windows; horizons vary", "#b84d4d"),
        ("DX-Y.NYB", "2016-11-07", "2026-11-05", "Source history inspected; exact scored-origin range not reconstructed", "#dca43c"),
    ]
    y = np.arange(len(intervals))[::-1]
    for yi, (label, start, end, note, color) in zip(y, intervals):
        start_dt = datetime.fromisoformat(start); end_dt = datetime.fromisoformat(end)
        ax.plot([start_dt, end_dt], [yi, yi], lw=10, color=color, solid_capstyle="butt")
        ax.text(start_dt, yi + .18, label, ha="left", va="bottom", fontsize=9, weight="bold")
        ax.text(end_dt, yi - .18, note, ha="right", va="top", fontsize=7.5)
    ax.set_xlim(datetime(2016,1,1), datetime(2027,1,1)); ax.set_ylim(-.75, 2.8)
    ax.set_yticks([]); ax.grid(axis="x", color="#d8dee5", linewidth=.7); ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(matplotlib.dates.YearLocator(2)); ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    ax.set_title("Documented historical model / source exposure", loc="left", weight="bold", fontsize=13)
    ax.spines[["left", "right", "top"]].set_visible(False)
    fig.text(.01, .02, "Ranges are evidence-backed samples, not sealed intervals. Phase 9's 504-row XAUUSD segment was also scored but exact dates are unavailable. Macro/COT score history is not established by this review.", fontsize=7.7)
    fig.tight_layout(rect=(0, .08, 1, 1))
    return fig, {"type": "EMPIRICAL", "sample_size": {"XAUUSD_horizon_origin_rows": 5322, "GSPC_paired_origin_records": 3727, "DXY_paired_origin_records": 3727}, "scope": "XAUUSD Phase 15.3, S&P Phase 28.2 and DXY Phase 33 historical exposure evidence; origin counts are as reported and not unique-date counts; no interval is sealed."}


def dependency_graph():
    fig, ax = plt.subplots(figsize=(11, 5.2)); ax.set_xlim(0, 11); ax.set_ylim(0, 5.2); ax.axis("off")
    ax.set_title("Predictive eligibility dependencies · protocol", loc="left", weight="bold", fontsize=13)
    nodes = [("Provenance", "snapshot + lineage", .4, 3.55, "#2f6f8f"), ("PIT", "publication + available-at", 2.5, 3.55, "#b84d4d"), ("Rights", "dataset + operation", 4.6, 3.55, "#b84d4d"), ("Target", "formula + horizon", 6.7, 3.55, "#657aa0"), ("Holdout", "unexposed or future", 4.6, 1.55, "#b84d4d"), ("Execution", "only if all gates pass", 8.8, 2.55, "#9f4545")]
    for title, sub, x, y, c in nodes: box(ax, x, y, 1.75, .85, title, sub, c)
    for a,b in [((2.17,3.97),(2.5,3.97)),((4.27,3.97),(4.6,3.97)),((6.37,3.97),(6.7,3.97)),((8.45,3.97),(9.1,3.4)),((6.35,1.97),(8.9,2.75)),((3.4,3.5),(5.2,2.45)),((5.5,3.5),(5.5,2.45)),((7.7,3.5),(6.2,2.45))]: arrow(ax,a,b)
    ax.text(5.5, .65, "Any missing or failed required gate blocks empirical targets, training, and scoring.", ha="center", fontsize=9, weight="bold")
    return fig, {"type": "PROTOCOL", "sample_size": None, "scope": "Eligibility dependency design."}


def prospective_design(protocol):
    fig, ax = plt.subplots(figsize=(12, 5.2)); ax.set_xlim(0,12); ax.set_ylim(0,5.2); ax.axis("off")
    ax.set_title("Prospective evaluation design · future intervals hypothetical", loc="left", weight="bold", fontsize=13)
    steps = [("Rights", "reviewed, scoped", "#657aa0"), ("Pre-register", "hash hypothesis + rules", "#657aa0"), ("Freeze", "features, target, model", "#657aa0"), ("Capture", "future-only + source clocks", "#2f6f8f"), ("Seal", "log access; hold outcomes", "#2f6f8f"), ("Evaluate", "after cohort matures", "#9f4545")]
    xs = [.25, 2.25, 4.25, 6.25, 8.25, 10.25]
    for i, ((title, sub, c), x) in enumerate(zip(steps, xs)):
        box(ax,x,2.65,1.5,1.0,title,sub,c)
        if i < len(xs)-1: arrow(ax,(x+1.53,3.15),(xs[i+1]-.05,3.15))
    ax.text(6, 1.6, "No prospective observations currently exist in the registered experiment; protocol is not ready.", ha="center", fontsize=9, weight="bold", color="#9f4545")
    ax.text(6, .95, "Illustrated cohort is hypothetical. No dates, outcomes, sample size, target construction, or model run are claimed.", ha="center", fontsize=8)
    return fig, {"type": "PROTOCOL", "sample_size": None, "scope": "Future-only evaluation design; current protocol status: " + protocol["protocol_status"]}


def blocker_matrix(matrix):
    fig, ax = plt.subplots(figsize=(12, 5.4))
    cols = ["Feature engineering", "Source lineage", "Historical PIT", "Predictive rights", "Target", "Evaluation", "Model execution"]
    status_map = {"VERIFIED": 2, "PARTIALLY_VERIFIED": 1, "PARTIALLY_VERIFIED_OWNER_ATTESTED": 1, "UNVERIFIED": 0, "UNKNOWN": 0, "FAIL": -1, "BLOCKED_EVIDENCE": -1, "BLOCKED_OR_UNVERIFIED": -1}
    statuses=[]
    for row in matrix["datasets"]:
        vals=[row["feature_engineering_status"],row["source_lineage_status"],row["historical_pit_status"],row["predictive_use_rights_status"],row["target_construction_status"],row["evaluation_integrity_status"],row["model_execution_eligibility"]]
        statuses.append([status_map.get(str(v).split(";")[0].split(":")[0],0) for v in vals])
    data=np.array(statuses)
    cmap=matplotlib.colors.ListedColormap(["#b84d4d","#aebbc3","#dca43c","#4b9679"])
    norm=matplotlib.colors.BoundaryNorm([-1.5,-.5,.5,1.5,2.5],cmap.N)
    ax.imshow(data,cmap=cmap,norm=norm,aspect="auto")
    ax.set_xticks(range(len(cols)),cols,rotation=18,ha="right"); ax.set_yticks(range(len(matrix["datasets"])),[r["dataset_id"].replace("public.","") for r in matrix["datasets"]])
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            text={-1:"BLOCKED",0:"UNKNOWN",1:"PARTIAL",2:"PASS"}[int(data[i,j])]
            ax.text(j,i,text,ha="center",va="center",fontsize=7,color="white" if data[i,j] in (-1,2) else "#17212b",weight="bold")
    ax.set_title("Remaining research blockers · evidence states, not readiness scores",loc="left",weight="bold",fontsize=13)
    ax.tick_params(length=0); fig.tight_layout()
    return fig,{"type":"EMPIRICAL","sample_size":None,"scope":"Dataset operation gate evidence states; categorical only."}


def main():
    pit=load("pit_evidence.json"); rights=load("rights_target_eligibility.json"); exposure=load("evaluation_integrity.json"); protocol=load("prospective_evaluation_protocol.json"); matrix=load("dataset_eligibility_matrix.json")
    inputs=[EVIDENCE/name for name in ("pit_evidence.json","rights_target_eligibility.json","evaluation_integrity.json","prospective_evaluation_protocol.json","dataset_eligibility_matrix.json")]
    inputs.append(Path(__file__).resolve())
    input_hashes={str(p.relative_to(ROOT)):sha(p) for p in inputs}
    revision=subprocess.run(["git","rev-parse","HEAD"],cwd=ROOT,text=True,capture_output=True,check=True).stdout.strip()
    plots=[("pit_evidence_coverage",pit_coverage(pit)),("operation_rights_matrix",rights_matrix(rights)),("holdout_exposure_timeline",holdout_timeline(exposure)),("predictive_eligibility_dependencies",dependency_graph()),("prospective_evaluation_design",prospective_design(protocol)),("research_blocker_matrix",blocker_matrix(matrix))]
    manifest={"schema_version":1,"phase":73,"generated_at_utc":NOW,"code_revision":revision,"figures":[]}
    OUT.mkdir(parents=True,exist_ok=True)
    for figure_id,(fig,details) in zip([p[0] for p in plots],[p[1] for p in plots]):
        stem=f"{DATE}_phase73_{figure_id}"
        version=1
        while any((OUT/f"{stem}{'' if version==1 else f'_v{version}'}.{ext}").exists() for ext in ("png","svg","pdf")):
            version+=1
        basename=stem if version==1 else f"{stem}_v{version}"
        exports=export_figure(fig,output_directory=OUT,basename=basename,dpi=300)
        manifest["figures"].append({"figure_id":figure_id,"phase":73,"generated_at_utc":NOW,"source_paths":list(input_hashes),"source_hashes":input_hashes,"output_paths":[str(x["path"].relative_to(ROOT)) for x in exports],"output_hashes":{str(x["path"].relative_to(ROOT)):x["sha256"] for x in exports},"dataset_instrument_scope":details["scope"],"figure_configuration":{"dpi":300,"matplotlib_backend":"Agg","version_suffix":version if version>1 else None},"type":details["type"],"sample_size":details["sample_size"],"code_revision":revision,"interpretation":figure_id.replace("_"," "),"limitations":["Evidence reflects repository artifacts only; missing evidence remains unknown.","No empirical target, fit, prediction, score, or performance metric is shown."]})
    manifest_path=OUT/"figure_manifest.json"
    if manifest_path.exists():
        previous=json.loads(manifest_path.read_text())
        archive=OUT/"prior_manifests"
        archive.mkdir(exist_ok=True)
        archived=archive/f"figure_manifest_{sha(manifest_path)[:12]}.json"
        if not archived.exists(): archived.write_bytes(manifest_path.read_bytes())
        manifest["prior_manifest"]={"path":str(archived.relative_to(ROOT)),"sha256":sha(archived),"preserved_figure_versions":len(previous.get("figures",[]))}
    manifest_path.write_text(json.dumps(manifest,indent=2)+"\n")


if __name__=="__main__":
    main()
