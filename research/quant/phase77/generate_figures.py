"""Generate Phase 77 figure exports from verified, hashed research summaries."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from quant.eda.features.temporal_diagnostics import next_export_basename


ROOT = Path(__file__).resolve().parents[3]
RESEARCH = ROOT / "research/quant/phase77"
OUT = ROOT / "reports/figures/phase77"
INSTRUMENTS = ["XAUUSD", "XAGUSD", "^GSPC", "^VIX", "DX-Y.NYB"]
COLORS = {"log_return": "#4C78A8", "absolute_log_return": "#F58518",
          "squared_log_return": "#E45756", "log_high_low_range": "#54A24B",
          "close_scaled_range": "#72B7B2", "feature": "#B279A2"}


def _read(name: str):
    return json.loads((RESEARCH / name).read_text())


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _acf(payload: dict, instrument: str, series: str, lag: int) -> float:
    item = payload["per_instrument"][instrument][series]["acf"][str(lag)]["estimate"]
    return np.nan if item is None else float(item)


def _style(fig, title: str, subtitle: str):
    fig.suptitle(title, x=.08, y=.98, ha="left", fontsize=15, fontweight="bold")
    fig.text(.08, .925, subtitle, ha="left", va="top", fontsize=9, color="#555555")
    fig.subplots_adjust(top=.84, bottom=.14, left=.12, right=.97, hspace=.35)


def _snapshot_figure(snapshot):
    frozen = snapshot["snapshots"][0]
    current = snapshot["snapshots"][1]
    coverage = snapshot["aggregate_coverage_comparison"]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    x = np.arange(len(INSTRUMENTS))
    old = [coverage[s]["phase75_feature_matrix_observation_index"]["row_count"] for s in INSTRUMENTS]
    new = [coverage[s]["phase77_raw_cohort"]["row_count"] for s in INSTRUMENTS]
    w = .36
    ax.bar(x-w/2, old, w, label="Frozen 783 feature-matrix index", color="#9AA0A6")
    ax.bar(x+w/2, new, w, label="Current 787 raw cohort", color="#4C78A8")
    ax.set_xticks(x, INSTRUMENTS)
    ax.set_ylabel("Rows")
    ax.set_title("Coverage aggregates match; full-source fingerprints differ", loc="left", fontsize=11)
    ax.legend(frameon=False, ncol=2, loc="upper right")
    ax.text(.01, -.23,
            f"Frozen {frozen['snapshot_id']} · {frozen['fingerprint'][:12]}…    "
            f"Current {current['snapshot_id']} · {current['fingerprint'][:12]}…\n"
            "Equal row counts and date bounds do not identify additions, revisions, or removals.",
            transform=ax.transAxes, fontsize=8.5, color="#555555", va="top")
    _style(fig, "Snapshot evolution", "Frozen Phase 75 baseline and separate Phase 77 cohort; SOURCE_AGGREGATE comparison")
    return fig


def _raw_return_acf(dep):
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.6), sharey=True)
    lags = [1, 5, 20, 21, 40, 42]
    series = ["log_return", "absolute_log_return", "squared_log_return"]
    names = ["Log return", "Absolute log return", "Squared log return"]
    x = np.arange(len(lags)); width = .14
    for j, (key, name) in enumerate(zip(series, names)):
        ax = axes[j]
        for i, inst in enumerate(INSTRUMENTS):
            vals = [_acf(dep, inst, key, lag) for lag in lags]
            ax.bar(x+(i-2)*width, vals, width, label=inst if j == 2 else None,
                   color=plt.get_cmap("tab10")(i), alpha=.9)
        ax.axhline(0, color="#333333", linewidth=.7)
        ax.set_xticks(x, lags)
        ax.set_title(name, loc="left", fontsize=10)
        ax.set_xlabel("Source-row lag")
        if j == 0: ax.set_ylabel("Pearson ACF")
        ax.grid(axis="y", alpha=.2)
    axes[-1].legend(frameon=False, fontsize=8, loc="upper right")
    _style(fig, "Raw return dependence", "Exact source-row ACF; pairwise finite counts are recorded in raw_dependence_analysis.json")
    return fig


def _range_dependence(dep):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    lags = [1, 5, 20, 21, 40, 42]
    for i,inst in enumerate(INSTRUMENTS):
        vals = [_acf(dep, inst, "log_high_low_range", lag) for lag in lags]
        axes[0].plot(lags, vals, marker="o", color=plt.get_cmap("tab10")(i), label=inst, alpha=.9)
    axes[0].set_title("log(high / low): exact-lag ACF", loc="left")
    axes[0].set_xlabel("Source-row lag")
    axes[0].set_ylabel("Pearson ACF")
    axes[0].grid(alpha=.2)
    for i,inst in enumerate(INSTRUMENTS):
        vals = [_acf(dep, inst, "close_scaled_range", lag) for lag in lags]
        axes[0].plot(lags, vals, marker="s", linestyle="--", color=plt.get_cmap("tab10")(i), alpha=.55)
    from matplotlib.lines import Line2D
    handles=[Line2D([0],[0],color=plt.get_cmap("tab10")(i),marker="o",label=inst) for i,inst in enumerate(INSTRUMENTS)]
    handles += [Line2D([0],[0],color="#333333",marker="o",label="log(high / low)"),
                Line2D([0],[0],color="#333333",marker="s",linestyle="--",label="(high − low) / close")]
    axes[0].legend(handles=handles,frameon=False,fontsize=7.5,ncol=2)
    for key, label, color in [("log_high_low_range", "log(high / low)", COLORS["log_high_low_range"]),
                              ("close_scaled_range", "(high − low) / close", COLORS["close_scaled_range"])]:
        # Use median range and 99th percentile as concise distribution summaries.
        med = [dep["per_instrument"][i][key]["quantiles_01_25_50_75_99"]["0.5"] for i in INSTRUMENTS]
        q99 = [dep["per_instrument"][i][key]["quantiles_01_25_50_75_99"]["0.99"] for i in INSTRUMENTS]
        axes[1].plot(np.arange(len(INSTRUMENTS)), med, marker="o", label=f"{label}: median", color=color)
        axes[1].plot(np.arange(len(INSTRUMENTS)), q99, marker="s", linestyle="--", label=f"{label}: 99th pct", color=color)
    axes[1].set_xticks(np.arange(len(INSTRUMENTS)), INSTRUMENTS, rotation=20)
    axes[1].set_ylabel("Range transform")
    axes[1].set_title("Empirical distribution summaries", loc="left")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(axis="y", alpha=.2)
    _style(fig, "Raw range dynamics", "Range transforms are distinct; left panel compares persistence, right panel shows median and 99th percentile")
    return fig


def _raw_vs_feature(dep, rel):
    fig, ax = plt.subplots(figsize=(11, 6))
    pairs = ["log_return__vs__realized_volatility_20",
             "log_high_low_range__vs__parkinson_volatility_20"]
    lags = [1, 5, 20, 21, 40, 42]
    lag_positions = np.arange(len(lags))
    for p in pairs:
        inst_values = []
        for inst in INSTRUMENTS:
            entry = rel["per_instrument"][inst]["matched_row_lag_acf"][p]
            # Each pair records raw and feature ACF separately at matched exact lags.
            if inst == INSTRUMENTS[0]:
                raw_key, feat_key = p.split("__vs__")
            break
        raw_means, feature_means, change_means = [], [], []
        for lag in lags:
            rvals=[]; fvals=[]; cvals=[]
            for inst in INSTRUMENTS:
                entry=rel["per_instrument"][inst]["matched_row_lag_acf"][p][str(lag)]
                rvals.append(entry["raw_input"]["estimate"])
                fvals.append(entry["feature_level"]["estimate"])
                change = rel["per_instrument"][inst]["features"][feat_key]["feature_change"]["summary"]["acf"][str(lag)]["estimate"]
                cvals.append(change)
            raw_means.append(np.nanmean(rvals)); feature_means.append(np.nanmean(fvals)); change_means.append(np.nanmean(cvals))
        raw_label={"log_return":"log return","absolute_log_return":"absolute return","log_high_low_range":"log range"}[raw_key]
        feature_label={"realized_volatility_20":"realized volatility 20 / return","parkinson_volatility_20":"Parkinson volatility 20 / log range"}[feat_key]
        ax.plot(lag_positions, raw_means, marker="o", linestyle="--", alpha=.75, label=raw_label)
        ax.plot(lag_positions, feature_means, marker="s", label=f"{feature_label} level")
        ax.plot(lag_positions, change_means, marker="^", linestyle=":", label=f"Δ {feature_label}")
    ax.set_xticks(lag_positions, lags)
    ax.set_xlabel("Matched source-row lag")
    ax.set_ylabel("Mean within-instrument Pearson ACF")
    ax.axhline(0, color="#333333", linewidth=.7)
    ax.grid(alpha=.2)
    _style(fig, "Raw inputs and rolling features", "Descriptive averages across five separate instrument estimates; raw inputs, feature levels, and adjacent feature changes are distinct estimands")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(.5,-.19))
    fig.subplots_adjust(bottom=.27)
    return fig


def _overlap_protocol():
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.axis("off")
    boxes = [("Raw observations", "Returns and OHLC ranges\nare measured directly"),
             ("Rolling construction", "Adjacent outputs share\nsource rows"),
             ("Observed feature ACF", "Combines overlap, raw\nserial structure, transforms"),
             ("Disjoint windows", "Shared rows removed;\nindependence not implied")]
    positions = [(.04,.56),(.29,.56),(.54,.56),(.54,.20)]
    for (title,body),(x,y) in zip(boxes,positions):
        ax.text(x,y,title+"\n"+body,transform=ax.transAxes,ha="left",va="center",fontsize=10,
                bbox={"boxstyle":"round,pad=.7","facecolor":"#F1F3F4","edgecolor":"#78909C"})
    for a,b in [((.25,.56),(.29,.56)),((.50,.56),(.54,.56)),((.72,.43),(.72,.33))]:
        ax.annotate("",xy=b,xytext=a,xycoords="axes fraction",arrowprops={"arrowstyle":"->","lw":1.6,"color":"#555555"})
    ax.text(.05,.07,"No attribution percentages: nonlinear estimators and dependent raw inputs prevent a unique decomposition under available evidence.",
            transform=ax.transAxes,fontsize=8.5,color="#7A1F1F",wrap=True)
    _style(fig,"Overlap interpretation protocol","PROTOCOL diagram: empirical estimates are reported separately; causal contributions are not identified")
    return fig


def _stability(dep, unc):
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.5), sharey=True)
    series=[("absolute_log_return","|log return|"),("squared_log_return","squared return"),
            ("log_high_low_range","log range")]
    x=np.arange(len(INSTRUMENTS))
    for ax,(key,label) in zip(axes,series):
        full=[]; low=[]; high=[]; first=[]; second=[]
        for inst in INSTRUMENTS:
            full.append(dep["per_instrument"][inst][key]["acf"]["1"]["estimate"])
            first.append(dep["per_instrument"][inst][key]["chronological_halves"][0]["lag1"]["estimate"])
            second.append(dep["per_instrument"][inst][key]["chronological_halves"][1]["lag1"]["estimate"])
            boot=unc["per_instrument"][inst][key]["moving_block_bootstrap"]
            bands=[(v["lower_2_5"],v["upper_97_5"]) for v in boot.values() if v.get("lower_2_5") is not None]
            low.append(min(a for a,b in bands)); high.append(max(b for a,b in bands))
        ax.errorbar(x,full,yerr=[np.array(full)-np.array(low),np.array(high)-np.array(full)],fmt="o",capsize=3,label="Full cohort + block envelope")
        ax.scatter(x-.12,first,marker="s",facecolors="none",edgecolors="#F58518",label="First chronological half")
        ax.scatter(x+.12,second,marker="^",color="#54A24B",label="Second chronological half")
        ax.set_xticks(x,INSTRUMENTS,rotation=25)
        ax.set_title(label,loc="left")
        ax.grid(axis="y",alpha=.2)
        ax.set_xlabel("Instrument")
    axes[0].set_ylabel("Lag-one ACF")
    axes[-1].legend(frameon=False,fontsize=7,loc="lower right")
    _style(fig,"Chronological stability and uncertainty","Full-cohort block-bootstrap envelope spans 20/40/80-row block intervals; half-sample markers show temporal variation. Intervals are sensitivity summaries, not guaranteed coverage.")
    return fig


def _evidence_summary(snapshot, dep, rel):
    fig, ax = plt.subplots(figsize=(10.5, 5.6)); ax.axis("off")
    current=snapshot["snapshots"][1]
    rows=[
        ("Verified",f"Read-only cohort {current['snapshot_id']}; {current['row_count']:,} OHLC rows; five instruments; no duplicate keys or invalid OHLC."),
        ("Observed","Absolute/squared-return, raw-range, feature-level, and feature-change dependence varies by instrument and transformation."),
        ("Supported","Rolling overlap contributes mechanically; disjoint-window feature sequences still show dependence in some series."),
        ("Unidentified","Relative causal contribution of overlap, raw serial structure, nonlinear transforms, and regimes."),
        ("Unsupported","Predictive alpha, PIT-valid backtesting, or new feature justification from descriptive evidence."),
        ("Snapshot change","Coverage aggregates match; fingerprints differ; exact row additions/revisions/removals are unknown."),
    ]
    y=.82
    for title,body in rows:
        ax.text(.03,y,title,transform=ax.transAxes,fontweight="bold",fontsize=10,color="#2F4B7C")
        ax.text(.22,y,body,transform=ax.transAxes,fontsize=9,va="center",wrap=True)
        y-=.135
    _style(fig,"Phase 77 evidence summary","Classification: RAW_DEPENDENCE_ESTABLISHED · historical descriptive only")
    return fig


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    snapshot=_read("snapshot_comparison_manifest.json")
    dep=_read("raw_dependence_analysis.json")
    rel=_read("raw_feature_relationships.json")
    unc=_read("statistical_uncertainty.json")
    generated=datetime.now(timezone.utc).isoformat().replace("+00:00","Z")
    specs=[
        ("phase77_snapshot_evolution",_snapshot_figure(snapshot),["snapshot_comparison_manifest.json","raw_cohort_manifest.json"] ,"EMPIRICAL","Five-instrument row counts and date bounds match; fingerprints differ; row changes cannot be classified."),
        ("phase77_raw_return_acf",_raw_return_acf(dep),["raw_dependence_analysis.json"],"EMPIRICAL","Raw return, absolute-return, and squared-return exact-lag dependence varies by instrument."),
        ("phase77_raw_range_dependence",_range_dependence(dep),["raw_dependence_analysis.json"],"EMPIRICAL","Raw high-low range transforms are persistent; range definitions are distinct."),
        ("phase77_raw_vs_feature_persistence",_raw_vs_feature(dep,rel),["raw_dependence_analysis.json","raw_feature_relationships.json"],"EMPIRICAL","Rolling-feature ACF exceeds or differs from raw-input ACF in many comparisons; means are display summaries only."),
        ("phase77_overlap_decomposition",_overlap_protocol(),["research_protocol.json","raw_feature_relationships.json"],"PROTOCOL","Construction and disjoint-window behavior are characterized without unsupported attribution percentages."),
        ("phase77_chronological_stability",_stability(dep,unc),["raw_dependence_analysis.json","raw_feature_relationships.json","statistical_uncertainty.json"],"EMPIRICAL","Chronological halves and block-length sensitivity show descriptive variation; intervals are not guaranteed under nonstationarity."),
        ("phase77_research_evidence_summary",_evidence_summary(snapshot,dep,rel),["snapshot_comparison_manifest.json","raw_dependence_analysis.json","raw_feature_relationships.json","research_decisions.json"],"EMPIRICAL","Summary of verified descriptive evidence, unresolved attribution, and unsupported predictive claims."),
    ]
    entries=[]
    for figure_id,fig,source_names,kind,interpretation in specs:
        stem=figure_id
        basename=next_export_basename(OUT,f"2026-11-13_{stem}",extensions=("png","svg","pdf"))
        files=[]
        for ext in ("png","svg","pdf"):
            path=OUT/f"{basename}.{ext}"
            fig.savefig(path,dpi=300 if ext=="png" else None,bbox_inches="tight")
            files.append({"path":str(path.relative_to(ROOT)),"sha256":_sha(path)})
        plt.close(fig)
        entries.append({"figure_id":figure_id,"research_phase":77,"generated_at_utc":generated,
            "source_artifacts":[{"path":str((RESEARCH/name).relative_to(ROOT)) if (RESEARCH/name).exists() else name,
                                  "sha256":_sha(RESEARCH/name) if (RESEARCH/name).exists() else _sha(ROOT/name)} for name in source_names]
                +[{"path":"research/quant/phase77/generate_figures.py","sha256":_sha(Path(__file__))}],
            "output_files":files,"instrument_dataset_scope":"public.market_prices; five daily instruments; snapshot 787:787: unless snapshot comparison shown",
            "figure_configuration":{"matplotlib":"3.11.2","png_dpi":300,"registered_lags":[1,5,20,21,40,42],"display_instruments":INSTRUMENTS},
            "figure_type":kind,"sample_size":12706 if kind=="EMPIRICAL" else None,
            "code_revision":"2c8aba2fe1d6b5accc4eb35b7aaf56c2fedf5afe","interpretation":interpretation,
            "limitations":["Descriptive historical evidence only.","No predictive or point-in-time claim.","Underlying raw observations are not persisted; hashes and source snapshot identify the analyzed cohort."],
            "supersedes":None})
    manifest={"schema_version":"1.0.0","phase":77,"generated_at_utc":generated,"figures":entries}
    (OUT/"figure_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps({"figure_count":len(entries),"export_count":sum(len(e['output_files']) for e in entries),"manifest":"reports/figures/phase77/figure_manifest.json"}))


if __name__=="__main__":
    main()
