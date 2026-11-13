#!/usr/bin/env python3
"""Render Phase 70 descriptive figures from the immutable Phase 69 matrices."""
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
import pandas as pd
import seaborn as sns
from quant.eda.features.quality import verify_matrix_bundle

ROOT = Path(__file__).resolve().parents[3]
SNAP = ROOT / "research/features/matrices/2026-11-13_snapshot_783"
OUT = Path(__file__).resolve().parent
MANIFEST = SNAP / "manifest.json"
REGISTRY = ROOT / "research/features/quality/feature_quality_registry.json"
EXPECTED = {
    "market_prices": "market_prices.csv",
    "macro_indicators": "macro_indicators.csv",
    "cot_positioning": "cot_positioning.csv",
}
COLORS = ["#315a7d", "#d17a3f", "#4b8b78", "#8a6c9f", "#b34d5a", "#72808f"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 11,
                     "axes.labelsize": 9, "figure.dpi": 120, "savefig.dpi": 300,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "svg.fonttype": "none"})
sns.set_theme(style="whitegrid", rc={"grid.alpha": .22})

def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def json_safe(value):
    if isinstance(value, dict): return {str(k):json_safe(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [json_safe(v) for v in value]
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (np.floating,float)): return float(value) if np.isfinite(value) else None
    if pd.isna(value) if not isinstance(value,(str,bytes)) else False: return None
    return value

def load_verified():
    verification = verify_matrix_bundle(SNAP)
    manifest = json.loads(MANIFEST.read_text())
    if manifest.get("database_snapshot_id") != "783:783:":
        raise ValueError("unexpected Phase 69 source snapshot")
    reg_path = ROOT / manifest["global_feature_registry"]["path"]
    if sha(reg_path) != manifest["global_feature_registry"]["sha256"]:
        raise ValueError("global feature registry hash mismatch")
    bundle_reg = SNAP / manifest["feature_registry_path"]
    if sha(bundle_reg) != manifest["feature_registry_sha256"]:
        raise ValueError("snapshot feature registry hash mismatch")
    frames, inputs = {}, {}
    for name, filename in EXPECTED.items():
        path = SNAP / filename
        spec = manifest["matrices"][name]
        if filename != manifest["matrix_files"][name]["path"]:
            raise ValueError(f"matrix path mismatch: {name}")
        if sha(path) != manifest["matrix_files"][name]["sha256"]:
            raise ValueError(f"raw matrix hash mismatch: {name}")
        df = pd.read_csv(path)
        if len(df) != spec["row_count"] or df["source_snapshot_id"].astype(str).nunique() != 1:
            raise ValueError(f"matrix row count or snapshot mismatch: {name}")
        if str(df["source_snapshot_id"].iloc[0]) != spec["source_snapshot_id"]:
            raise ValueError(f"matrix snapshot ID mismatch: {name}")
        if not set(spec["feature_columns"]).issubset(df.columns):
            raise ValueError(f"manifest feature columns missing from {name}")
        if set(df["availability_status"].dropna()) != {"HISTORICAL_DESCRIPTIVE_ONLY"}:
            raise ValueError(f"unexpected eligibility status in {name}")
        df["observation_timestamp"] = pd.to_datetime(df["observation_timestamp"], errors="raise")
        frames[name] = df
        inputs[name] = {"path": str(path.relative_to(ROOT)), "sha256": sha(path),
                        "manifest_matrix_sha256": spec["matrix_sha256"], "rows": len(df)}
    inputs["manifest"] = {"path": str(MANIFEST.relative_to(ROOT)), "sha256": sha(MANIFEST)}
    inputs["feature_registry"] = {"path": str(bundle_reg.relative_to(ROOT)), "sha256": sha(bundle_reg)}
    inputs["quality_registry"] = {"path": str(REGISTRY.relative_to(ROOT)), "sha256": sha(REGISTRY)}
    diagnostic_path=OUT / "diagnostics.json"
    diagnostics=json.loads(diagnostic_path.read_text())
    if diagnostics.get("snapshot_id") != manifest["database_snapshot_id"]:
        raise ValueError("Phase 70 diagnostics refer to another source snapshot")
    for name, filename in EXPECTED.items():
        diagnostic_source=diagnostics.get("inputs",{}).get(filename,{})
        if diagnostic_source.get("sha256") != sha(SNAP / filename) or not diagnostic_source.get("verified"):
            raise ValueError(f"Phase 70 diagnostics input verification failed: {filename}")
    inputs["phase70_diagnostics"]={"path":str(diagnostic_path.relative_to(ROOT)),"sha256":sha(diagnostic_path),
                                   "snapshot_id":diagnostics["snapshot_id"],"source_matrix_hashes_verified":True}
    inputs["bundle_verification"] = {"manifest_sha256": verification["manifest_sha256"],
                                       "snapshot_id": verification["database_snapshot_id"],
                                       "feature_count": verification["feature_count"]}
    return manifest, frames, inputs, diagnostics

def numeric_cols(df):
    meta = {"dataset_id", "instrument_id", "observation_timestamp", "availability_status", "available_at",
            "availability_evidence_ref", "availability_evidence_sha256", "availability_reviewer",
            "data_use_authorization_ref", "data_use_authorization_sha256", "source_snapshot_id",
            "lineage_ref", "source_lineage", "computation_hash", "feature_versions"}
    return [c for c in df if c not in meta and pd.api.types.is_numeric_dtype(df[c])]

def savefig(fig, stem):
    for ext in ("png", "svg", "pdf"):
        fig.savefig(OUT / f"{stem}.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)

def heatmap_coverage(frames, registry):
    rows, labels, group_starts = [], [], []
    family_by_id={item["feature_id"]:item.get("feature_family","unspecified") for item in registry["features"]}
    for dataset, df in frames.items():
        for instrument, grp in df.groupby("instrument_id", sort=True):
            feature_cols=sorted(numeric_cols(grp),key=lambda c:(family_by_id.get(c.split("@")[0],"unspecified"),c))
            previous_family=None
            for col in feature_cols:
                vals = pd.to_numeric(grp[col], errors="coerce")
                rows.append([vals.notna().mean() * 100, int(vals.notna().sum())])
                feat=col.split("@")[0]
                short={"price_path_efficiency_20":"path efficiency", "price_directional_balance_20":"directional balance",
                       "realized_volatility_20":"realized volatility", "parkinson_volatility_20":"Parkinson volatility",
                       "garman_klass_volatility_20":"Garman–Klass volatility", "candle_body_range_fraction":"candle body / range",
                       "open_to_prior_close_log_change":"open / prior close change", "log_range_autocorrelation_1_20":"range autocorrelation",
                       "close_location_value":"close location", "macro_change_acceleration":"change acceleration",
                       "macro_change_directional_balance_20":"directional balance", "macro_change_volatility_20":"change volatility",
                       "macro_native_change":"native change", "cot_noncommercial_spread_share":"noncommercial spread share",
                       "cot_net_position_change":"net position change", "cot_net_position_share":"net position share"}
                family=family_by_id.get(feat,"unspecified")
                if family != previous_family and rows: group_starts.append(len(rows)-1)
                previous_family=family
                group_name=dataset.split(".")[-1].replace("market_prices","market").replace("macro_indicators","macro").replace("cot_positioning","COT")
                labels.append(f"{group_name} · {instrument} · {family} · {short.get(feat,feat)}")
    tab = pd.DataFrame(rows, index=pd.Index(labels, name="Source · instrument · research family · feature"),
                       columns=["Valid observations (%)", "Valid n"])
    annot=tab.apply(lambda row:f"{row['Valid observations (%)']:.1f}%\nn={int(row['Valid n']):,}",axis=1).to_frame("Coverage")
    fig, ax = plt.subplots(figsize=(11, max(8, .30 * len(tab))))
    sns.heatmap(tab[["Valid observations (%)"]], cmap="crest", vmin=0, vmax=100, linewidths=.25,
                annot=annot, fmt="", annot_kws={"size":7},
                cbar_kws={"label": "Valid observations (%)"}, ax=ax)
    ax.set_title("Feature coverage grouped by source, instrument, and research family\nCell labels show valid percentage and effective count")
    ax.set_xlabel(""); ax.set_ylabel("Dataset / instrument / feature")
    ax.tick_params(axis="y",labelsize=7)
    for pos in group_starts:
        if pos > 0: ax.hlines(pos, *ax.get_xlim(), colors="white", linewidth=1.4)
    fig.subplots_adjust(left=.34,right=.88)
    savefig(fig, "figure_01_coverage_heatmap")

def correlations(frames):
    fig, axes = plt.subplots(3, 3, figsize=(21, 18)); axes = axes.flat
    panel_info=[]; k=0
    for dataset, df in frames.items():
        for instrument, grp in df.groupby("instrument_id", sort=True):
            cols=numeric_cols(grp)
            vals=grp[cols].apply(pd.to_numeric, errors="coerce")
            corr=vals.corr(method="spearman", min_periods=2)
            counts=vals.notna().astype(int).T @ vals.notna().astype(int)
            labels=corr.copy().astype(object)
            for row in corr.index:
                for col in corr.columns:
                    labels.loc[row,col] = ("—" if pd.isna(corr.loc[row,col]) else
                                           f"{corr.loc[row,col]:.2f}\nn={int(counts.loc[row,col])}")
            cmap=sns.color_palette("vlag",as_cmap=True); cmap.set_bad("#dddddd")
            sns.heatmap(corr, ax=axes[k], cmap=cmap, vmin=-1, vmax=1, center=0,
                        square=True, annot=labels, fmt="", annot_kws={"size":6},
                        cbar=(k==0), cbar_kws={"label":"Spearman correlation"})
            # Annotate pairwise n separately; undefined pairs remain visibly marked.
            axes[k].set_title(f"{dataset.replace('public.','')} · {instrument} (Spearman; pairwise n shown below)")
            axes[k].tick_params(axis="x", rotation=50, labelsize=7); axes[k].tick_params(axis="y", labelsize=7)
            panel_info.append({"dataset":dataset,"instrument":str(instrument),"features":cols,
                               "pairwise_n":counts.astype(int).to_dict(),"undefined_pairs":corr.isna().sum().to_dict()})
            k+=1
    for ax in list(axes)[k:]: ax.axis("off")
    fig.suptitle("Within-instrument feature correlations", y=1.005, fontsize=15)
    fig.tight_layout(); savefig(fig,"figure_02_correlation_heatmaps")
    return panel_info

def vol_compare(df):
    a="parkinson_volatility_20@1.0.0"; b="garman_klass_volatility_20@1.0.0"
    instruments=sorted(df.instrument_id.unique()); fig,axs=plt.subplots(1,len(instruments),figsize=(15,3.7),squeeze=False)
    stats=[]
    for ax,inst in zip(axs[0],instruments):
        g=df[df.instrument_id==inst]; x=pd.to_numeric(g[a],errors="coerce"); y=pd.to_numeric(g[b],errors="coerce")
        ok=x.notna()&y.notna(); x=x[ok];y=y[ok]
        rho=x.corr(y,method="spearman") if len(x)>1 else np.nan
        # robust limits show central 99.5%; all observations are counted and extremes shown as rug markers.
        hi=float(max(x.quantile(.995),y.quantile(.995))) if len(x) else 1
        ax.scatter(x,y,s=8,alpha=.35,color=COLORS[0],edgecolors="none",rasterized=True)
        ax.set_xlim(left=0,right=hi*1.03);ax.set_ylim(bottom=0,top=hi*1.03);ax.set_aspect("equal",adjustable="box")
        ax.set_title(f"{inst}\nρ={rho:.3f}; n={len(x):,}",fontsize=9)
        offscale=int(((x>hi*1.03)|(y>hi*1.03)).sum())
        if offscale: ax.text(.03,.03,f"off-scale pairs={offscale}",transform=ax.transAxes,fontsize=7,va="bottom")
        stats.append({"instrument":str(inst),"n":len(x),"spearman_rho":float(rho),"display_limit_quantile":.995,
                      "offscale_pair_count":offscale,
                      "x_max":float(x.max()) if len(x) else None,"y_max":float(y.max()) if len(y) else None})
    axs[0,0].set_ylabel("Garman–Klass volatility (20-row; units unspecified)")
    fig.supxlabel("Parkinson volatility (20-row; units unspecified)")
    fig.suptitle("Parkinson and Garman–Klass volatility estimates",y=1.04,fontsize=14)
    fig.text(.5,-.03,"Axis limits show the central 99.5% range; no identity line is shown because comparability of units is unverified. All observations remain in n.",ha="center",fontsize=8)
    fig.tight_layout();savefig(fig,"figure_03_volatility_comparison");return stats

def cpi_shift(df):
    g=df[df.instrument_id.astype(str)=="CPIAUCSL"].sort_values("observation_timestamp").copy()
    col="macro_change_directional_balance_20@1.0.0"; v=pd.to_numeric(g[col],errors="coerce"); mid=len(g)//2
    first_all=v.iloc[:mid];second_all=v.iloc[mid:]
    first=first_all.dropna().to_numpy();second=second_all.dropna().to_numpy()
    pooled=np.sqrt(((len(first)-1)*first.var(ddof=1)+(len(second)-1)*second.var(ddof=1))/(len(first)+len(second)-2)) if len(first)>1 and len(second)>1 else np.nan
    smd=float((second.mean()-first.mean())/pooled) if pooled and np.isfinite(pooled) else None
    fig,axs=plt.subplots(2,1,figsize=(11,7),gridspec_kw={"height_ratios":[2,1]})
    axs[0].plot(g.observation_timestamp,v,color=COLORS[0],lw=1.1);axs[0].axvline(g.observation_timestamp.iloc[mid],color="#555",ls="--",lw=.8)
    axs[0].set_ylabel("Directional balance (unitless, [-1, 1])")
    axs[0].set_title("CPIAUCSL directional balance: chronological record")
    axs[0].text(.01,.97,f"valid n={int(v.notna().sum()):,} · missing n={int(v.isna().sum()):,}",transform=axs[0].transAxes,va="top")
    axs[1].violinplot([first,second],positions=[1,2],showmedians=True,showextrema=True)
    axs[1].set_xticks([1,2],["First chronological half","Second chronological half"])
    axs[1].set_ylabel("Directional balance");axs[1].set_title(f"Observed standardized mean difference = {smd:.3f}; valid n={len(first):,} / {len(second):,}")
    fig.tight_layout();savefig(fig,"figure_04_cpi_distribution_shift")
    return {"instrument":"CPIAUCSL","feature":col,"valid_n":int(v.notna().sum()),"missing_n":int(v.isna().sum()),
            "first_half_rows":len(first_all),"second_half_rows":len(second_all),
            "first_half_n":len(first),"second_half_n":len(second),"smd":smd,
            "first_half_mean":float(first.mean()) if len(first) else None,"second_half_mean":float(second.mean()) if len(second) else None}

def temporal(frames):
    """One instrument per panel-page; every eligible feature gets an independent unit axis."""
    assets=[];meta=[]
    for dataset,df in frames.items():
      for instrument,g0 in df.groupby("instrument_id",sort=True):
        g=g0.sort_values("observation_timestamp").set_index("observation_timestamp")
        feats=numeric_cols(g)
        ncols=3; nrows=int(np.ceil(len(feats)/ncols))
        fig,axes=plt.subplots(nrows,ncols,figsize=(15,3.1*nrows),squeeze=False,sharex=False)
        for j,f in enumerate(feats):
            ax=axes.flat[j];s=pd.to_numeric(g[f],errors="coerce");roll=s.rolling(60,min_periods=40)
            med=roll.median();lo=roll.quantile(.25);hi=roll.quantile(.75)
            ax.fill_between(g.index,lo,hi,color=COLORS[j%len(COLORS)],alpha=.18)
            ax.plot(g.index,med,color=COLORS[j%len(COLORS)],lw=1)
            ax.set_title(f.split("@")[0].replace("_"," "),fontsize=8)
            ax.set_ylabel("Feature value (units per registry)",fontsize=7);ax.tick_params(axis="x",labelrotation=35,labelsize=6)
            ax.text(.02,.96,f"valid {s.notna().sum():,} · missing {s.isna().sum():,}",transform=ax.transAxes,va="top",fontsize=6)
            meta.append({"dataset":dataset,"instrument":str(instrument),"feature":f,"window_rows":60,"min_periods":40,
                         "valid_n":int(s.notna().sum()),"missing_n":int(s.isna().sum())})
        for ax in list(axes.flat)[len(feats):]:ax.axis("off")
        fig.suptitle(f"Trailing 60-row median and IQR · {dataset} · {instrument}",y=1.003,fontsize=13)
        fig.tight_layout()
        stem=f"figure_05_temporal_{dataset.split('.')[-1]}_{str(instrument).replace('^','') }"
        savefig(fig,stem)
        assets.append(stem)
    return meta,assets

def quality_overview(registry):
    features=registry["features"]
    disp={"RETAIN":0,"RETAIN_WITH_WARNING":1,"DEPRIORITIZE_AS_REDUNDANT":2}
    rows=[]
    for f in features:
        status=f.get("recommended_descriptive_library_disposition","REQUIRES_FURTHER_EVIDENCE")
        rows.append({"feature":f["feature_id"],"family":f.get("feature_family","unspecified"),"group":f.get("source_dataset","unknown").replace("public.",""),"status":status})
    d=pd.DataFrame(rows).sort_values(["group","family","feature"])
    colors={"RETAIN":"#4b8b78","RETAIN_WITH_WARNING":"#d17a3f","DEPRIORITIZE_AS_REDUNDANT":"#8a6c9f","REQUIRES_FURTHER_EVIDENCE":"#72808f"}
    d["family_dataset"]=d["family"]+" · "+d["group"]
    tab=pd.crosstab(d.family_dataset,d.status).reindex(columns=list(colors),fill_value=0)
    fig,ax=plt.subplots(figsize=(13,5.5));sns.heatmap(tab,cmap="Blues",annot=True,fmt="d",linewidths=.5,
                                                   cbar_kws={"label":"Feature count"},ax=ax)
    ax.set_xlabel("Curated disposition");ax.set_ylabel("Feature family / dataset")
    ax.set_xticklabels([x.replace("_"," ") for x in tab.columns],rotation=15,ha="right",fontsize=8)
    ax.set_yticklabels(tab.index,rotation=0,fontsize=8)
    counts=d.status.value_counts().to_dict();ax.set_title("Descriptive feature governance disposition\n"+" · ".join(f"{k}: {counts.get(k,0)}" for k in ["RETAIN","RETAIN_WITH_WARNING","DEPRIORITIZE_AS_REDUNDANT"]))
    fig.tight_layout();savefig(fig,"figure_06_feature_quality_overview")

def family_diversity(df, registry):
    family={f["feature_id"]:f.get("feature_family","unspecified") for f in registry["features"]}
    records=[]
    for dataset,g in df.groupby("dataset_id") if "dataset_id" in df else []: pass
    # Combine only within individual dataset/instrument groups, then summarize absolute Spearman correlations.
    for ds, frame in df.items():
        for inst,g in frame.groupby("instrument_id"):
            cols=numeric_cols(g); x=g[cols].apply(pd.to_numeric,errors="coerce"); corr=x.corr(method="spearman",min_periods=2).abs()
            for i,a in enumerate(cols):
                for b in cols[i+1:]:
                    fa=family.get(a.split("@")[0],"unspecified");fb=family.get(b.split("@")[0],"unspecified")
                    if pd.notna(corr.loc[a,b]): records.append((fa,fb,float(corr.loc[a,b])))
    # Family-to-family median absolute correlation; source groups are never joined.
    families=sorted(set(family.get(c.split("@")[0],"unspecified") for frame in df.values() for c in numeric_cols(frame)))
    matrix=pd.DataFrame(np.nan,index=families,columns=families)
    for a in families:
      for b in families:
        vals=[r[2] for r in records if (r[0]==a and r[1]==b) or (r[0]==b and r[1]==a)]
        if vals:matrix.loc[a,b]=np.median(vals)
    fig,ax=plt.subplots(figsize=(9,7));sns.heatmap(matrix,cmap="mako",vmin=0,vmax=1,annot=True,fmt=".2f",mask=matrix.isna(),
                                                   cbar_kws={"label":"Median |Spearman ρ| over within-series feature pairs"},ax=ax)
    ax.set_title("Descriptive feature-family similarity\nPairs computed within source series; blank = no within-series pair")
    ax.set_xlabel("Feature family");ax.set_ylabel("Feature family")
    ax.set_xticklabels(ax.get_xticklabels(),rotation=35,ha="right");fig.tight_layout();savefig(fig,"figure_07_feature_family_diversity")
    return {"method":"median absolute Spearman correlation over feature pairs within instrument series; no cross-source joins, causal or predictive interpretation",
            "source_series_count":sum(int(frame.instrument_id.nunique()) for frame in df.values()),"pair_count":len(records),"families":families,
            "matrix":matrix.where(matrix.notna(),None).to_dict()}

def main():
    manifest,frames,inputs,diagnostics=load_verified()
    # Dataset groups remain separate. Figure 2 uses panels for each series (all three datasets).
    registry=json.loads(REGISTRY.read_text())
    coverage_frames=frames
    heatmap_coverage(coverage_frames,registry)
    corr_meta=correlations(frames)
    vol_meta=vol_compare(frames["market_prices"])
    cpi_meta=cpi_shift(frames["macro_indicators"])
    diagnostic_volatility={row["instrument"]:row for row in diagnostics["volatility_comparison"]}
    for row in vol_meta:
        expected=diagnostic_volatility.get(row["instrument"])
        if expected is None or not np.isclose(row["spearman_rho"],expected["spearman_rho"],atol=1e-12):
            raise ValueError(f"volatility figure disagrees with verified diagnostics: {row['instrument']}")
    diagnostic_cpi=diagnostics["cpiaucsl_distribution_shift"]
    if (cpi_meta["first_half_n"] != diagnostic_cpi["first_valid_n"]
            or cpi_meta["second_half_n"] != diagnostic_cpi["second_valid_n"]
            or cpi_meta["missing_n"] != diagnostic_cpi["missing_n"]
            or not np.isclose(cpi_meta["smd"],diagnostic_cpi["standardized_mean_difference"],atol=1e-12)):
        raise ValueError("CPI distribution figure disagrees with verified diagnostics")
    temporal_meta,temporal_assets=temporal(frames)
    quality_overview(registry)
    diversity=family_diversity(frames,registry)
    try: revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True,stderr=subprocess.DEVNULL).strip()
    except Exception: revision=None
    generator_path=Path(__file__).resolve()
    code_revision={"git_head":revision,"generator_path":str(generator_path.relative_to(ROOT)),"generator_sha256":sha(generator_path)}
    figspec=[
      ("FIGURE 1","Feature coverage by source series; valid percentages and counts, with NaNs retained.","Coverage uses all stored rows; no cross-source joins."),
      ("FIGURE 2","Within-series Spearman correlations; only pairwise complete values enter each estimate.","Undefined pairs are left blank; unaligned source groups are separate panels."),
      ("FIGURE 3","Parkinson and Garman–Klass volatility across market instruments.","Descriptive estimator redundancy only; not predictive equivalence. Plot range trims display at 99.5th percentile."),
      ("FIGURE 4","CPIAUCSL directional balance through stored observation chronology.","Equal-row half comparison is descriptive; no stationarity threshold or inference is asserted."),
      ("FIGURE 5","Trailing 60-row medians and IQR bands for all eligible features in each source series.","Each series-feature has an independent panel and native registry units; rows are observations, not fixed calendar durations."),
      ("FIGURE 6","Curated feature disposition by family and source group.","Governance summary only; not model importance."),
      ("FIGURE 7","Median absolute within-series feature correlations by family across source groups.","Only feature pairs observed together within the same source series are summarized. Blank family pairs have no within-series support; correlation is not causal or predictive evidence."),
    ]
    analytical={"correlation_panels":corr_meta,"volatility":vol_meta,"cpi_shift":cpi_meta,
                "temporal_windows":temporal_meta,"family_diversity":diversity}
    entries=[]
    for i,(fid,title,limitation) in enumerate(figspec,1):
        stem=f"figure_{i:02d}_"+["coverage_heatmap","correlation_heatmaps","volatility_comparison","cpi_distribution_shift","temporal_stability","feature_quality_overview","feature_family_diversity"][i-1]
        stems=temporal_assets if i==5 else [stem]
        entries.append({"figure_id":fid,"title":title,"files":[{"path":f"{s}.{e}","sha256":sha(OUT/f"{s}.{e}")} for s in stems for e in ["png","svg","pdf"]],
                        "source_artifacts":inputs,"method":title,"sample_size_details":analytical,
                        "generated_at_utc":datetime.now(timezone.utc).isoformat(),"code_revision":code_revision,
                        "interpretation_and_limitations":limitation,"eligibility":"HISTORICAL_DESCRIPTIVE_ONLY"})
    out={"schema_version":1,"generator":"reports/figures/phase70/generate_figures.py","source_snapshot_id":manifest["database_snapshot_id"],
         "source_artifacts":inputs,"rendered_outputs":entries,"analytical_data":analytical,
         "replay_note":"Analytical values are deterministic for the verified inputs; rendered bytes and generation timestamps may vary by library/font environment."}
    (OUT/"figure_manifest.json").write_text(json.dumps(json_safe(out),indent=2,sort_keys=True,allow_nan=False)+"\n")
    export_count=sum(len(entry["files"]) for entry in entries)
    print(f"Generated {len(entries)} figure groups ({export_count} exports) in {OUT}")

if __name__=="__main__": main()
