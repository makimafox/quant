"""Export one Phase 82 descriptive feature-quality figure; never overwrite."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
source = ROOT / "research/quant/phase82/agents/market/candidate_diagnostics.json"
out_dir = ROOT / "reports/figures/phase82"
data = json.loads(source.read_text())
date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
basename = f"{date}_phase82_market_candidate_quality_and_redundancy"
paths = {ext: out_dir / f"{basename}.{ext}" for ext in ("png", "svg", "pdf")}
if any(path.exists() for path in paths.values()):
    raise FileExistsError(f"refusing to overwrite an existing Phase 82 export: {basename}")

quality = data["candidate_quality"]
features = list(quality)
names = [name.replace("_", " ") for name in features]
rows = data["source"]["row_count"]
coverage = [quality[name]["finite_count"] / rows for name in features]
red = data["same_snapshot_redundancy_screen"]
refs = list(next(iter(red.values())))
corr = np.array([[red[feature][ref]["pearson_r"] for ref in refs] for feature in features])

fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [0.9, 1.8]})
y = np.arange(len(features))
ax0.barh(y, coverage, color="#b78a3f", height=0.62)
ax0.set_yticks(y, names)
ax0.invert_yaxis()
ax0.set_xlim(0, 1.02)
ax0.set_xlabel("Finite candidate rows / source rows")
ax0.set_title("Candidate coverage")
for i, value in enumerate(coverage):
    ax0.text(value + 0.012, i, f"{value:.1%}", va="center", fontsize=9)

im = ax1.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
ax1.set_xticks(np.arange(len(refs)), [x.replace("_", " ") for x in refs], rotation=30, ha="right")
ax1.set_yticks(y, names)
ax1.invert_yaxis()
ax1.set_title("Pearson correlation with existing market summaries")
for i in range(len(features)):
    for j in range(len(refs)):
        ax1.text(j, i, f"{corr[i,j]:.2f}", ha="center", va="center", fontsize=9,
                 color="white" if abs(corr[i,j]) > 0.58 else "black")
fig.colorbar(im, ax=ax1, shrink=0.82, label="Pearson r")
fig.suptitle("XAUUSD market feature candidates — descriptive screening only", fontsize=14, y=1.02)
fig.text(0.01, -0.02,
         "Snapshot 787:787:. Row-date alignment does not verify historical availability. Correlation screening is not predictive evidence.",
         ha="left", fontsize=8)
fig.tight_layout()
fig.savefig(paths["png"], dpi=300, bbox_inches="tight")
fig.savefig(paths["svg"], bbox_inches="tight")
fig.savefig(paths["pdf"], bbox_inches="tight")
plt.close(fig)

manifest_path = out_dir / "figure_manifest.json"
manifest = {"phase":82,"generated_at_utc":datetime.now(timezone.utc).isoformat(),"figures":[{
    "basename":basename,"classification":"DESCRIPTIVE_ONLY","source":"research/quant/phase82/agents/market/candidate_diagnostics.json",
    "source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),"snapshot_id":"787:787:",
    "claim":"Finite coverage and same-snapshot correlation screening of engineered market candidates; no target or forecast inference.",
    "exports":{ext:{"path":str(path.relative_to(ROOT)),"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"bytes":path.stat().st_size,
                     "dpi":300 if ext=="png" else None} for ext,path in paths.items()}}
],"model_figures":"NOT_APPLICABLE_NO_ELIGIBLE_EMPIRICAL_MODELS","overwrite_policy":"Existing exports are never overwritten; collisions raise FileExistsError."}
if manifest_path.exists():
    raise FileExistsError(f"refusing to overwrite {manifest_path}")
manifest_path.write_text(json.dumps(manifest,indent=2)+"\n")
print(json.dumps(manifest,indent=2))
