"""Hash all Phase84 outputs and material source evidence; exclude self and auditor outputs."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
PHASE=ROOT/'research/quant/phase84'
EXCLUDED={'reproducibility_manifest.json','independent_audit.json','independent_review.json'}
EXPLICIT=[
 'docs/CODEX_QUANT_PHASE84_EXPLORATORY_GOLD_FORECASTING.md',
 'reports/figures/phase84/figure_manifest.json',
 'research/features/data_use_authorization.json','EDA_MISSION.md',
 'research/methodology/phase74/operation_eligibility.json',
 'research/quant/phase82/eligibility_result.json','research/quant/phase83/execution_eligibility.json',
 'research/quant/phase83/agents/macro/macro_candidate_matrix_787.csv',
 'research/quant/phase83/agents/macro/candidate_manifest.json',
 'research/memory/research_state.json',
 'src/quant/eda/features/benchmark/runner.py','src/quant/eda/features/benchmark/models.py','src/quant/eda/features/benchmark/evaluation.py'
]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
 paths={p.relative_to(ROOT).as_posix() for p in PHASE.rglob('*') if p.is_file() and p.name not in EXCLUDED and '__pycache__' not in p.parts}
 paths.update(p.relative_to(ROOT).as_posix() for p in (ROOT/'reports/figures/phase84').rglob('*') if p.is_file())
 paths.update(EXPLICIT)
 files=[];missing=[]
 for rel in sorted(paths):
  path=ROOT/rel
  if not path.is_file():missing.append(rel);continue
  files.append({'path':rel,'bytes':path.stat().st_size,'sha256':sha(path)})
 out={'phase':84,'status':'COMPLETE_HASH_INVENTORY_EXCLUDING_SELF_AND_INDEPENDENT_AUDIT','algorithm':'SHA-256','snapshot_id':'787:787:','file_count':len(files),'missing_explicit_paths':missing,'excluded':['research/quant/phase84/reproducibility_manifest.json (self-reference)','research/quant/phase84/independent_audit.json and agents/audit/independent_review.json (auditor outputs; avoid circular audit hashes)'],'files':files}
 (PHASE/'reproducibility_manifest.json').write_text(json.dumps(out,indent=2)+'\n')
 print(f"{len(files)} files; missing={len(missing)}")
if __name__=='__main__':main()
