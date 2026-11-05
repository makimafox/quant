LAYOUT={'A':'Data_Quality','B':'Time_Series','C':'Relationships'}
"""Run saved A/B/C notebooks in separate clean kernels. UNVERIFIED provenance."""
from pathlib import Path
import os,json,time,sys
import nbformat
from nbclient import NotebookClient
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]

def main():
    selected=sys.argv[1:] or ['A','B','C']
    previous=HERE/'Notebook_Reproducibility.json'
    checks=[r for r in json.loads(previous.read_text()) if r['stage'] not in selected] if previous.exists() else []
    for stage in selected:
        directory=ROOT/f"EDA/{LAYOUT[stage]}"
        for key,name in [('MPLCONFIGDIR','.mplconfig'),('IPYTHONDIR','.ipython'),('JUPYTER_RUNTIME_DIR','.jupyter_runtime'),('JUPYTER_DATA_DIR','.jupyter_data')]:os.environ[key]=str(directory/name)
        path=directory/f"Gold_{LAYOUT[stage]}.ipynb";nb=nbformat.read(path,as_version=4)
        # Path-only portability correction, independent of analytical calculations.
        for cell in nb.cells:
            if cell.cell_type=='code':
                cell.source=cell.source.replace("repo=Path.cwd()\nassert (repo/'src/quant/data').exists(), 'Execute from repository root'", "repo=next((p for p in [Path.cwd(), *Path.cwd().parents] if (p/'src/quant/data').exists()), None)\nassert repo is not None, 'Repository root not found'")
                cell.source=cell.source.replace("repo=Path.cwd()\nassert (repo/'src/quant/data').exists()", "repo=next((p for p in [Path.cwd(), *Path.cwd().parents] if (p/'src/quant/data').exists()), None)\nassert repo is not None, 'Repository root not found'")
                cell.source=cell.source.replace('Relationships complete. UNVERIFIED provenance/timing. Stopping for review.','Relationships computations executed. UNVERIFIED provenance/timing; critical availability clearance unresolved.')
                cell.execution_count=None;cell.outputs=[]
        nbformat.write(nb,path);start=time.monotonic();error=None
        try:
            # Start in the notebook directory to test working-directory portability.
            NotebookClient(nb,timeout=300,kernel_name='python3',resources={'metadata':{'path':str(directory)}}).execute()
        except Exception as exc:error=type(exc).__name__
        finally:nbformat.write(nb,path)
        row=dict(stage=stage,status='PASS' if error is None else 'FAIL',fresh_kernel=True,cwd=str(directory.relative_to(ROOT)),seconds=round(time.monotonic()-start,2),error_class=error,code_cells=sum(c.cell_type=='code' for c in nb.cells),executed_code_cells=sum(c.cell_type=='code' and c.execution_count is not None for c in nb.cells),provenance_status='UNVERIFIED')
        checks.append(row)
        (HERE/'Notebook_Reproducibility.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
        print(json.dumps(row),flush=True)
        if error:raise RuntimeError(f'{LAYOUT[stage]} clean-kernel execution failed; inspect saved notebook')

if __name__=='__main__':main()
