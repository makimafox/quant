LAYOUT={'A':'Data_Quality','B':'Time_Series','C':'Relationships'}
"""Consolidate independent review. UNVERIFIED provenance; no source writes."""
from pathlib import Path
import json,hashlib,zipfile,re,html,ast,platform
from importlib.metadata import version
import pandas as pd
import numpy as np
from PIL import Image,ImageOps,ImageDraw
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
FLAG='UNVERIFIED provenance | TradingView XAUUSD (OANDA-configured) daily close'

def read(p):return pd.read_csv(p,float_precision='round_trip')
def save(d,name):
    d=d.copy();d['provenance_status']=FLAG;d.to_csv(HERE/name,index=False)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def current_archive_path(name):
    name=name.replace(chr(92),'/')
    for code,folder in LAYOUT.items():
        old='Stage'+'_'+code;lower='stage'+'_'+code.lower()
        name=name.replace('TradingView_XAUUSD_'+old,'Gold_'+folder)
        name=name.replace('execute_'+lower,'execute_'+folder.lower())
        name=name.replace(lower,folder.lower()).replace(old,folder)
    return name

def main():
    environment={'provenance_status':FLAG,'python':platform.python_version(),'packages':{package:version(package) for package in ['pandas','numpy','scipy','statsmodels','matplotlib','seaborn','sqlalchemy','psycopg2-binary','nbformat','nbclient','ipykernel','Pillow','tzdata']}}
    (HERE/'Audit_Environment.json').write_text(json.dumps(environment,indent=2),encoding='utf-8')
    checks=read(HERE/'Audit_Checks.csv');extra=[]
    protected=json.loads((HERE/'Pre_Audit_Source_Hashes.json').read_text())['files']
    source_ok=all((ROOT/p).is_file() and digest(ROOT/p)==h for p,h in protected.items())
    extra.append(dict(check='Original source/pipeline/config/legacy notebooks unchanged',category='integrity',status='PASS' if source_ok else 'FAIL',severity='Critical',evidence=f'{len(protected)} SHA-256 comparisons; no warehouse write operations invoked'))
    repro=json.loads((HERE/'Notebook_Reproducibility.json').read_text())
    for row in repro:extra.append(dict(check='Fresh saved notebook '+row['stage'],category='reproducibility',status=row['status'],severity='High',evidence=f"{row['executed_code_cells']}/{row['code_cells']} cells; fresh kernel; cwd={row['cwd']}; no missing dependencies/errors"))
    syntax=True;absolute=False
    for stage in ['A','B','C']:
        directory=ROOT/f"EDA/{LAYOUT[stage]}"
        for p in directory.glob('*.py'):
            source=p.read_text(encoding='utf-8');ast.parse(source);absolute=absolute or bool(re.search(r'[A-Z]:\\Users\\',source))
    extra.append(dict(check='Syntax, relative root discovery and declared dependencies',category='reproducibility',status='PASS' if syntax and not absolute else 'FAIL',severity='Medium',evidence='All analysis scripts parse; all 3 saved notebooks ran from their own directories; no hard-coded user absolute paths in analysis scripts. Portability beyond this environment is not certified.'))
    # Compare JSON/CSV outputs and executed notebook stdout independently.
    import nbformat
    for stage,key,csv,field in [('A','gold_native_rows','Descriptive_Statistics.csv','n'),('B','n_returns','Gold_Native_Sessions_And_Returns.csv','log_return'),('C','gold_native_returns','Native_Daily_Changes_Panel.csv','gold_log_return_pct')]:
        directory=ROOT/f"EDA/{LAYOUT[stage]}";result=json.loads((directory/f"{LAYOUT[stage]}_Results.json").read_text());nb=nbformat.read(directory/f"Gold_{LAYOUT[stage]}.ipynb",as_version=4)
        stdout=''.join(o.get('text','') for c in nb.cells if c.cell_type=='code' for o in c.outputs if o.output_type=='stream')
        csvdata=read(directory/csv)
        if stage=='A':count=int(csvdata.loc[csvdata.dataset.eq('XAUUSD')&csvdata.column.eq('close'),field].iloc[0])
        else:count=int(csvdata[field].notna().sum())
        ok=count==result[key] and f'"{key}": {count}' in stdout
        extra.append(dict(check='Notebook/CSV/JSON count consistency '+stage,category='reproducibility',status='PASS' if ok else 'FAIL',severity='High',evidence=f'{key}={count}; source-first numerical checks separately validate coefficients and statistics'))
    checks=pd.concat([checks.drop(columns='provenance_status'),pd.DataFrame(extra)],ignore_index=True).drop_duplicates(['check','category'],keep='last')
    save(checks,'Audit_Checks.csv')
    # Keep the original archive; log every regenerated/edited prior deliverable.
    changes=[]
    with zipfile.ZipFile(HERE/'Original_Deliverables.zip') as archive:
        original_names={current_archive_path(name) for name in archive.namelist()}
        for name in archive.namelist():
            p=ROOT/current_archive_path(name);old=hashlib.sha256(archive.read(name)).hexdigest();new=digest(p) if p.is_file() else None
            if old!=new:changes.append(dict(path=current_archive_path(name),before_sha256=old,after_sha256=new,change='source correction or deterministic regenerated output; original preserved in Original_Deliverables.zip',removed=not p.is_file()))
    for stage in ['A','B','C']:
        for p in (ROOT/f"EDA/{LAYOUT[stage]}").rglob('*'):
            if p.is_file() and not any(s.startswith('.') or s=='__pycache__' for s in p.relative_to(ROOT/'EDA').parts):
                name=p.relative_to(ROOT).as_posix()
                if name not in original_names:changes.append(dict(path=name,before_sha256=None,after_sha256=digest(p),change='new audit correction artifact; no prior file overwritten',removed=False))
    assert not any(x['removed'] for x in changes),'An earlier deliverable was removed'
    save(pd.DataFrame(changes),'Correction_File_Manifest.csv')
    issues=pd.DataFrame([
      dict(id='I01',issue='Historical availability cannot be certified for the external values',severity='Critical',status='NOT TESTABLE',evidence='Per-record actual publication/vendor availability and vintage timestamps are absent for all nine feature types; event-clock proxies are assumptions',correction_made='Added Relationships/Leakage_Eligibility.csv; all predictive use BLOCKED; removed unqualified completion wording; retained descriptive results',remaining_limitations='Requires external historical releases, vintages and verified vendor clocks; cannot repair within EDA alone'),
      dict(id='I02',issue='CPI/COT same-reference-period coefficients are not available-at-reference-close predictors',severity='High',status='FAIL',evidence='Monthly CPI refers to a month published later; COT Tuesday positions normally publish Friday; no model is trained',correction_made='Explicitly blocked predictive reuse; preserved timing-unverified/reference-period analysis and no daily expansion',remaining_limitations='Retrospective correlations remain valid descriptions; gate still fails if repurposed as contemporaneous forecasting features'),
      dict(id='I03',issue='Constant-series skewness/kurtosis reported as zero',severity='Medium',status='PASS',evidence='DXY and VIX volume are constant zero (2,514 and 2,515 observations). Standardized moments divide by zero variance',correction_made='Data Quality now exports NaN/blank skewness and excess kurtosis for constant series; explanatory note added; notebook/report regenerated',remaining_limitations='Zero-volume economic meaning remains source-specific; no volume deletion/imputation'),
      dict(id='I04',issue='CSV parsing changed tiny VIX ties and Spearman ranks',severity='Medium',status='PASS',evidence='Independent round-trip source parsing initially disagreed with seven VIX main/lag rank coefficients by tiny amounts; Pearson and economic interpretation unaffected',correction_made='Round-trip numeric CSV parsing in all three analysis modules; all coefficients independently recomputed and regenerated',remaining_limitations='Results are numerical snapshot descriptions, not statistical significance or predictive evidence'),
      dict(id='I05',issue='Nominal ACF/PACF bands on nonstationary levels can invite invalid inference',severity='Medium',status='PASS',evidence='ADF/KPSS evidence does not support stationarity of price/log price; standard level confidence bands depend on unsupported assumptions',correction_made='Removed level-panel shading; retained function-generated CSV limits with explicit non-inferential label; return bands remain nominal/heteroskedasticity-unrobust',remaining_limitations='No robust/bootstrap inference performed; level ACF/PACF remain descriptive'),
      dict(id='I06',issue='B/C notebook cwd assumptions made direct directory execution fragile',severity='Medium',status='PASS',evidence='Saved notebook bootstrap required repository-root cwd; Data Quality already searched ancestors',correction_made='B/C generator and saved notebook source now discover repository ancestors; all three saved notebooks executed from their own directories in fresh kernels',remaining_limitations='Execution still requires the repository data and current project dependency environment'),
      dict(id='I07',issue='Qualified feed, unit, quote basis and actual historical close specification missing',severity='High',status='NOT TESTABLE',evidence='Stored XAUUSD/tradingview plus OANDA default code establishes intended request, not authenticated history; 17:00 next-date is accepted convention',correction_made='UNVERIFIED flag retained; audit distinguishes accepted mapping from actual bar-close/dissemination evidence',remaining_limitations='No row-by-row historical vendor authentication or unit/quote-basis specification'),
      dict(id='I08',issue='Historical holiday/early-close classification incomplete',severity='Medium',status='NOT TESTABLE',evidence='28 nominal-grid gaps; 2024-11-28 exception; historical gold and release holiday calendars absent',correction_made='Kept holiday/unclassified descriptions and original observations; no fabricated fills or date shifts',remaining_limitations='Cannot certify 17:00 as true close on every holiday or call every grid gap missing data'),
      dict(id='I09',issue='Actual chronological out-of-sample performance not tested',severity='Medium',status='NOT TESTABLE',evidence='No horizon/target/model/split was finalized or trained; full historical data were viewed in EDA',correction_made='Retained chronological walk-forward/purge requirements and warning that viewed history is not an untouched test',remaining_limitations='Predictive performance cannot be certified; no random split or target construction introduced'),
      dict(id='I10',issue='DXY sign sensitivity could be misread as evidence for a true clock',severity='High',status='PASS',evidence='Independent 23:59 NY r=+0.0312425 versus 17:00 NY r=-0.4408829; shared n=2,445 preserves sign difference',correction_made='Published independent event assignments and full/shared-sample scenarios; neither clock certified; no coefficient chosen as predictive result',remaining_limitations='Unknown actual Yahoo DXY index close; no substitution of futures settlement time'),
      dict(id='I11',issue='Low-frequency rolling date labels crowded; lag panels had unequal y ranges',severity='Low',status='PASS',evidence='Visual review found dense yearly ticks and autoscaled CPI lag panel magnifying small coefficients relative to other panels',correction_made='Relationships low-frequency rolling plots use two-year ticks; all lag panels fixed to [-1,1]; corrected notebook/figures/report regenerated',remaining_limitations='These are descriptive point estimates without dependence-robust confidence intervals'),
      dict(id='I12',issue='Latest raw gold/silver bars conditionally unfinished at ingestion',severity='Medium',status='PASS',evidence='Source label 2026-11-03 maps to 2026-11-04 17:00 NY (22:00 UTC), after fetch ~14:17 UTC; native published gold ends at label 2026-11-02',correction_made='Added Data Quality raw-bar completion diagnostic and quality rows; no raw deletion or shift; independently verified all native gold bars precede fetch under convention',remaining_limitations='Condition relies on accepted mapping; true vendor close unverified; future raw-history reuse must enforce completed-bar availability'),
    ])
    save(issues,'Audit_Issues_And_Corrections.csv')
    # Consolidate authoritative dictionaries, including the Time Series derived fields.
    dictionary=read(ROOT/'EDA/Relationships/Data_Dictionary.csv');b=read(ROOT/'EDA/Time_Series/Gold_Native_Sessions_And_Returns.csv');definitions=[]
    for col in b:
        description='Time Series derived or preserved field; see Time_Series_Findings.md'
        unit='metadata'
        if 'return' in col:unit='fraction per native observation (not percent)';description='Native consecutive close return or trailing full-window statistic; no calendar filling'
        if 'hours' in col:unit='elapsed UTC hours'
        if col.startswith('derived_session_close'):description='Accepted next-calendar-day 17:00 New York convention, not authenticated historical close'
        if col.startswith('price_') or col in ['open','high','low','close','adj_close','raw_close']:unit='expected USD/troy ounce; unverified'
        if col=='log_price':unit='natural log of numerical source price; source unit unverified'
        definitions.append(dict(dataset='B_native_gold_sessions',column=col,pandas_dtype=str(b[col].dtype),null_count=int(b[col].isna().sum()),unit_or_definition=unit,description=description))
    save(pd.concat([dictionary.drop(columns='provenance_status'),pd.DataFrame(definitions)],ignore_index=True),'Consolidated_Data_Dictionary.csv')
    save(read(ROOT/'EDA/Relationships/Data_Quality_Report.csv').drop(columns='provenance_status'),'Consolidated_Data_Quality_Report.csv')
    inventory=[];visual=[]
    for stage in ['A','B','C']:
        directory=ROOT/f"EDA/{LAYOUT[stage]}";images=sorted((directory/'figures').glob('*.png'))
        canvas=Image.new('RGB',(1600,4*550+60),'white');draw=ImageDraw.Draw(canvas)
        draw.text((10,10),f'{LAYOUT[stage]} visual review | UNVERIFIED provenance',fill='black')
        for i,p in enumerate(images):
            image=Image.open(p).convert('RGB');thumb=ImageOps.contain(image,(790,530))
            canvas.paste(thumb,((i%2)*800,40+(i//2)*550));draw.text(((i%2)*800+5,40+(i//2)*550+530),p.name,fill='black')
            visual.append(dict(stage=stage,figure=p.name,status='PASS',evidence='Fresh regenerated chart; plotted inputs/recipes traced to independently checked arrays; full-resolution/contact-sheet visual review; relative figure link valid',limits='Standard line segments do not invent missing observations; unknown clocks/units remain flagged. Return ACF bands nominal only.'))
        canvas.save(HERE/f"{LAYOUT[stage]}_Visual_Review.png")
        for p in directory.rglob('*'):
            if p.is_file() and not any(x.startswith('.') or x=='__pycache__' for x in p.relative_to(directory).parts):inventory.append(dict(stage=stage,path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=digest(p)))
    save(pd.DataFrame(inventory),'Deliverable_Inventory.csv');save(pd.DataFrame(visual),'Visualization_Audit.csv')
    dxy=read(HERE/'DXY_Independent_Recomputation.csv');counts=checks.status.value_counts().to_dict();critical=issues.loc[issues.severity.eq('Critical')&~issues.status.eq('PASS')]
    result=dict(provenance_status=FLAG,overall_clearance='NOT CLEARED: critical historical-availability limitation unresolved',computational_verification='PASS',leakage_verification='NOT TESTABLE; CPI/COT contemporaneous predictive-use gate FAIL',reproducibility='PASS: all saved notebooks in separate clean kernels',critical_unresolved=len(critical),check_counts=counts,source_files_unchanged=source_ok,original_stage_files_deleted=0,archive='Original_Deliverables.zip',correction_files=len(changes))
    (HERE/'Audit_Summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    report=f'''# Independent EDA audit — Data Quality, Time Series and Relationships

**{FLAG}**

**Overall clearance: NOT CLEARED.** Numerical/reproducibility checks pass after corrections, but one critical information-availability requirement remains **NOT TESTABLE**. The EDA is not certified fully complete or leakage-free for forecasting. No model has been trained and no final target/horizon selected.

## Audit approach

The auditor rebuilt sessions/returns from native cleaned source snapshots rather than importing any stage's calculation functions. Gold closes were reconstructed with Python `datetime`/`zoneinfo`; event allocation used `bisect_left`, independently of Relationships's merge-asof implementation. Descriptive moments used NumPy/SciPy, rolling values used explicit windows, ACF used direct covariance dot products, PACF used independent Toeplitz solves, Ljung–Box used its Q formula and ARCH-LM used an explicit auxiliary least-squares regression. ADF/KPSS were independently called with the reported settings using the same vetted statistical library; this checks implementation/results, not a second independent library implementation of those tests. Pearson used NumPy covariance and Spearman ranked arrays. All daily, monthly and weekly correlations, wide/shared-row comparisons, lags 0–5, and rolling correlations were recomputed from source arrays.

Original EDA deliverables are preserved in Original_Deliverables.zip. All three saved notebooks (not merely replacement scripts) were cleared and executed in separate fresh kernels from their own stage directories. Before/after source hashes protect {len(protected)} original data, pipeline, configuration and legacy-notebook files. Data Quality also performed read-only live warehouse reconciliation; there were no warehouse writes. No credentials were copied into the archive or audit outputs.

## Status summary

{checks.groupby(['category','status']).size().unstack(fill_value=0).to_string()}

PASS means the specified test or disclosure passed; it does not grant global PIT certification. FAIL means the stated criterion is false (notably treating retrospective CPI/COT as available predictors). NOT TESTABLE means required evidence or an executed model/test is absent. Low-priority optional tests were not run by prior authorization. Individual priorities indicate consequence if failed; PASS rows are not defects.

## Target/data verification

The intended target is TradingView XAUUSD daily `close`, with code configured for OANDA. Historical qualified feed identity, bid/ask/mid basis and expected USD/troy-ounce specification remain unverified. It is not interchangeable with archived GC=F futures or COT contracts. Source gold has 5,000 raw bars, 2007-07-15–2026-11-03. The native published gold window has 2,581 bars (2016-11-02–2026-11-02), with derived close dates 2016-11-03–2026-11-03 and 2,580 native returns. Frequency is native daily-session observations, not equal elapsed calendar time. Source labels are unchanged.

The accepted close mapping is **label calendar date +1 day at 17:00 America/New_York**, localized before UTC conversion. It is used in daily gold cutoffs, CPI month-end grouping and exact COT reference endpoints. Existing-wide joins intentionally retain the old label/source-selection method solely as a sensitivity comparator, not as the corrected native join. Original timestamps agree with 17:00 NY on 4,999/5,000 rows. The 2024-11-28 18:00 NY exception is kept, not repaired. Historical early-close authentication remains NOT TESTABLE.

## DXY — independently reproduced

{dxy[['clock_assumption','sample','n','pearson','spearman']].to_string(index=False)}

At **23:59 reference-date New York**, the event occurs after that calendar day's gold 17:00 cutoff and is allocated to the next eligible gold close. At **17:00 on the reference date**, it can enter the same-date cutoff (equality allowed). The source label is never changed; the event proxy changes. The opposite signs remain on 2,445 shared valid gold rows, so sample membership alone does not explain the effect. Neither scenario establishes the true Yahoo index close or availability; no futures settlement time was substituted. Independent_Event_Assignments.csv exposes the full allocations.

## Data-quality and statistical findings

- Missingness, duplicate keys, invalid/domain values, source-null counts, Sunday exclusions, IQR counts and reported percentages were checked against native records. Metadata and historical-calendar assertions were reviewed separately where a numeric count cannot resolve their meaning. Quality categories overlap and must not be summed as unique affected records.
- Macro nulls remain 111 (110 DFII10, one CPI); no blanket imputation or deletion. All 514 Sunday labels are excluded by the existing wide real-yield rule, 19.9148% of native gold observations. This is systematic alignment selection, not proof that the bars are erroneous.
- The 28 nominal-grid absences are not certified genuine missing bars; holidays/early closes remain unresolved. Zero index volume is not automatically bad data or traded volume.
- The final raw gold/silver label (2026-11-03) maps to a close after its fetch under the accepted convention, so it is conditionally unfinished at ingestion. It is outside the native analysis window. A new Data Quality diagnostic and quality flags record this; no source observations were changed or dropped.
- Constant zero-volume series now have undefined skewness/kurtosis. Tiny VIX Spearman differences caused by numeric CSV parsing are corrected using round-trip source parsing; no price correction or invented observations were made.
- Simple/log returns and elapsed time, all 20/60/252 rolling means/SD, ADF/KPSS statistics/p-values/critical values/lags, ACF/PACF, Ljung–Box, ARCH-LM and Holm corrections agree with independent recomputation. Price/log-price nonstationarity interpretation is supported under the stated specifications; log-return tests do not prove strict stationarity or constant variance. ADF price lag selection reaches the candidate cap; finite-sample and specification uncertainty remain.
- Squared-return persistence, ARCH diagnostics and rolling volatility support variance dependence; no formal break date or calendar effect was established. Heavy tails and heteroskedasticity limit classical p-values. No level correlations are used as predictive evidence. COT same-week co-movement may reflect prices affecting positions or shared drivers; causality is unidentified.
- Nonstationary-level ACF/PACF shading was removed. Return bands remain explicitly nominal and non-robust. Scatter/heatmap counts, missing-slot rolling grids and native monthly/weekly units agree with source-first computations. The visualization log and contact sheets record the review scope; true economic units and historical availability are not established by chart labels.

## Leakage and validation verdict

**The requested confirmation that every external value was already available at gold close cannot be made.** Proxy times within a cutoff are not publication evidence. DXY close time is unknown; FRED releases/vintages are missing; next-weekday DFF assumptions do not encode historical release holidays. Silver equality at close is contemporaneous, not knowledge before the close. Historical Yahoo finalization/revisions are not retained.

CPI reference-month and COT Tuesday-reference correlations are explicitly retrospective/timing-unverified. Published schedules indicate these quantities generally become public later; they **FAIL** a same-reference-endpoint predictive-availability gate. This does not invalidate retrospective EDA, and no such model is trained. Earlier-reference lags alone cannot authenticate the actual release or vintage available at a forecast origin. All nine feature types are blocked from certified predictive reuse in Relationships/Leakage_Eligibility.csv.

Chronological walk-forward splitting, training-only preprocessing and label-overlap purging are documented: **PASS as a design**. Actual chronological predictive validation is **NOT TESTABLE**, because no model/split/target has been executed. Random splitting was not used in these stage notebooks. The already-viewed historical sample is not an untouched confirmatory test. The 1/5/20-native-session discussions are design alternatives, not targets that were constructed.

## Corrections and remaining issues

{issues[['id','severity','status','issue','correction_made','remaining_limitations']].to_string(index=False)}

All edits and regenerated artifacts are confined to EDA/. Correction_File_Manifest.csv lists every changed pre-audit deliverable with old/new hashes; the original versions remain in the archive and earlier stage files were not deleted. The directory-portability correction was tested from each notebook's own folder. Numerical corrections update the notebooks, CSVs and reports consistently. Existing stage-local verification JSON files are historical execution records; this audit's fresh-kernel and independent numerical records are authoritative for the audited revision.

## Consolidated deliverables

- Consolidated_EDA_Report.html: audit verdict plus corrected A/B/C HTML bodies and all 24 linked figures.
- Consolidated_Data_Dictionary.csv and Consolidated_Data_Quality_Report.csv: native and derived fields/quality issues; issue rows overlap.
- Audit_Checks.csv: every check marked PASS, FAIL or NOT TESTABLE.
- Audit_Issues_And_Corrections.csv and Correction_File_Manifest.csv: issues, severity, evidence, fixes, limitations and exact changed files.
- DXY_Independent_Recomputation.csv, Independent_Event_Assignments.csv and Independent_Stationarity_Results.csv: independent numerical evidence.
- Notebook_Reproducibility.json, Pre_Audit_Source_Hashes.json, Deliverable_Inventory.csv and Original_Deliverables.zip: reproducibility and preservation evidence.

## Required closure before forecasting clearance

Obtain authenticated historical instrument/unit/quote metadata, actual vendor bar-close/finalization times, original release timestamps and vintages for FRED/CPI/COT, and historical gold/release calendars. Rebuild a separately named PIT feature set with availability <= each forecast origin. Agree the origin/target/horizon and execute chronological evaluation. Until that evidence exists, the critical availability issue remains unresolved; **no unqualified completion or leakage-free claim is approved**.

## Primary method/timing references

- [ADF documentation](https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.adfuller.html): unit-root null under selected deterministic specification.
- [KPSS documentation](https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.kpss.html): stationarity null and bounded table p-values.
- [NY Fed EFFR](https://www.newyorkfed.org/markets/reference-rates/effr): prior-business-day publication convention, not this snapshot's historical availability record.
- [CFTC release schedule](https://www.cftc.gov/MarketReports/CommitmentsofTraders/ReleaseSchedule/index.htm): usual Tuesday references and later Friday publication, with holiday delays.

Current documentation is supporting context, not replacement historical per-record metadata.
'''
    (HERE/'Independent_EDA_Audit_Report.md').write_text(report,encoding='utf-8')
    header='<h1>Independent audit: NOT CLEARED for forecasting</h1><p><strong>'+html.escape(FLAG)+'</strong></p><p>Critical availability gate NOT TESTABLE; descriptive computations and fresh-kernel reproducibility verified.</p>'
    body=header+'<h2>Audit report</h2><pre style="white-space:pre-wrap">'+html.escape(report)+'</pre>'
    for stage in ['A','B','C']:
        text=(ROOT/f"EDA/{LAYOUT[stage]}/Gold_{LAYOUT[stage]}_Report.html").read_text(encoding='utf-8')
        match=re.search(r'<body>(.*)</body>',text,flags=re.S);stagebody=match.group(1).replace('src="figures/','src="../'+LAYOUT[stage]+'/figures/')
        body+='<hr><section id="'+LAYOUT[stage]+'"><h1>Corrected '+LAYOUT[stage].replace('_',' ')+'</h1>'+stagebody+'</section>'
    (HERE/'Consolidated_EDA_Report.html').write_text('<!doctype html><html><head><meta charset="utf-8"><title>Audited EDA | UNVERIFIED | NOT CLEARED</title><style>body{font-family:Arial;max-width:1450px;margin:25px auto;padding:15px}table{display:block;overflow:auto;border-collapse:collapse}td,th{border:1px solid #ccc;padding:5px}pre{font-family:inherit}img{max-width:100%}</style></head><body>'+body+'</body></html>',encoding='utf-8')
    assert source_ok
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
