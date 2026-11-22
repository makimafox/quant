"""Compute Gold audit gates from pinned real-data evidence; never tune or fit."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from quant.models.gold_benchmark_data import load_benchmark
from quant.models.gold_permutation_feature_run import ALL_MODELS
from quant.models.metrics import holm_adjust
ROOT=Path('reports/models/gold/online-40')
AUDIT=Path('reports/online_learning_audit')


def _sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def _read(path):return pd.read_csv(path,float_precision='round_trip')
def _gate(gate_id,status,evidence,test_name,source_file,failure_reason=None,**extra):
    return {'gate_id':gate_id,'status':status,'evidence':evidence,'test_name':test_name,
            'source_file':source_file,'failure_reason':failure_reason,**extra}

def residual_identity(y,base,online,correction):
    e=y-base;eo=y-online
    return bool(np.allclose(online,base+correction,atol=1e-15,rtol=1e-13) and
                np.allclose(eo**2-e**2,correction**2-2*e*correction,atol=1e-15,rtol=1e-11))

def evaluate():
    # Hash every declared input and output before interpreting any audit evidence.
    manifest=json.loads((AUDIT/'manifest.json').read_text()); mismatches=[]
    for path,digest in manifest['input_sha256'].items():
        f=Path(path)
        if not f.is_file() or _sha(f)!=digest:mismatches.append(path)
    for name,digest in manifest['artifact_sha256'].items():
        f=AUDIT/name
        if not f.is_file() or _sha(f)!=digest:mismatches.append(str(f))
    # The audit manifest pins the run manifests, which in turn pin the actual
    # prediction/result files and base artifacts. Verify the full chain.
    for run_dir in (ROOT, ROOT/'base'):
        run_manifest_path=run_dir/'manifest.json'
        if not run_manifest_path.is_file():
            mismatches.append(str(run_manifest_path));continue
        run_manifest=json.loads(run_manifest_path.read_text())
        for name,digest in run_manifest.get('artifacts',{}).items():
            f=run_dir/name
            if not f.is_file() or _sha(f)!=digest:mismatches.append(str(f))
        source_hash=run_manifest.get('source_sha256')
        if isinstance(source_hash,str):
            f=Path('src/quant/models/gold_online_pipeline.py')
            if not f.is_file() or _sha(f)!=source_hash:mismatches.append(str(f))
        for name,digest in run_manifest.get('settings',{}).get('source_sha256',{}).items():
            f=Path(name)
            if not f.is_file() or _sha(f)!=digest:mismatches.append(str(f))
    if mismatches:
        return {'status':'BLOCKED','optimization_allowed':False,'integrity_mismatches':mismatches,
                'gates':[_gate(f'G{i}','BLOCKED','Evidence integrity verification failed.','integrity_check',str(AUDIT/'manifest.json'),'Missing or changed evidence.') for i in range(1,11)]}
    b=load_benchmark(); selection=json.loads((ROOT/'base/selected_features.json').read_text())
    base=_read(ROOT/'base/predictions.csv');online=_read(ROOT/'predictions.csv')
    br=_read(ROOT/'base/results.csv').set_index(['model','horizon']);orr=_read(ROOT/'results.csv').set_index(['model','horizon'])
    trace=_read(AUDIT/'online_update_trace.csv');states=_read(AUDIT/'residual_state_trace.csv')
    base_groups=base.groupby(['model','horizon'],sort=False);online_groups=online.groupby(['model','horizon'],sort=False)
    trace_groups=trace.groupby(['model','horizon'],sort=False);state_groups=states.groupby(['model','horizon'],sort=False)
    expected={(n,h) for n in ALL_MODELS for h in (1,5,20)}
    structure=set(base_groups.groups)==expected and set(online_groups.groups)==expected and set(br.index)==expected and set(orr.index)==expected
    timeline=_read(Path(b.contract['dataset']['path'])/'canonical_timeline.csv');closes=timeline.gold_close.to_numpy(float)
    feature_results=_read(ROOT/'base/results.csv');feature_ok=structure and len(b.feature_names)==117 and len(set(b.feature_names))==117
    target_ok=structure;pair_ok=structure;math_ok=structure;metric_ok=structure;event_ok=structure;state_ok=structure
    identity_max=0.;metric_max=0.;events=0
    for h in (1,5,20):
        ids,windows,y=b.batch(h,'evaluation'); chosen=selection[str(h)]['feature_ids']
        feature_ok &= len(chosen)==len(set(chosen))==30 and set(chosen).issubset(b.feature_names)
        feature_ok &= windows.shape==(len(ids),8,117) and np.isfinite(windows).all()
        target_ok &= np.array_equal(y,np.log(closes[ids+h]/closes[ids]))
        for name in ALL_MODELS:
            key=(name,h)
            if key not in online_groups.groups or key not in base_groups.groups:
                pair_ok=math_ok=metric_ok=event_ok=state_ok=False;continue
            a=base_groups.get_group(key);q=online_groups.get_group(key)
            f=feature_results[(feature_results.model==name)&(feature_results.horizon==h)]
            feature_ok &= len(f)==1 and json.loads(f.selected_feature_ids.iloc[0])==chosen
            pair_ok &= (np.array_equal(a.sample_id,ids) and np.array_equal(q.sample_id,ids)
                        and np.array_equal(a.actual.to_numpy(),y) and np.array_equal(q.actual.to_numpy(),y)
                        and np.array_equal(a.prediction.to_numpy(),q.base_prediction.to_numpy()))
            yp=q.actual.to_numpy(float);bp=q.base_prediction.to_numpy(float);op=q.prediction.to_numpy(float);c=q.online_correction.to_numpy(float)
            if len(yp)!=len(ids):math_ok=metric_ok=event_ok=state_ok=False;continue
            math_ok &= residual_identity(yp,bp,op,c)
            error=yp-bp;err2=yp-op
            identity_max=max(identity_max,float(np.max(np.abs(err2**2-error**2-(c*c-2*error*c)))))
            if key not in br.index or key not in orr.index or isinstance(br.loc[key,'rmse'],pd.Series) or isinstance(orr.loc[key,'rmse'],pd.Series):metric_ok=False
            else:
                e1=abs(float(np.sqrt(np.mean(error**2)))-float(br.loc[key,'rmse']))
                e2=abs(float(np.sqrt(np.mean(err2**2)))-float(orr.loc[key,'rmse']))
                metric_max=max(metric_max,e1,e2);metric_ok &= e1<1e-12 and e2<1e-12
            pos=np.searchsorted(ids,ids+h,side='left');eligible=np.flatnonzero(pos<len(ids));expected_time=ids[pos[eligible]]
            if key not in trace_groups.groups or key not in state_groups.groups:event_ok=state_ok=False;continue
            tr=trace_groups.get_group(key);st=state_groups.get_group(key);events+=len(tr)
            event_ok &= (np.array_equal(tr.origin_index,ids[eligible]) and np.array_equal(tr.label_index,ids[eligible]+h)
                         and np.array_equal(tr.update_at_index,expected_time)
                         and np.array_equal(tr.historical_base_prediction.to_numpy(float),bp[eligible])
                         and np.array_equal(tr.realized_target.to_numpy(float),yp[eligible])
                         and np.allclose(tr.residual_target.to_numpy(float),yp[eligible]-bp[eligible],rtol=1e-14,atol=1e-15)
                         and int(q.matured_update_count.iloc[-1])==len(eligible))
            state_ok &= (np.array_equal(st.origin_index,ids[eligible]) and np.array_equal(st.update_at_index,expected_time)
                         and np.isfinite(st.select_dtypes(include='number').to_numpy()).all()
                         and bool((np.abs(st.error_after)<=np.abs(st.error_before)+1e-14).all()))
    reconstruction=json.loads((AUDIT/'feature_reconstruction.json').read_text())
    feature_ok &= reconstruction['same_selected_feature_ids_for_all_models_within_horizon'] and reconstruction['all_raw_columns_numeric']
    scope=json.loads((AUDIT/'selector_preprocessing_scope.json').read_text())
    split_ok=all(not scope[str(h)]['preprocessing_uses_validation_or_evaluation_partition'] and scope[str(h)]['fit_target_precedes_ranking_origins'] for h in (1,5,20))
    timing=json.loads((AUDIT/'feature_timing_summary.json').read_text())
    timing_ok=(timing['rows_checked']==2580 and timing['feature_count']==117 and timing['all_feature_dates_match_prior_canonical_observation'] and timing['all_h1_target_dates_match_next_canonical_observation'] and timing['all_missing_flags_match_raw_feature_cells'])
    boundary=json.loads((AUDIT/'online_boundary_scope.json').read_text())
    cross_partition=all(boundary[str(h)]['validation_labels_mature_by_first_evaluation_origin']>0 and boundary[str(h)]['validation_base_forecasts_supplied_to_residual_learner']==0 for h in (1,5,20))
    tail=all(boundary[str(h)]['evaluation_labels_pending_after_last_forecast']>0 for h in (1,5,20))
    replay=_read(AUDIT/'stateful_queue_replay.csv')
    replay_ok=(len(replay)==120 and set(zip(replay.model,replay.horizon))==expected and replay.status.eq('PASS').all() and replay.resume_state_identical.all() and replay.forecast_update_counts_match.all() and replay.pending_after_flush.eq(0).all() and (replay.updates_after_timeline_flush==replay.prediction_count).all())
    prefix=_read(AUDIT/'base_prefix_causality.csv')
    prefix_ok=(len(prefix)==120 and set(zip(prefix.model,prefix.horizon))==expected and prefix.status.eq('PASS').all() and prefix.later_real_windows_and_labels_reordered.all() and (prefix.max_earlier_prediction_difference<1e-14).all())
    residual_causality=_read(AUDIT/'residual_causality_validation.csv')
    residual_causality_ok=(len(residual_causality)==120 and set(zip(residual_causality.model,residual_causality.horizon))==expected and residual_causality.status.eq('PASS').all() and (residual_causality.max_future_prefix_difference<1e-14).all() and (residual_causality.max_immature_prefix_difference<1e-14).all() and (residual_causality.max_before_maturity_difference<1e-14).all() and (residual_causality.matured_positive_control_difference>1e-14).all())
    hmm=_read(AUDIT/'hmm_seed_diagnostics.csv');negative=bool(len(hmm)==10 and (hmm.monitored_likelihood_change<0).all())
    selected=hmm[hmm.seed==1733];returned_drop=bool(len(selected)==1 and selected.returned_minus_last_monitored.iloc[0]<0)
    core=_read(AUDIT/'all_neural_recurrence_validation.csv');attention=_read(AUDIT/'attention_equation_validation.csv');classical=_read(AUDIT/'classical_formula_validation.csv')
    hmm_em=_read(AUDIT/'hmm_em_step_validation.csv')
    hmm_em_ok=(len(hmm_em)==3 and set(hmm_em.horizon)=={1,5,20} and hmm_em.status.eq('PASS').all())
    formula_ok=(len(core)==96 and core.status.eq('PASS').all() and len(attention)==48 and attention.status.eq('PASS').all() and len(classical)==12 and classical.status.eq('PASS').all() and hmm_em_ok)
    stats=_read(AUDIT/'statistical_adjusted_10000.csv');stat_ok=(len(stats)==120 and set(zip(stats.model,stats.horizon))==expected and (stats.block_length>=stats.horizon).all() and np.allclose(stats.holm_p_across_120,holm_adjust(stats.bootstrap_two_sided_p.tolist()),atol=1e-15,rtol=1e-13))
    results=[
      _gate('G1','PASS' if feature_ok else 'FAIL',f'117-feature registry and common 30-feature masks checked over {len(expected)} pairs.','shared_feature_contract','src/quant/models/gold_benchmark_data.py',None if feature_ok else 'Feature panel or identity mismatch.'),
      _gate('G2','PASS' if target_ok else 'FAIL','Canonical log(close[t+h]/close[t]) checked for every evaluation target.','canonical_target','src/quant/models/gold_benchmark_data.py',None if target_ok else 'Target mismatch.'),
      _gate('G3','INCONCLUSIVE' if split_ok and timing_ok else 'FAIL','Outer split, purging and one-row feature-date lag checked; selector preprocessing includes ranking features, every source clock remains unverified and holdout was inspected.','chronological_scope','scripts/audit_gold_selector_scope.py','Point-in-time availability and untouched evaluation not verified.' if split_ok and timing_ok else 'Outer split, target purge or feature-date evidence failed.'),
      _gate('G4','INCONCLUSIVE' if event_ok and cross_partition and tail and replay_ok and prefix_ok and residual_causality_ok else 'FAIL',f'{events} evaluation-only events checked; an audit-only resumed replay flushes all labels in 120 pairs, but the original validation handoff and tail flush are absent.','matured_queue','src/quant/models/gold_online_pipeline.py','Broader cross-partition and original-run persistent queue requirement is unverified.' if event_ok and cross_partition and tail and replay_ok and prefix_ok and residual_causality_ok else 'Evaluation event trace, boundary or audit replay mismatch.',subchecks=[{'test_name':'evaluation_only_maturity','status':'PASS' if event_ok else 'FAIL','evidence':f'{events} events','source_file':'scripts/validate_gold_audit_gates.py','failure_reason':None if event_ok else 'Event trace mismatch.'},{'test_name':'audit_only_resume_and_flush','status':'PASS' if replay_ok else 'FAIL','evidence':'Independent replay resumes and flushes all evaluation-origin labels; this is not the original runner.','source_file':'scripts/audit_gold_stateful_queue.py','failure_reason':None if replay_ok else 'Audit-only replay mismatch.'},{'test_name':'base_prefix_future_intervention','status':'PASS' if prefix_ok else 'FAIL','evidence':'All 120 base paths compare earlier predictions after later real windows and labels are reordered.','source_file':'scripts/audit_gold_base_prefix_causality.py','failure_reason':None if prefix_ok else 'Prefix causality evidence mismatch.'},{'test_name':'residual_future_and_immature_intervention','status':'PASS' if residual_causality_ok else 'FAIL','evidence':'All 120 residual paths pass future and immature label interventions and a matured-label positive control.','source_file':'scripts/audit_gold_residual_causality.py','failure_reason':None if residual_causality_ok else 'Residual causality evidence mismatch.'},{'test_name':'validation_handoff','status':'INCONCLUSIVE','evidence':'Validation labels are not supplied at evaluation start.','source_file':'scripts/audit_gold_boundary_scope.py','failure_reason':'Cross-partition state handoff not implemented.'},{'test_name':'final_queue_and_resume','status':'INCONCLUSIVE','evidence':'Final matured labels are not flushed and no state checkpoint is saved.','source_file':'src/quant/models/gold_online_pipeline.py','failure_reason':'Persistent continuation is not demonstrated.'}]),
      _gate('G5','PASS' if math_ok else 'FAIL',f'Prediction and error-decomposition identities checked; max squared-error identity discrepancy {identity_max:.17g}.','residual_arithmetic','src/quant/models/gold_online_pipeline.py',None if math_ok else 'Residual identity mismatch.'),
      _gate('G6','INCONCLUSIVE' if formula_ok and negative and returned_drop else 'FAIL','Independent one-step Gaussian-HMM EM and posterior checks pass on all three real training splits; the h=20 fit still fails the stricter nonnegative monitor criterion and its returned state is below the last monitored score.','model_formulas_and_hmm','scripts/audit_gold_hmm_em_step.py','Full reference parity and converged h=20 estimation remain unverified.' if formula_ok and negative and returned_drop else 'Model formula evidence or HMM findings changed.',subchecks=[{'test_name':'independent_hmm_em_step','status':'PASS' if hmm_em_ok else 'FAIL','evidence':'One-step log-domain forward-backward and diagonal Gaussian M-step match the installed HMM implementation for h=1,5,20 real training windows.' if hmm_em_ok else 'HMM EM-step evidence is missing or mismatched.','source_file':'scripts/audit_gold_hmm_em_step.py','failure_reason':None if hmm_em_ok else 'Independent HMM EM-step replay failed.'},{'test_name':'h20_nonnegative_monitor_change','status':'FAIL' if negative else 'INCONCLUSIVE','evidence':'All ten h=20 seed monitor changes are negative.' if negative else 'Saved negative-seed evidence changed.','source_file':'scripts/audit_gold_hmm_seeds.py','failure_reason':'Fails stricter nonnegative convergence rule.' if negative else 'Re-audit required.'},{'test_name':'hmm_returned_state_likelihood','status':'FAIL' if returned_drop else 'INCONCLUSIVE','evidence':'Selected h=20 returned state likelihood is below its last monitored score.' if returned_drop else 'Returned-state evidence changed.','source_file':'scripts/audit_gold_hmm_seeds.py','failure_reason':'Returned state fails the stricter nondecrease check.' if returned_drop else 'Re-audit required.'}]),
      _gate('G7','PASS' if metric_ok else 'FAIL',f'120 paired RMSE values independently recomputed; maximum absolute reported difference {metric_max:.17g}.','rmse_recalculation','src/quant/models/metrics.py',None if metric_ok else 'RMSE mismatch.'),
      _gate('G8','PASS' if pair_ok else 'FAIL','All paired model/horizon origin IDs, targets and historical base forecasts compared to canonical arrays.','paired_observations','src/quant/models/gold_benchmark_data.py',None if pair_ok else 'Paired prediction mismatch.'),
      _gate('G9','INCONCLUSIVE' if state_ok else 'FAIL','All recorded evaluation update states are finite and each consumed-label step is nonexpansive; alternative clipping/update policies remain untested.','online_state_trace','scripts/audit_gold_residual_stability.py','Observed sample does not establish general stability.' if state_ok else 'State trace mismatch, nonfinite value or unexpected loss increase.'),
      _gate('G10','INCONCLUSIVE' if stat_ok else 'FAIL','120 exploratory block-bootstrap results and Holm adjustment checked; previously exposed holdout cannot support the requested confirmatory conclusion.','statistical_evidence','scripts/audit_gold_statistics.py','Untouched prospective test is unavailable.' if stat_ok else 'Statistical artifact mismatch.')]
    subchecks=[sub for gate in results for sub in gate.get('subchecks',[])]
    allowed=all(g['status']=='PASS' for g in results) and all(s['status']=='PASS' for s in subchecks)
    overall='FAIL' if any(g['status']=='FAIL' for g in results) else 'PASS' if allowed else 'INCONCLUSIVE'
    return {'status':overall,
            'optimization_allowed':allowed,'gate_policy':'All correctness gates and the HMM convergence subcheck must pass before ablations.',
            'integrity_mismatches':[],'gates':results}

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    if args.output.exists():raise FileExistsError(f'refusing to overwrite {args.output}')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    try:
        report=evaluate()
    except Exception as exc:
        status='BLOCKED' if isinstance(exc,(FileNotFoundError,PermissionError)) else 'FAIL'
        reason=f'{type(exc).__name__}: {exc}'
        report={'status':status,'optimization_allowed':False,'integrity_mismatches':[],
                'gates':[_gate(f'G{i}',status,'Gate evaluation could not finish.','gate_execution','scripts/validate_gold_audit_gates.py',reason) for i in range(1,11)]}
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print({g['gate_id']:g['status'] for g in report['gates']});print('optimization_allowed',report['optimization_allowed'])
    if not report['optimization_allowed']:
        raise SystemExit(3 if report['status']=='BLOCKED' else 1 if report['status']=='FAIL' else 2)
if __name__=='__main__':main()
