"""Run Phase72 runner's no-data dry-run for Phase83 price-return horizons."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

from quant.eda.features.benchmark.eligibility import EligibilityEvidence
from quant.eda.features.benchmark.runner import run_experiment

ROOT=Path(__file__).resolve().parents[5]
PHASE=ROOT/'research/quant/phase83'
GATE=json.loads((PHASE/'execution_eligibility.json').read_text())
PROTO=PHASE/'research_protocol.json'
proto_sha=hashlib.sha256(PROTO.read_bytes()).hexdigest()
source_hashes=GATE['source_evidence_hashes']
gates=GATE['existing_gate']['gates']

def val(name):
    status=gates[name]['status']
    return True if status=='PASS' else False if status=='FAIL' else None

evidence=EligibilityEvidence(
    dataset_id='public.market_prices',
    feature_engineering_verified=val('G1_feature_engineering_verified'),
    source_lineage_verified=val('G2_source_lineage_verified'),
    historical_pit_verified=val('G3_historical_pit_verified'),
    dataset_authorized=val('G4a_dataset_authorized'),
    authorization_by_operation={'model_execution':val('G4b_operation_authorized')},
    target_construction_eligible=val('G5_target_construction_eligible'),
    evaluation_interval_integrity_verified=val('G6_evaluation_interval_integrity_verified'),
    evaluation_interval_previously_exposed=True,
    model_execution_eligible=val('G7_model_execution_eligible'),
    evidence_refs={p:p for p in source_hashes},
    evidence_hashes=source_hashes,
)

results=[]
for horizon in (1,5,20):
    spec={
        'schema_version':1,
        'experiment_id':f'xauusd_phase83_price_return_h{horizon}',
        'dataset_id':'public.market_prices',
        'source_id':'public.market_prices',
        'instrument_id':'XAUUSD',
        'source_snapshot_id':'787:787:',
        'source_snapshot_dir':'research/quant/phase83',
        'source_classification':'AUTHORIZED_INTERNAL_WAREHOUSE',
        'feature_ids':['sign_transition_persistence_20'],
        'target':{
            'target_type':'continuous',
            'horizon_rows':horizon,
            'protocol_id':'xauusd_forward_log_return_price_tournament_phase83_v1',
            'protocol_path':'research/quant/phase83/research_protocol.json',
            'protocol_sha256':proto_sha,
            'target_column':'forward_log_return',
            'metrics':['mae','rmse']
        },
        'temporal_columns':{
            'observation_time':'observation_timestamp',
            'feature_available_at':'feature_available_at',
            'prediction_cutoff':'prediction_cutoff',
            'target_interval_start':'target_interval_start',
            'target_realization':'target_realization_time',
            'label_available_at':'label_available_at'
        },
        'split':{
            'n_splits':4,'min_train_size':100,'test_size':100,
            'embargo_observations':horizon,'test_exposure_status':'EXPOSED'
        },
        'model':{'adapter_id':'ridge','config':{'alpha':1.0}},
        'preprocessing':{'scale':True,'impute_strategy':'median'},
        'metrics':['mae','rmse'],
        'execution_default':'dry_run',
        'research_mode':{
            'mode':'RETROSPECTIVE_EXPLORATORY',
            'intended_operation':'model_execution',
            'authorization_evidence':{
                'feature_engineering':'AUTHORIZED',
                'descriptive_statistics':'AUTHORIZED',
                'target_generation':'UNVERIFIED',
                'model_training':'UNVERIFIED',
                'model_evaluation':'UNVERIFIED',
                'model_execution':'UNVERIFIED'
            },
            'pit_evidence':'UNKNOWN',
            'evaluation_protocol':{'protocol_id':'xauusd_forward_log_return_price_tournament_phase83_v1'},
            'output_claim_level':'EXPLORATORY_MODEL_RESULT'
        }
    }
    results.append(run_experiment(spec,evidence,mode='dry_run'))

output={
    'phase':83,
    'status':'DRY_RUN_BLOCKED_NO_EMPIRICAL_EXECUTION',
    'runner':'quant.eda.features.benchmark.runner.run_experiment',
    'snapshot_id':'787:787:',
    'horizons':results,
    'invariants':{
        'no_data_supplier_invoked':all(not r['data_supplier_invoked'] for r in results),
        'no_target_construction':all(not r['target_construction_performed'] for r in results),
        'no_model_fit':all(not r['model_fit_performed'] for r in results),
        'no_prediction_artifacts':True
    },
    'feature_ids_by_horizon':{f'h{h}':['sign_transition_persistence_20'] for h in (1,5,20)},
    'phase82_gate_reused':GATE['existing_gate']['status'],
    'authorization_note':'No operation permission was inferred from feature_engineering permission; no target or model supplier was passed to the runner.'
}
if not all(output['invariants'].values()):
    raise SystemExit('runner dry-run violated the no-data invariant')
(PHASE/'agents/models/runner_dryrun_results.json').write_text(json.dumps(output,indent=2)+'\n')
print(json.dumps({'status':output['status'],'horizons':len(results),'data_suppliers_invoked':not output['invariants']['no_data_supplier_invoked'],'target_constructed':not output['invariants']['no_target_construction'],'model_fit':not output['invariants']['no_model_fit']},indent=2))
