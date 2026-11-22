"""Verify gate logic against saved real Gold evidence."""
from pathlib import Path
import numpy as np
import pandas as pd
from scripts import validate_gold_audit_gates as gates


def test_computed_gates_require_current_correctness_and_prospective_evidence():
    result=gates.evaluate()
    assert result['status']=='INCONCLUSIVE'
    assert not result['optimization_allowed']
    status={row['gate_id']:row['status'] for row in result['gates']}
    assert status == {'G1':'PASS','G2':'PASS','G3':'INCONCLUSIVE','G4':'INCONCLUSIVE',
                      'G5':'PASS','G6':'INCONCLUSIVE','G7':'PASS','G8':'PASS',
                      'G9':'INCONCLUSIVE','G10':'INCONCLUSIVE'}
    hmm=[g for g in result['gates'] if g['gate_id']=='G6'][0]
    assert [check['status'] for check in hmm['subchecks']] == ['PASS', 'FAIL', 'FAIL']
    schedule = [g for g in result['gates'] if g['gate_id'] == 'G4'][0]
    assert [check['status'] for check in schedule['subchecks']] == ['PASS', 'PASS', 'PASS', 'PASS', 'INCONCLUSIVE', 'INCONCLUSIVE']


def test_gate_rejects_changed_residual_on_real_saved_prediction():
    frame=pd.read_csv(gates.ROOT/'predictions.csv',float_precision='round_trip').iloc[:10]
    y=frame.actual.to_numpy();base=frame.base_prediction.to_numpy()
    online=frame.prediction.to_numpy();correction=frame.online_correction.to_numpy()
    assert gates.residual_identity(y,base,online,correction)
    changed=online.copy();changed[0]+=0.01
    assert not gates.residual_identity(y,base,changed,correction)


def test_missing_pinned_evidence_blocks_gates(monkeypatch):
    original=gates._sha
    def wrong_hash(path:Path):
        return '0'*64 if path.name=='feature_contract.json' else original(path)
    monkeypatch.setattr(gates,'_sha',wrong_hash)
    result=gates.evaluate()
    assert result['status']=='BLOCKED'
    assert not result['optimization_allowed']
    assert all(row['status']=='BLOCKED' for row in result['gates'])
    assert any('feature_contract.json' in name for name in result['integrity_mismatches'])


def test_gate_cli_fails_closed_when_status_is_inconclusive(tmp_path):
    import subprocess
    import sys

    output = tmp_path / 'gates.json'
    process = subprocess.run([sys.executable, 'scripts/validate_gold_audit_gates.py', '--output', str(output)],
                             capture_output=True, text=True, check=False)
    assert process.returncode == 2
    assert output.is_file()
    assert 'optimization_allowed False' in process.stdout


def test_changed_root_prediction_hash_blocks_gates(monkeypatch):
    original = gates._sha
    def wrong_hash(path: Path):
        return '0' * 64 if path == gates.ROOT / 'predictions.csv' else original(path)
    monkeypatch.setattr(gates, '_sha', wrong_hash)
    result = gates.evaluate()
    assert result['status'] == 'BLOCKED'
    assert not result['optimization_allowed']
    assert str(gates.ROOT / 'predictions.csv') in result['integrity_mismatches']
