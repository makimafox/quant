import hashlib
import json

import numpy as np
import pytest
import torch

from quant.models.gated_deltanet2 import GatedDeltaNet2
from quant.models import deltanet2_inference


def test_checkpoint_inference_checks_horizon_and_reproduces_predictions(tmp_path, monkeypatch):
    class Benchmark:
        contract_sha256 = 'a' * 64
        contract = {'protocol_version': 'test'}
        dates = np.array(['2024-01-01', '2024-01-02'])
        def batch(self, horizon, partition):
            assert (horizon, partition) == (1, 'evaluation')
            return np.array([0, 1]), np.ones((2, 8, 3)), np.array([.1, .2])

    torch.manual_seed(1)
    # Retain the real architecture but adapt its input dimension to a compact fixture.
    original = GatedDeltaNet2
    monkeypatch.setattr(deltanet2_inference, 'GatedDeltaNet2',
                        lambda _input, hidden, key, value: original(3, hidden, key, value))
    monkeypatch.setattr(deltanet2_inference, 'load_benchmark', lambda: Benchmark())
    monkeypatch.setattr(deltanet2_inference, 'assert_contract_unchanged', lambda _contract: None)
    model = original(3, 4, 2, 2)
    checkpoint = tmp_path / 'neural_deltanet2_h1.pt'
    torch.save({'config': {'hidden_dim': 4, 'key_dim': 2, 'value_dim': 2},
                'target_scale': 0.5, 'state_dict': model.state_dict()}, checkpoint)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    (tmp_path / 'manifest.json').write_text(json.dumps({'contract_sha256':'a' * 64,
                                                       'artifacts':{checkpoint.name:digest}}))
    output = tmp_path / 'output'
    result = deltanet2_inference.predict_checkpoint(checkpoint, 1, output)
    with torch.inference_mode():
        expected = model(torch.ones((2, 8, 3)))[0][:, -1].numpy() * .5
    import pandas as pd
    actual = pd.read_csv(output / 'predictions.csv').prediction.to_numpy()
    np.testing.assert_allclose(actual, expected, rtol=1e-6)
    assert result['metrics']['n'] == 2
    with pytest.raises(ValueError, match='filename'):
        deltanet2_inference.predict_checkpoint(checkpoint, 5, tmp_path / 'wrong')
    checkpoint.write_bytes(b'tampered')
    with pytest.raises(ValueError, match='hash'):
        deltanet2_inference.predict_checkpoint(checkpoint, 1, tmp_path / 'tampered')
