import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from quant.models import gold_online_pipeline as pipeline


def test_updates_only_after_label_maturity_on_original_timeline():
    ids = np.array([2, 3, 6, 7])
    x = np.ones((4, 1))
    y = np.array([3., 4., 5., 6.])
    base = np.zeros(4)
    prediction, _, count = pipeline.online_residual_forecast(ids, x, y, base, 3)
    assert count.tolist() == [0, 0, 2, 2]
    changed = y.copy()
    changed[2:] += 100
    other, _, _ = pipeline.online_residual_forecast(ids, x, changed, base, 3)
    np.testing.assert_array_equal(prediction, other)
    assert prediction[2] > 0


def test_rejects_unordered_ids():
    with pytest.raises(ValueError):
        pipeline.online_residual_forecast([2, 2], [[1], [1]], [1, 2], [0, 0], 1)


def test_pipeline_covers_every_model_and_horizon(tmp_path, monkeypatch):
    ids = np.array([10, 31, 52])
    x = np.ones((3, 8, 2))
    y = np.array([0.01, -0.02, 0.03])
    benchmark = SimpleNamespace(contract={}, contract_sha256='contract', feature_names=('a', 'b'),
                                batch=lambda h, partition: (ids, x, y))
    monkeypatch.setattr(pipeline, 'load_benchmark', lambda: benchmark)
    monkeypatch.setattr(pipeline, 'assert_contract_unchanged', lambda _: None)
    def fake_base(path, **kwargs):
        path.mkdir()
        (path / 'manifest.json').write_text('{}')
        (path / 'selected_features.json').write_text(json.dumps({str(h): {'feature_ids': ['a']} for h in (1, 5, 20)}))
        pd.DataFrame([{'model': name, 'horizon': h, 'sample_id': int(i), 'actual': v,
                       'prediction': 0., 'observation_date': '2020-01-01'}
                      for h in (1, 5, 20) for name in pipeline.ALL_MODELS
                      for i, v in zip(ids, y)]).to_csv(path / 'predictions.csv', index=False)
    monkeypatch.setattr(pipeline, 'run_base', fake_base)
    output = tmp_path / 'run'
    pipeline.run(output)
    results = pd.read_csv(output / 'results.csv')
    assert len(results) == 120
    assert results.groupby('horizon').model.nunique().eq(40).all()
    predictions = pd.read_csv(output / 'predictions.csv')
    assert len(predictions) == 360
    assert predictions.groupby(['model', 'horizon']).matured_update_count.last().eq(2).all()
    assert json.loads((output / 'manifest.json').read_text())['base_manifest_sha256']
