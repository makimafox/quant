import copy
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

import quant.models.gold_benchmark_data as data
from quant.models.gold_benchmark import _check_windows, _online_predictions


@pytest.fixture(scope='module')
def benchmark():
    return data.load_benchmark()


def test_canonical_windows_and_labels(benchmark):
    assert len(benchmark.feature_names) == 117
    split = benchmark.contract['split']
    for h in (1, 5, 20):
        for partition in ('train', 'validation', 'evaluation'):
            ids, x, y = benchmark.batch(h, partition)
            assert x.shape == (len(ids), 8, 117)
            assert len(set(ids)) == len(ids) == len(y)
            if partition == 'train':
                assert ids[-1] + h < split['validation_start']
            if partition == 'validation':
                assert ids[0] - 7 >= split['validation_start']
                assert ids[-1] + h < split['evaluation_start']
            if partition == 'evaluation':
                assert ids[0] - 7 >= split['evaluation_start']


def test_feature_count_order_and_type_are_enforced(benchmark):
    frame = pd.DataFrame(np.zeros((1, 117)), columns=benchmark.feature_names)
    data.validate_feature_frame(frame, list(benchmark.feature_names))
    for invalid in (frame.iloc[:, :-1], frame.iloc[:, ::-1], frame.assign(unregistered=0)):
        with pytest.raises(ValueError, match='feature count'):
            data.validate_feature_frame(invalid, list(benchmark.feature_names))
    frame[frame.columns[0]] = 'non_numeric'
    with pytest.raises(ValueError, match='numeric'):
        data.validate_feature_frame(frame, list(benchmark.feature_names))


def test_sample_ids_targets_and_nonfinite_predictions_are_rejected(benchmark):
    ids, _, y = benchmark.batch(5, 'evaluation')
    valid = pd.DataFrame({'sample_id': ids, 'actual': y, 'prediction': np.zeros(len(ids))})
    data.validate_predictions(ids, y, valid)
    for broken in (valid.iloc[1:], pd.concat([valid.iloc[:1], valid.iloc[:-1]], ignore_index=True)):
        with pytest.raises(ValueError, match='sample IDs'):
            data.validate_predictions(ids, y, broken)
    altered = valid.copy(); altered.loc[0, 'actual'] += 1
    with pytest.raises(ValueError, match='targets'):
        data.validate_predictions(ids, y, altered)
    altered = valid.copy(); altered.loc[0, 'prediction'] = np.nan
    with pytest.raises(ValueError, match='finite'):
        data.validate_predictions(ids, y, altered)


def test_contract_hash_and_lookback_are_enforced(tmp_path, monkeypatch):
    path = tmp_path / 'contract.json'
    contract = json.loads(data.CONTRACT_PATH.read_text())
    contract['lookback'] = 7
    path.write_text(json.dumps(contract))
    with pytest.raises(ValueError, match='contract hash'):
        data.load_benchmark(path)
    monkeypatch.setattr(data, 'CONTRACT_SHA256', hashlib.sha256(path.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match='protocol'):
        data.load_benchmark(path)
    with pytest.raises(ValueError, match='8 x 117'):
        _check_windows(np.zeros((2,7,117)), np.zeros((2,8,117)), np.zeros((2,8,117)))


@pytest.mark.parametrize(('mutation', 'message'), [('split', 'split boundaries'), ('sample', 'sample IDs'), ('registry', 'registry hash'), ('dataset', 'dataset hash')])
def test_frozen_inputs_are_checked(tmp_path, monkeypatch, mutation, message):
    contract = json.loads(data.CONTRACT_PATH.read_text())
    if mutation == 'split':
        contract['split']['validation_start'] += 1
    elif mutation == 'sample':
        contract['sample_ids']['1']['evaluation'].pop()
    elif mutation == 'registry':
        contract['feature_registry']['sha256'] = '0' * 64
    else:
        contract['dataset']['sha256']['X.csv'] = '0' * 64
    path = tmp_path / 'contract.json'
    path.write_text(json.dumps(contract))
    monkeypatch.setattr(data, 'CONTRACT_SHA256', hashlib.sha256(path.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match=message):
        data.load_benchmark(path)


def test_preprocessing_statistics_use_only_training_rows(benchmark):
    x, _, _, rows, _, _ = data._canonical_inputs(data.Path(benchmark.contract['dataset']['path']))
    raw = x.to_numpy(float)
    training = raw[benchmark.preprocessing_fit_rows]
    medians = np.array([np.median(col[np.isfinite(col)]) for col in training.T])
    filled = np.where(np.isfinite(training), training, medians)
    np.testing.assert_allclose(benchmark.medians, medians)
    np.testing.assert_allclose(benchmark.means, filled.mean(axis=0))
    assert benchmark.preprocessing_fit_rows.max() < benchmark.contract['split']['validation_start']


def test_online_updates_wait_for_target_maturity():
    def state():
        return {'rls_state': (np.zeros(2), np.eye(2)), 'linear_state': np.zeros(2),
                'kernel_state':np.zeros(2), 'evaluation_design':np.ones((4,2)), 'evaluation_phi':np.ones((4,2))}
    ids = np.array([10, 11, 12, 13])
    baseline = _online_predictions(state(), np.ones(4), ids, 2)
    changed = _online_predictions(state(), np.array([9.,1.,1.,1.]), ids, 2)
    for name in baseline:
        np.testing.assert_allclose(baseline[name][:2], changed[name][:2])
        assert baseline[name][2] != changed[name][2]


def test_kernel_adapter_does_not_refit_shared_standardization():
    from quant.models.kernel_regression import GaussianNadarayaWatsonRegressor
    x = np.array([[10., 0.], [20., 3.], [40., -2.]])
    model = GaussianNadarayaWatsonRegressor(bandwidth=4., standardize=False).fit(x, np.array([0., 1., 2.]))
    np.testing.assert_array_equal(model.feature_mean_, [0., 0.])
    np.testing.assert_array_equal(model.feature_scale_, [1., 1.])
    np.testing.assert_allclose(model.features_, x)


def test_ridge_intercept_is_not_regularized():
    from quant.models.gold_benchmark import _linear_train
    coefficients, _ = _linear_train(np.zeros((4, 2)), np.full(4, 3.), 10., penalize_intercept=False)
    np.testing.assert_allclose(coefficients, [3., 0., 0.])


def test_native_outputs_are_explicitly_outside_controlled_mode():
    from quant.models.benchmark_metadata import native_benchmark_metadata
    metadata = native_benchmark_metadata()
    assert metadata['benchmark_mode'] == 'NATIVE_MODEL'
    assert metadata['controlled_benchmark_compliance'] == 'NOT_ASSERTED'
    assert data.Path(metadata['controlled_benchmark_reference']).is_file()


def test_future_adapter_registration_requires_all_ordered_features(benchmark, tmp_path):
    from quant.models.gold_benchmark_adapters import ModelRegistry
    class Adapter:
        feature_ids = benchmark.feature_names
        lookback = 8
        representation = 'flattened'
        model_version = 'test-v1'
        parameter_count = 0
        training_configuration = {}
        seed = 1729
        update_policy = 'offline_fixed'
        def fit(self, train_x, train_y, validation_x, validation_y):
            assert train_x.shape[1] == validation_x.shape[1] == 936
        def predict(self, x, ids):
            return ids, np.zeros(len(x))
    registry = ModelRegistry(benchmark)
    model = Adapter()
    model.feature_ids = model.feature_ids[:-1]
    with pytest.raises(ValueError, match='all registered'):
        registry.register('bad', model)
    model.feature_ids = benchmark.feature_names
    registry.register('good', model)
    frame, result = registry.evaluate('good', 1)
    assert len(frame) == result['evaluation_count'] == 509
    saved = registry.save_result('good', 1, tmp_path / 'custom_run')
    assert saved['prediction_artifact_sha256'] == data.sha256_file(tmp_path / 'custom_run' / 'predictions.csv')
    assert saved['contract_sha256'] == benchmark.contract_sha256
    model.lookback = 7
    with pytest.raises(ValueError, match='changed'):
        registry.evaluate('good', 1)
