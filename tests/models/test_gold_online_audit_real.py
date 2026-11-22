"""Regression checks on the saved real-data online run and its frozen input."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant.models.gold_benchmark_data import load_benchmark
from quant.models.gold_online_pipeline import online_residual_forecast

ROOT = Path('reports/models/gold/online-40')


@pytest.mark.parametrize('horizon', [1, 5, 20])
def test_real_forecasts_replay_and_no_future_label_access(horizon):
    benchmark = load_benchmark()
    ids, windows, target = benchmark.batch(horizon, 'evaluation')
    selection = json.loads((ROOT / 'base/selected_features.json').read_text())
    mask = np.isin(benchmark.feature_names, selection[str(horizon)]['feature_ids'])
    prediction = pd.read_csv(ROOT / 'predictions.csv', float_precision='round_trip')
    row = prediction[(prediction.model == 'ridge') & (prediction.horizon == horizon)]
    np.testing.assert_array_equal(row.sample_id, ids)
    base = row.base_prediction.to_numpy()
    x = windows[:, -1, mask]
    forecast, correction, counts = online_residual_forecast(ids, x, target, base, horizon)
    np.testing.assert_array_equal(forecast, row.prediction)
    np.testing.assert_array_equal(correction, row.online_correction)
    np.testing.assert_array_equal(counts, row.matured_update_count)
    # Swap two real future labels: earlier predictions must be unchanged.
    changed = target.copy()
    changed[-2:] = changed[-2:][::-1]
    modified, _, _ = online_residual_forecast(ids, x, changed, base, horizon)
    before_maturity = ids < ids[-2] + horizon
    np.testing.assert_array_equal(forecast[before_maturity], modified[before_maturity])


def test_all_saved_pairs_reproduce_reported_rmse_and_residual_identity():
    online = pd.read_csv(ROOT / 'predictions.csv', float_precision='round_trip')
    base_result = pd.read_csv(ROOT / 'base/results.csv', float_precision='round_trip').set_index(['model', 'horizon'])
    online_result = pd.read_csv(ROOT / 'results.csv', float_precision='round_trip').set_index(['model', 'horizon'])
    assert online.groupby(['model', 'horizon']).ngroups == 120
    for key, frame in online.groupby(['model', 'horizon']):
        e = frame.actual.to_numpy() - frame.base_prediction.to_numpy()
        eo = frame.actual.to_numpy() - frame.prediction.to_numpy()
        c = frame.online_correction.to_numpy()
        np.testing.assert_allclose(eo * eo - e * e, c * c - 2 * e * c, rtol=1e-11, atol=1e-15)
        assert np.isclose(np.sqrt(np.mean(e * e)), base_result.loc[key, 'rmse'], rtol=1e-14)
        assert np.isclose(np.sqrt(np.mean(eo * eo)), online_result.loc[key, 'rmse'], rtol=1e-14)


@pytest.mark.parametrize('name', ['online_rls', 'linear_delta', 'kernel_delta', 'hmm_delta'])
@pytest.mark.parametrize('horizon', [1, 5, 20])
def test_online_base_models_obey_real_label_maturity(name, horizon, tmp_path):
    from threadpoolctl import threadpool_limits
    from quant.models.gold_permutation_feature_run import apply_mask, fit_one

    benchmark = load_benchmark()
    selection = json.loads((ROOT / 'base/selected_features.json').read_text())
    mask = np.isin(benchmark.feature_names, selection[str(horizon)]['feature_ids'])
    train = apply_mask(benchmark.batch(horizon, 'train'), mask)
    valid = apply_mask(benchmark.batch(horizon, 'validation'), mask)
    ids, x, y = apply_mask(benchmark.batch(horizon, 'evaluation'), mask)
    # Use real observations, retaining enough history to observe delayed updates.
    ids, x, y = ids[:45], x[:45], y[:45]
    saved = pd.read_csv(ROOT / 'base/results.csv')
    params = json.loads(saved[(saved.model == name) & (saved.horizon == horizon)].configuration_reused.iloc[0])
    with threadpool_limits(limits=1):
        predictor, _, _, _ = fit_one(name, params, horizon, train, valid, mask,
                                     {'feature_names': benchmark.feature_names}, tmp_path,
                                     epochs=1, patience=1, device='cpu')
        original = predictor((ids, x, y))
        observed = pd.read_csv(ROOT / 'base/predictions.csv', float_precision='round_trip')
        expected = observed[(observed.model == name) & (observed.horizon == horizon)].prediction.to_numpy()[:len(ids)]
        np.testing.assert_allclose(original, expected, rtol=1e-11, atol=1e-13)
        altered = y.copy()
        altered[0], altered[-1] = altered[-1], altered[0]
        modified = predictor((ids, x, altered))
    before = ids < ids[0] + horizon
    np.testing.assert_array_equal(original[before], modified[before])
    assert np.any(original[~before] != modified[~before])


def test_rls_matches_direct_ridge_refit_on_real_observations():
    from quant.models.gold_optuna import rls_forecast

    b = load_benchmark()
    _, train_x, train_y = b.batch(5, 'train')
    ids, x, y = b.batch(5, 'evaluation')
    # A small slice of actual observations makes the direct linear solve tractable.
    train_x, train_y = train_x[:80, :, :2], train_y[:80]
    ids, x, y = ids[:30], x[:30, :, :2], y[:30]
    alpha = 3.0
    forecast = rls_forecast(train_x, train_y, x, y, ids, 5, alpha)
    train_design = np.column_stack([np.ones(len(train_x)), train_x.reshape(len(train_x), -1)])
    evaluation_design = np.column_stack([np.ones(len(x)), x.reshape(len(x), -1)])
    expected = []
    for i, origin in enumerate(ids):
        matured = np.flatnonzero(ids[:i] + 5 <= origin)
        design = np.concatenate([train_design, evaluation_design[matured]])
        labels = np.concatenate([train_y, y[matured]])
        coefficients = np.linalg.solve(design.T @ design + alpha * np.eye(design.shape[1]), design.T @ labels)
        expected.append(evaluation_design[i] @ coefficients)
    np.testing.assert_allclose(forecast, expected, rtol=1e-10, atol=1e-12)


def test_first_real_matured_residual_update_matches_normalized_lms_equation():
    benchmark = load_benchmark()
    ids, windows, targets = benchmark.batch(1, 'evaluation')
    chosen = json.loads((ROOT / 'base/selected_features.json').read_text())['1']['feature_ids']
    mask = np.isin(benchmark.feature_names, chosen)
    saved = pd.read_csv(ROOT / 'predictions.csv', float_precision='round_trip')
    frame = saved[(saved.model == 'ridge') & (saved.horizon == 1)]
    base = frame.base_prediction.to_numpy()[:2]
    x = windows[:2, -1, mask]
    forecast, correction, counts = online_residual_forecast(ids[:2], x, targets[:2], base, 1)
    first = np.r_[1., x[0]]
    second = np.r_[1., x[1]]
    residual = targets[0] - base[0]
    expected_weights = 0.1 * residual * first / (1.0 + first @ first)
    np.testing.assert_allclose(correction, [0., expected_weights @ second], rtol=1e-14, atol=1e-16)
    np.testing.assert_array_equal(counts, [0, 1])
    assert abs(residual - first @ expected_weights) <= abs(residual)
    assert np.isfinite(forecast).all()


def test_exploratory_statistics_match_real_saved_paired_losses():
    from quant.models.metrics import holm_adjust

    stats = pd.read_csv('reports/online_learning_audit/statistical_adjusted_10000.csv')
    forecasts = pd.read_csv(ROOT / 'predictions.csv', float_precision='round_trip')
    assert len(stats) == 120
    expected_adjusted = holm_adjust(stats.bootstrap_two_sided_p.tolist())
    np.testing.assert_allclose(stats.holm_p_across_120, expected_adjusted, rtol=1e-13, atol=1e-15)
    for row in stats.itertuples():
        part = forecasts[(forecasts.model == row.model) & (forecasts.horizon == row.horizon)]
        base_error = part.actual.to_numpy() - part.base_prediction.to_numpy()
        online_error = part.actual.to_numpy() - part.prediction.to_numpy()
        loss = online_error**2 - base_error**2
        assert row.n == len(loss)
        assert row.block_length >= row.horizon
        assert row.bootstrap_replicates == 10000
        np.testing.assert_allclose(row.mean_paired_loss_difference, np.mean(loss), rtol=1e-12, atol=1e-16)
        np.testing.assert_allclose(row.share_improved, np.mean(loss < 0), rtol=1e-12, atol=1e-16)


def test_horizon_correction_mechanism_summary_reproduces_saved_real_forecasts():
    from quant.models.gold_permutation_feature_run import ALL_MODELS

    summary = pd.read_csv('reports/online_learning_audit/correction_mechanism_by_horizon.csv')
    assert list(summary.horizon) == [1, 5, 20]
    assert summary.n_models.eq(40).all()
    assert summary.models_with_higher_rmse.eq(40).all()
    assert summary.loc[summary.horizon == 20, 'models_with_negative_correction_residual_correlation'].item() >= 39
    assert summary.loc[summary.horizon == 20, 'median_correction_to_base_rms_across_models'].item() > 0.8
    predictions = pd.read_csv(ROOT / 'predictions.csv', float_precision='round_trip')
    assert set(predictions.model) == set(ALL_MODELS)
    for row in summary.itertuples():
        paired = predictions[predictions.horizon == row.horizon]
        differences = []
        for _, frame in paired.groupby('model'):
            e = frame.actual.to_numpy() - frame.base_prediction.to_numpy()
            c = frame.online_correction.to_numpy()
            eo = frame.actual.to_numpy() - frame.prediction.to_numpy()
            differences.append(np.mean(eo * eo) - np.mean(e * e))
        np.testing.assert_allclose(row.mean_mse_difference_across_models, np.mean(differences), rtol=1e-12, atol=1e-15)


def test_archived_gold_snapshots_do_not_supply_an_eligible_untouched_period():
    inventory = json.loads(Path('reports/online_learning_audit/prospective_data_inventory.json').read_text())
    snapshots = pd.read_csv('reports/online_learning_audit/prospective_data_inventory.csv')
    assert inventory['evaluation_target_end'] == '2026-11-05'
    assert inventory['snapshots_checked'] == 3
    assert inventory['eligible_snapshot_count'] == 0
    assert inventory['latest_gold_observation_across_checked_snapshots'] == '2026-11-05'
    assert inventory['status'] == 'NO_ELIGIBLE_POST_EVALUATION_GOLD_DATA'
    assert snapshots.gold_rows_after_evaluation_target_end.eq(0).all()
    assert snapshots.available_at_nonnull_rows.eq(0).all()
    assert snapshots.availability_statuses.eq('HISTORICAL_DESCRIPTIVE_ONLY').all()
    assert not snapshots.eligible_for_untouched_test.any()


def test_independent_hmm_em_and_state_mean_checks_cover_all_horizons():
    checked = pd.read_csv('reports/online_learning_audit/hmm_em_step_validation.csv')
    assert list(checked.horizon) == [1, 5, 20]
    assert checked.states.eq(2).all()
    assert checked.training_sequences.gt(0).all()
    assert checked.feature_count.eq(30).all()
    assert checked.status.eq('PASS').all()
    error_columns = [column for column in checked if column.endswith('difference') or column.endswith('error')]
    assert (checked[error_columns].to_numpy() < 1e-8).all()


def test_selection_provenance_covers_all_pairs_and_uses_completed_best_trials():
    from quant.models.gold_permutation_feature_run import ALL_MODELS

    records = pd.read_csv('reports/online_learning_audit/selection_provenance.csv')
    assert len(records) == 120
    assert set(records.model) == set(ALL_MODELS)
    assert set(records.horizon) == {1, 5, 20}
    assert not records.duplicated(['model', 'horizon']).any()
    assert records.status.eq('PASS').all()
    assert records.trial_matches.all() and records.parameters_match.all()
    assert records.validation_value_matches.all()


def test_internal_selector_fit_targets_do_not_overlap_ranking_origins():
    b = load_benchmark()
    assert b.preprocessing_fit_rows.max() < b.contract['split']['validation_start']
    for horizon in (1, 5, 20):
        ids, _, _ = b.batch(horizon, 'train')
        split = max(2, min(len(ids) - 2, int(len(ids) * .8)))
        fit_end = max(2, split - horizon)
        assert (ids[:fit_end] + horizon).max() < ids[split]


@pytest.mark.parametrize('horizon', [1, 5, 20])
def test_shared_mask_preserves_selected_real_features_and_source_windows(horizon):
    from quant.models.gold_permutation_feature_run import apply_mask

    b = load_benchmark()
    batch = b.batch(horizon, 'evaluation')
    selected = json.loads((ROOT / 'base/selected_features.json').read_text())[str(horizon)]['feature_ids']
    mask = np.isin(b.feature_names, selected)
    original = batch[1][:3].copy()
    masked = apply_mask((batch[0][:3], batch[1][:3], batch[2][:3]), mask)
    assert mask.sum() == 30
    np.testing.assert_array_equal(masked[1][:, :, mask], original[:, :, mask])
    assert np.count_nonzero(masked[1][:, :, ~mask]) == 0
    np.testing.assert_array_equal(batch[1][:3], original)


def test_hmm_convergence_evidence_reports_negative_likelihood_change():
    checks = pd.read_csv('reports/online_learning_audit/hmm_convergence_validation.csv')
    row = checks[(checks.horizon == 20) & (checks.states == 2)].iloc[0]
    assert row.last_likelihood_change < 0
    assert abs(row.last_likelihood_change) < row.tolerance
    assert row.status == 'INCONCLUSIVE'
    affected = pd.read_csv('reports/online_learning_audit/hmm_affected_model_pairs.csv')
    assert len(affected) == 10
    assert affected.horizon.eq(20).all()
    assert affected.model.str.contains('hmm').all()
    assert affected.causal_effect_on_residual_gap.eq('not_established').all()


def test_hmm_seed_diagnostics_records_returned_model_likelihood():
    diagnostics = pd.read_csv('reports/online_learning_audit/hmm_seed_diagnostics.csv')
    assert len(diagnostics) == 10
    selected = diagnostics[diagnostics.seed == 1733].iloc[0]
    assert selected.selected_runner_accepts and not selected.other_runner_accepts
    assert selected.returned_model_training_likelihood < selected.last_monitored_likelihood
    assert not diagnostics.other_runner_accepts.any()
    prior = json.loads(Path('reports/online_learning_audit/hmm_prior_diagnostic.json').read_text())
    assert prior['training_windows'] == 1624
    assert prior['branches'][0]['valid_positive_variances']
    assert not prior['branches'][1]['valid_positive_variances']


def test_hmm_covariance_diagnostic_identifies_near_degenerate_real_indicator():
    frame = pd.read_csv('reports/online_learning_audit/hmm_variance_diagnostic.csv')
    assert len(frame) == 60
    value = frame[(frame.state == 0) & (frame.feature == 'gold_is_upside_tail_252')].iloc[0]
    assert 0 < value.returned_model_variance < 1e-5
    assert value.next_step_without_prior_variance <= 0
    assert value.training_observed_std > 0.9


def test_temporal_diagnostics_reconcile_with_full_real_forecast_sample():
    temporal = pd.read_csv('reports/online_learning_audit/temporal_diagnostics.csv')
    metrics = pd.read_csv('reports/online_learning_audit/metric_recalculation.csv').set_index(['model', 'horizon'])
    assert len(temporal) == 480
    for key, group in temporal.groupby(['model', 'horizon']):
        assert group.block.tolist() == [1, 2, 3, 4]
        row = metrics.loc[key]
        assert group.n.sum() == row.n_predictions
        combined = np.average(group.mse_difference, weights=group.n)
        expected = row.online_rmse**2 - row.base_rmse**2
        np.testing.assert_allclose(combined, expected, rtol=1e-11, atol=1e-15)


def test_every_neural_recurrent_core_has_real_window_reference_check():
    from quant.models.gold_permutation_feature_run import ALL_MODELS, CLASSICAL

    frame = pd.read_csv('reports/online_learning_audit/all_neural_recurrence_validation.csv')
    assert len(frame) == 96
    assert set(frame.model) == set(ALL_MODELS) - set(CLASSICAL)
    assert frame.groupby('model').horizon.nunique().eq(3).all()
    assert frame.status.eq('PASS').all()
    assert frame.max_state_error.max() < 2e-6


def test_hmm_indicator_audit_preserves_weight_and_binary_counts():
    data = json.loads(Path('reports/online_learning_audit/hmm_indicator_diagnostic.json').read_text())
    assert data['flag_one_tokens'] + data['flag_zero_tokens'] == data['token_count_in_overlapping_windows']
    assert data['binary_values_after_training_imputation_and_inverse_scaling']
    assert data['window_tokens_are_not_independent_or_unique_dates']
    total = sum(row['posterior_weighted_flag_one_count'] for row in data['states'])
    np.testing.assert_allclose(total, data['flag_one_tokens'], rtol=1e-12)
    assert data['states'][0]['posterior_weighted_flag_one_share'] < 1e-12


def test_attention_and_classical_formula_checks_cover_saved_models():
    from quant.models.gold_permutation_feature_run import ATTENTION_MODELS, ATTENTION_HYBRIDS

    attention = pd.read_csv('reports/online_learning_audit/attention_equation_validation.csv')
    assert len(attention) == 48
    assert set(attention.model) == set(ATTENTION_MODELS) | set(ATTENTION_HYBRIDS)
    assert attention.status.eq('PASS').all() and attention.mask_correct.all()
    classical = pd.read_csv('reports/online_learning_audit/classical_formula_validation.csv')
    assert len(classical) == 12
    assert set(classical.model) == {'ridge', 'online_rls', 'nadaraya_watson', 'hmm'}
    assert classical.status.eq('PASS').all()


def test_online_boundary_scope_matches_real_prediction_queue():
    b = load_benchmark()
    scope = json.loads(Path('reports/online_learning_audit/online_boundary_scope.json').read_text())
    prediction = pd.read_csv(ROOT / 'predictions.csv')
    for h in (1, 5, 20):
        valid, _, _ = b.batch(h, 'validation')
        ids, _, _ = b.batch(h, 'evaluation')
        record = scope[str(h)]
        mature_validation = valid[valid + h <= ids[0]]
        pending = ids[ids + h > ids[-1]]
        row = prediction[(prediction.model == 'ridge') & (prediction.horizon == h)]
        assert record['validation_labels_mature_by_first_evaluation_origin'] == len(mature_validation)
        assert record['pending_origin_indices'] == pending.tolist()
        assert record['evaluation_labels_consumed_by_last_forecast'] == int(row.matured_update_count.iloc[-1])
        assert record['evaluation_labels_pending_after_last_forecast'] == len(pending)


def test_all_base_model_paths_have_real_data_future_prefix_checks():
    from quant.models.gold_permutation_feature_run import ALL_MODELS

    evidence = pd.read_csv('reports/online_learning_audit/base_prefix_causality.csv')
    assert len(evidence) == 120
    assert set(evidence.model) == set(ALL_MODELS)
    assert evidence.groupby('model').horizon.nunique().eq(3).all()
    assert evidence.status.eq('PASS').all()
    assert evidence.later_real_windows_and_labels_reordered.all()
    assert evidence.untouched_prefix_count.eq(32).all()
    assert evidence.max_earlier_prediction_difference.max() < 1e-14


def test_frozen_feature_timing_and_imputation_evidence_cover_registered_panel():
    b = load_benchmark()
    summary = json.loads(Path('reports/online_learning_audit/feature_timing_summary.json').read_text())
    frame = pd.read_csv('reports/online_learning_audit/feature_timing_evidence.csv')
    assert summary['rows_checked'] == 2580 and summary['feature_count'] == 117
    assert summary['all_feature_dates_match_prior_canonical_observation']
    assert summary['all_h1_target_dates_match_next_canonical_observation']
    assert summary['all_missing_flags_match_raw_feature_cells']
    assert summary['present_checked_timestamp_columns'] == []
    assert frame.feature_id.tolist() == list(b.feature_names)
    assert frame.known_at_status.eq('SOURCE_CLOCK_UNVERIFIED').all()
    for horizon in (1, 5, 20):
        chosen = frame[f'selected_h{horizon}']
        assert chosen.sum() == 30
        assert frame.loc[chosen, f'evaluation_last_row_imputed_count_h{horizon}'].sum() == summary['selected_imputation_by_horizon'][str(horizon)]['last_row_imputed_cells']


def test_residual_future_and_immature_label_checks_cover_all_paths():
    from quant.models.gold_permutation_feature_run import ALL_MODELS

    evidence = pd.read_csv('reports/online_learning_audit/residual_causality_validation.csv')
    assert len(evidence) == 120
    assert set(evidence.model) == set(ALL_MODELS)
    assert evidence.groupby('model').horizon.nunique().eq(3).all()
    assert evidence.status.eq('PASS').all()
    assert evidence.max_future_prefix_difference.max() < 1e-14
    assert evidence.max_immature_prefix_difference.max() < 1e-14
    assert evidence.max_before_maturity_difference.max() < 1e-14
    assert (evidence.matured_positive_control_difference > 1e-14).all()
