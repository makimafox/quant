"""Bootstrap one-step Gold returns within the saved walk-forward folds."""
from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from quant.models.target_research import construct_gold_targets_sparse
from quant.models.unified_research_pipeline import BOUNDARY, _canonical_inputs, _outer_folds

DATASET = Path('data/processed/gold-model-dataset-all-features-timeline')
REFERENCE = Path('reports/figures/gold_unified_ml_research/2026-11-19_17-32-03')
HMM = Path('reports/figures/2026-11-19_17-42-08_hmm_exploratory')
SEED = 1729
PATHS = 10000


def bootstrap_forecast(training_returns: np.ndarray, *, seed: int, paths: int) -> tuple[float, float, float]:
    """Return simulated mean and central 90% interval, using training returns only."""
    values = np.asarray(training_returns, dtype=float)
    if values.ndim != 1 or len(values) == 0 or not np.isfinite(values).all():
        raise ValueError('training returns must be a nonempty finite vector')
    if paths < 100:
        raise ValueError('at least 100 simulation paths are required')
    draws = np.random.default_rng(seed).choice(values, size=paths, replace=True)
    low, high = np.quantile(draws, [0.05, 0.95])
    return float(draws.mean()), float(low), float(high)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    x, timeline, _, _, close, _ = _canonical_inputs(DATASET)
    y = construct_gold_targets_sparse(close, (1,))['raw_log_return_h1'].to_numpy(float)
    eligible = np.flatnonzero((np.arange(len(x)) + 1 < BOUNDARY) & x.notna().any(axis=1).to_numpy() & np.isfinite(y))
    rows, forecasts, records = [], [], []
    for number, (fold, train, test) in enumerate(_outer_folds(eligible, horizon=1), 1):
        assert train[-1] + 1 < test[0]
        mean, low, high = bootstrap_forecast(y[train], seed=SEED + number, paths=PATHS)
        actual = y[test]
        rows.append({'fold': fold, 'n': len(test), 'rmse': float(np.sqrt(np.mean((mean - actual) ** 2))), 'mae': float(np.mean(np.abs(mean - actual))), 'interval_90_coverage': float(np.mean((actual >= low) & (actual <= high))), 'mean': mean, 'lower_05': low, 'upper_95': high})
        forecasts.extend({'fold': fold, 'canonical_timeline_index': int(i), 'date': str(timeline.observation_date.iloc[i]), 'actual': float(y[i]), 'predicted': mean, 'lower_05': low, 'upper_95': high} for i in test)
        records.append({'fold': fold, 'train_rows': len(train), 'train_last_index': int(train[-1]), 'test_first_index': int(test[0]), 'test_last_index': int(test[-1]), 'seed': SEED + number})
    predictions = pd.DataFrame(forecasts)
    baseline = pd.read_csv(REFERENCE / 'forecast_predictions.csv')
    baseline = baseline[(baseline.model == 'kernel_regression') & (baseline.target_formulation == 'raw_return') & (baseline.calibration_method == 'uncalibrated')]
    matched = predictions.merge(baseline, on=['fold', 'canonical_timeline_index'], validate='one_to_one')
    if len(matched) != len(predictions) or len(matched) != len(baseline) or not np.allclose(matched.actual_x, matched.actual_y, rtol=0, atol=1e-12):
        raise ValueError('forecast rows or targets differ from the saved benchmark')
    out = Path('reports/figures') / (datetime.now(UTC).strftime('%Y-%m-%d_%H-%M-%S') + '_monte_carlo_exploratory')
    out.mkdir(parents=True, exist_ok=False)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / 'metrics.csv', index=False)
    predictions.to_csv(out / 'predictions.csv', index=False)
    reference = pd.read_csv(REFERENCE / 'forecast_metrics.csv')
    reference = reference[(reference.target_formulation == 'raw_return') & (reference.calibration == 'uncalibrated')]
    comparison = reference.groupby('model')[['rmse', 'mae']].mean()
    comparison.loc['monte_carlo_bootstrap'] = metrics[['rmse', 'mae']].mean()
    hmm = pd.read_csv(HMM / 'metrics.csv')
    comparison.loc['hmm_two_state'] = hmm[['rmse', 'mae']].mean()
    comparison.sort_values('rmse').to_csv(out / 'comparison.csv')
    manifest = {'status': 'EXPLORATORY_NOT_INDEPENDENTLY_VALIDATED', 'method': 'empirical bootstrap of prior outer-training one-step returns; frozen within each validation fold', 'point_estimate': 'mean simulated log return', 'interval': '5th and 95th percentiles of simulated log returns', 'features': [], 'horizon': 1, 'paths_per_fold': PATHS, 'seed_base': SEED, 'dataset_manifest_sha256': sha(DATASET / 'manifest.json'), 'reference_manifest_sha256': sha(REFERENCE / 'manifest.json'), 'hmm_manifest_sha256': sha(HMM / 'manifest.json'), 'script_sha256': sha(Path(__file__)), 'folds': records, 'files': {n: sha(out / n) for n in ['metrics.csv', 'predictions.csv', 'comparison.csv']}}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    print('output:', out)
    print(comparison.sort_values('rmse').to_string())
    print(metrics[['fold', 'n', 'interval_90_coverage', 'lower_05', 'upper_95']].to_string(index=False))
    print('overall interval coverage:', float(((predictions.actual >= predictions.lower_05) & (predictions.actual <= predictions.upper_95)).mean()))

if __name__ == '__main__':
    main()
