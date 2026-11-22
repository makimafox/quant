"""Summarize the observed online correction/error decomposition by horizon.

This is descriptive analysis of the saved real-data benchmark, not a tuning or
causal experiment. It validates each saved prediction against its decomposition.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from quant.models.gold_permutation_feature_run import ALL_MODELS

ROOT = Path('reports/models/gold/online-40')


def run(output: Path) -> pd.DataFrame:
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'correction_mechanism_by_horizon.csv'
    if path.exists():
        raise FileExistsError(f'refusing to overwrite {path}')
    forecasts = pd.read_csv(ROOT / 'predictions.csv', float_precision='round_trip')
    rows = []
    expected_counts = {1: 509, 5: 505, 20: 490}
    for horizon in (1, 5, 20):
        model_stats = []
        part_h = forecasts.loc[forecasts.horizon == horizon]
        counts = part_h.groupby('model').size()
        if (set(counts.index) != set(ALL_MODELS) or len(part_h) != 40 * expected_counts[horizon]
                or not counts.eq(expected_counts[horizon]).all()
                or part_h.duplicated(['model', 'sample_id']).any()):
            raise ValueError(f'incomplete model/prediction coverage at horizon {horizon}')
        for name, part in part_h.groupby('model', sort=True):
            e = part.actual.to_numpy(float) - part.base_prediction.to_numpy(float)
            c = part.online_correction.to_numpy(float)
            eo = part.actual.to_numpy(float) - part.prediction.to_numpy(float)
            if not np.allclose(eo, e - c, rtol=1e-12, atol=1e-15):
                raise ValueError(f'residual identity failed for {name}, h={horizon}')
            ec2 = float(np.mean(c * c))
            twice_ec = float(2 * np.mean(e * c))
            delta = float(np.mean(eo * eo) - np.mean(e * e))
            if not np.isclose(delta, ec2 - twice_ec, rtol=1e-11, atol=1e-15):
                raise ValueError(f'squared-loss decomposition failed for {name}, h={horizon}')
            corr = float(np.corrcoef(e, c)[0, 1]) if np.std(e) and np.std(c) else float('nan')
            model_stats.append({
                'model': name,
                'base_residual_rms': float(np.sqrt(np.mean(e * e))),
                'correction_rms': float(np.sqrt(ec2)),
                'online_residual_rms': float(np.sqrt(np.mean(eo * eo))),
                'correction_to_base_rms': float(np.sqrt(ec2 / np.mean(e * e))),
                'correction_residual_correlation': corr,
                'mean_correction_squared': ec2,
                'twice_mean_residual_correction': twice_ec,
                'mse_difference': delta,
                'share_observations_improved': float(np.mean(eo * eo < e * e)),
                'n_predictions': len(part),
            })
        frame = pd.DataFrame(model_stats)
        row = {'horizon': horizon, 'n_models': len(frame), 'n_predictions_per_model': int(frame.n_predictions.iloc[0]),
               'models_with_higher_rmse': int((frame.online_residual_rms > frame.base_residual_rms).sum()),
               'models_with_negative_correction_residual_correlation': int((frame.correction_residual_correlation < 0).sum())}
        for col in ('base_residual_rms', 'correction_rms', 'online_residual_rms', 'correction_to_base_rms',
                    'correction_residual_correlation', 'mean_correction_squared',
                    'twice_mean_residual_correction', 'mse_difference', 'share_observations_improved'):
            row[f'median_{col}_across_models'] = float(frame[col].median())
            row[f'mean_{col}_across_models'] = float(frame[col].mean())
        rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(path, index=False, float_format='%.17g')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    print(run(parser.parse_args().output).to_string(index=False))
