"""Exploratory two-state HMM versus the saved Gold one-step forecast run."""
from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from quant.models.unified_research_pipeline import (
    BOUNDARY, _canonical_inputs, _inner_partition, _outer_folds,
)
from quant.models.target_research import construct_gold_targets_sparse

DATASET = Path('data/processed/gold-model-dataset-all-features-timeline')
REFERENCE = Path('reports/figures/gold_unified_ml_research/2026-11-19_17-32-03')
FEATURES = ['gold_log_return_1', 'gold_realized_volatility_20']


def filtered_probabilities(model: GaussianHMM, observations: np.ndarray) -> np.ndarray:
    """Filter forward only; never use future observations to infer a state."""
    emissions = model._compute_log_likelihood(observations)
    with np.errstate(divide='ignore'):
        transition = np.log(model.transmat_)
        state = np.log(model.startprob_)
    result = np.empty_like(emissions)
    for i, emission in enumerate(emissions):
        if i:
            state = logsumexp(state[:, None] + transition, axis=0)
        state = state + emission
        state -= logsumexp(state)
        result[i] = np.exp(state)
    return result


def main() -> None:
    x, timeline, _, _, close, _ = _canonical_inputs(DATASET)
    target = construct_gold_targets_sparse(close, (1,))['raw_log_return_h1'].to_numpy(float)
    eligible = np.flatnonzero((np.arange(len(x)) + 1 < BOUNDARY) & x.notna().any(axis=1).to_numpy() & np.isfinite(target))
    rows, forecasts, records = [], [], []
    for fold, outer_train, test in _outer_folds(eligible, horizon=1):
        fit, tune, _ = _inner_partition(outer_train, horizon=1)
        imputer = SimpleImputer(strategy='median')
        scaler = StandardScaler()
        fitted = scaler.fit_transform(imputer.fit_transform(x.iloc[fit][FEATURES]))
        observations = scaler.transform(imputer.transform(x.iloc[:test[-1] + 1][FEATURES]))
        model = GaussianHMM(n_components=2, covariance_type='diag', n_iter=200, random_state=1729, tol=1e-4, min_covar=1e-3).fit(fitted)
        probabilities = filtered_probabilities(model, observations)
        # Soft state membership predicts the next return, fitted solely on inner-fit labels.
        mapping = Ridge(alpha=1.0).fit(probabilities[fit], target[fit])
        pred = mapping.predict(probabilities[test])
        rows.append({'fold': fold, 'n': len(test), 'rmse': float(np.sqrt(np.mean((pred-target[test])**2))), 'mae': float(np.mean(np.abs(pred-target[test]))), 'converged': bool(model.monitor_.converged), 'iterations': int(model.monitor_.iter)})
        forecasts.extend({'fold':fold, 'canonical_timeline_index':int(i), 'date':str(timeline.observation_date.iloc[i]), 'actual':float(target[i]), 'predicted':float(v)} for i,v in zip(test,pred,strict=True))
        records.append({'fold':fold, 'fit_rows':len(fit), 'tuning_rows_unused':len(tune), 'state_means_standardized':model.means_.tolist(), 'transition_matrix':model.transmat_.tolist(), 'mapping_intercept':float(mapping.intercept_), 'mapping_coefficients':mapping.coef_.tolist(), 'log_likelihood_history':list(model.monitor_.history)})
    stamp=datetime.now(UTC).strftime('%Y-%m-%d_%H-%M-%S')
    out=Path('reports/figures') / (stamp+'_hmm_exploratory')
    out.mkdir(parents=True,exist_ok=False)
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
    pd.DataFrame(forecasts).to_csv(out/'predictions.csv',index=False)
    reference=pd.read_csv(REFERENCE/'forecast_metrics.csv')
    reference=reference[(reference.target_formulation=='raw_return') & (reference.calibration=='uncalibrated')]
    comparison=reference.groupby('model')[['rmse','mae']].mean()
    comparison.loc['hmm_two_state'] = pd.DataFrame(rows)[['rmse','mae']].mean()
    comparison.sort_values('rmse').to_csv(out/'comparison.csv')
    def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
    manifest={'status':'EXPLORATORY_NOT_INDEPENDENTLY_VALIDATED','dataset_manifest_sha256':sha(DATASET/'manifest.json'),'reference_manifest_sha256':sha(REFERENCE/'manifest.json'),'script_sha256':sha(Path(__file__)),'features':FEATURES,'horizon':1,'states':2,'random_seed':1729,'hmm_fit':'inner fit observations only','state_inference':'forward filtered, including observed rows between fit and forecast','forecast_mapping':'Ridge alpha=1 fit on filtered state probabilities and inner fit labels','no_hyperparameter_tuning':True,'folds':records,'files':{n:sha(out/n) for n in ['metrics.csv','predictions.csv','comparison.csv']}}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
    print('output:',out)
    print(comparison.sort_values('rmse').to_string())
    print(pd.DataFrame(rows).to_string(index=False))

if __name__ == '__main__':
    main()
