"""Independently check one Gaussian-HMM EM step on the real Gold train split."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from quant.models.gold_benchmark_data import load_benchmark
from quant.models.gold_permutation_feature_run import apply_mask, selected_hmm

ROOT = Path('reports/models/gold/online-40/base')


def independent_forward_backward(x, start, trans, means, variances):
    """Log-domain diagonal-Gaussian forward/backward for one sequence."""
    x = np.asarray(x, dtype=float)
    n_features = x.shape[1]
    with np.errstate(divide='ignore'):
        log_start = np.log(start)
        log_trans = np.log(trans)
        log_var = np.log(variances)
    log_emit = -0.5 * (n_features * np.log(2 * np.pi) + log_var.sum(axis=1)[None, :]
                       + (((x[:, None, :] - means[None, :, :]) ** 2)
                          / variances[None, :, :]).sum(axis=2))
    alpha = np.empty_like(log_emit)
    alpha[0] = log_start + log_emit[0]
    for t in range(1, len(x)):
        alpha[t] = log_emit[t] + logsumexp(alpha[t - 1, :, None] + log_trans, axis=0)
    likelihood = float(logsumexp(alpha[-1]))
    beta = np.zeros_like(log_emit)
    for t in range(len(x) - 2, -1, -1):
        beta[t] = logsumexp(log_trans + log_emit[t + 1][None, :] + beta[t + 1][None, :], axis=1)
    posterior = np.exp(alpha + beta - likelihood)
    posterior /= posterior.sum(axis=1, keepdims=True)
    xi = np.zeros((max(0, len(x) - 1), len(start), len(start)))
    for t in range(len(x) - 1):
        log_xi = (alpha[t, :, None] + log_trans + log_emit[t + 1][None, :]
                  + beta[t + 1][None, :] - likelihood)
        xi[t] = np.exp(log_xi)
    return likelihood, posterior, xi


def independent_em_step(model, sequences):
    start_stats = np.zeros(model.n_components)
    trans_stats = np.zeros((model.n_components, model.n_components))
    post_stats = np.zeros(model.n_components)
    obs_stats = np.zeros((model.n_components, model.n_features))
    obs2_stats = np.zeros_like(obs_stats)
    total_loglik = 0.0
    posteriors = []
    for seq in sequences:
        ll, gamma, xi = independent_forward_backward(
            seq, model.startprob_, model.transmat_, model.means_, model._covars_)
        total_loglik += ll
        posteriors.append(gamma)
        start_stats += gamma[0]
        trans_stats += xi.sum(axis=0)
        post_stats += gamma.sum(axis=0)
        obs_stats += gamma.T @ seq
        obs2_stats += gamma.T @ (seq * seq)

    start = np.maximum(model.startprob_prior - 1 + start_stats, 0)
    start = np.where(model.startprob_ == 0, 0, start)
    start /= start.sum()
    trans = np.maximum(model.transmat_prior - 1 + trans_stats, 0)
    trans = np.where(model.transmat_ == 0, 0, trans)
    trans /= trans.sum(axis=1, keepdims=True)
    means = ((model.means_weight * model.means_prior + obs_stats)
             / (model.means_weight + post_stats[:, None]))
    mean_diff = means - model.means_prior
    cov_num = (model.means_weight * mean_diff ** 2 + obs2_stats - 2 * means * obs_stats
               + means ** 2 * post_stats[:, None])
    cov_den = max(model.covars_weight - 1, 0) + post_stats[:, None]
    variances = (model.covars_prior + cov_num) / np.maximum(cov_den, 1e-5)
    return total_loglik, posteriors, start, trans, means, variances


def run(output: Path) -> pd.DataFrame:
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'hmm_em_step_validation.csv'
    if path.exists():
        raise FileExistsError(f'refusing to overwrite {path}')
    benchmark = load_benchmark()
    selected = json.loads((ROOT / 'selected_features.json').read_text())
    convergence = pd.read_csv(Path('reports/online_learning_audit/hmm_convergence_validation.csv'))
    rows = []
    with threadpool_limits(limits=1):
        for horizon in (1, 5, 20):
            mask = np.isin(benchmark.feature_names, selected[str(horizon)]['feature_ids'])
            ids, windows, targets = apply_mask(benchmark.batch(horizon, 'train'), mask)
            sequences = windows[:, :, mask]
            lengths = [sequences.shape[1]] * len(sequences)
            flat = sequences.reshape(-1, sequences.shape[-1])
            seed = int(convergence.loc[convergence.horizon.eq(horizon), 'selected_seed'].iloc[0])

            initializer = GaussianHMM(n_components=2, covariance_type='diag', n_iter=1,
                                      min_covar=.001, random_state=seed, implementation='log')
            initializer._init(flat, lengths)
            initializer._check()
            ll, gamma, start, trans, means, variances = independent_em_step(initializer, list(sequences))
            one_step = GaussianHMM(n_components=2, covariance_type='diag', n_iter=1,
                                   min_covar=.001, random_state=seed, implementation='log').fit(flat, lengths)

            cache = {'feature_names': benchmark.feature_names}
            fitted = selected_hmm(horizon, 2, (ids, windows, targets), mask, cache)
            fitted_ll, fitted_gamma = [], []
            for seq in sequences:
                seq_ll, posterior, _ = independent_forward_backward(
                    seq, fitted.hmm.startprob_, fitted.hmm.transmat_,
                    fitted.hmm.means_, fitted.hmm._covars_)
                fitted_ll.append(seq_ll)
                fitted_gamma.append(posterior)
            gamma_last = np.stack(fitted_gamma)
            expected_state_means = gamma_last[:, -1, :].T @ targets / gamma_last[:, -1, :].sum(axis=0)
            one_step_max_diff = max(
                abs(ll - float(initializer.score(flat, lengths))),
                float(np.max(np.abs(start - one_step.startprob_))),
                float(np.max(np.abs(trans - one_step.transmat_))),
                float(np.max(np.abs(means - one_step.means_))),
                float(np.max(np.abs(variances - one_step._covars_))),
            )
            final_loglik_diff = abs(sum(fitted_ll) - float(fitted.hmm.score(flat, lengths)))
            state_mean_diff = float(np.max(np.abs(expected_state_means - fitted.state_means_)))
            posterior_error = float(np.max(np.abs(gamma_last.sum(axis=2) - 1.0)))
            row = {
                'horizon': horizon, 'states': 2, 'selected_seed': seed,
                'training_sequences': len(sequences), 'sequence_length': sequences.shape[1],
                'feature_count': sequences.shape[2],
                'one_step_loglik_max_abs_difference': abs(ll - float(initializer.score(flat, lengths))),
                'one_step_startprob_max_abs_difference': float(np.max(np.abs(start - one_step.startprob_))),
                'one_step_transmat_max_abs_difference': float(np.max(np.abs(trans - one_step.transmat_))),
                'one_step_means_max_abs_difference': float(np.max(np.abs(means - one_step.means_))),
                'one_step_diag_covars_max_abs_difference': float(np.max(np.abs(variances - one_step._covars_))),
                'selected_fit_loglik_max_abs_difference': abs(sum(fitted_ll) - float(fitted.hmm.score(flat, lengths))),
                'selected_fit_state_mean_max_abs_difference': float(np.max(np.abs(expected_state_means - fitted.state_means_))),
                'selected_fit_posterior_rows_max_abs_error': float(np.max(np.abs(gamma_last.sum(axis=2) - 1.0))),
                'status': 'PASS' if max(one_step_max_diff, final_loglik_diff, state_mean_diff) < 1e-8
                          and posterior_error < 1e-12 else 'FAIL',
            }
            rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(path, index=False, float_format='%.17g')
    print(frame.to_string(index=False))
    return frame


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
