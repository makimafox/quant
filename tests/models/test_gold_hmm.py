import numpy as np
import pytest

from quant.models.gold_hmm import HMMReturnForecaster
from quant.models import gold_permutation_feature_run as permutation_run
from quant.models.gold_permutation_feature_run import _hmm_fit_converged


@pytest.mark.parametrize(
    ("history", "returned_likelihood", "expected"),
    [
        ([-10.0, -10.5], -10.6, False),
        ([-10.0, -9.995], -10.001, False),
        ([-10.0, -9.995], -9.99, True),
    ],
)
def test_hmm_fit_requires_small_nonnegative_monitor_and_final_likelihood_changes(
    history, returned_likelihood, expected
):
    assert _hmm_fit_converged(history, returned_likelihood, tolerance=0.01) is expected


def test_selected_hmm_uses_regularized_prior_only_after_default_fits_fail(monkeypatch):
    class Monitor:
        tol = 0.01

        def __init__(self, history):
            self.history = history

    class StubHMM:
        def __init__(self, n_states, seed, covars_prior):
            self.n_states = n_states
            self.seed = seed
            self.covars_prior = covars_prior
            self.hmm = type("Estimator", (), {})()

        def fit(self, windows, targets):
            history = [-10.0, -10.5] if self.covars_prior == 0.01 else [-10.0, -9.995]
            self.hmm.monitor_ = Monitor(history)
            self.hmm.tol = 0.01
            return self

    original = StubHMM

    class ScoringStubHMM(original):
        def __init__(self, n_states, seed, covars_prior):
            super().__init__(n_states, seed, covars_prior)
            self.hmm.score = lambda windows, lengths: (
                -10.6 if self.covars_prior == 0.01 else -9.99
            )

    monkeypatch.setattr(permutation_run, "HMMReturnForecaster", ScoringStubHMM)
    train = (np.arange(4), np.ones((4, 8, 2)), np.zeros(4))
    cache = {}

    selected = permutation_run.selected_hmm(5, 2, train, np.array([True, False]), cache)

    assert selected.selected_initialization_seed_ == permutation_run.SEED
    assert selected.selected_covars_prior_ == 0.5
    assert selected.selected_monitor_delta_ == pytest.approx(0.005)
    assert selected.selected_returned_likelihood_delta_ == pytest.approx(0.005)


def test_hmm_forecast_uses_each_window_without_future_samples():
    rng = np.random.default_rng(9)
    train = rng.normal(size=(30, 4, 2))
    targets = .02 * train[:, -1, 0]
    model = HMMReturnForecaster(n_states=2, n_iter=4).fit(train, targets)
    evaluation = rng.normal(size=(3, 4, 2))
    prediction = model.predict(evaluation)
    assert prediction.shape == (3,)
    np.testing.assert_allclose(model.state_probabilities(evaluation).sum(axis=1), 1)
    np.testing.assert_allclose(prediction[:1], model.predict(evaluation[:1]))
    altered = evaluation.copy(); altered[1:] += 100
    np.testing.assert_allclose(prediction[0], model.predict(altered)[0])
    assert np.isfinite(prediction).all()


def test_hmm_rejects_missing_or_misaligned_inputs():
    model = HMMReturnForecaster()
    with pytest.raises(ValueError, match='fitted'):
        model.predict(np.zeros((1, 3, 2)))
    with pytest.raises(ValueError, match='aligned'):
        model.fit(np.zeros((2, 3, 2)), np.zeros(1))
    with pytest.raises(ValueError, match='finite'):
        model.fit(np.full((2, 3, 2), np.nan), np.zeros(2))
