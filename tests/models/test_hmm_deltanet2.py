import numpy as np
import torch

from quant.models.gold_hmm import HMMReturnForecaster
from quant.models.hmm_deltanet2 import HMMDeltaNet2, filtered_regime_paths


def test_filtered_probabilities_use_prefixes_only():
    rng = np.random.default_rng(23)
    train = rng.normal(size=(30, 4, 2))
    hmm = HMMReturnForecaster(n_states=2, n_iter=4).fit(train, train[:, -1, 0])
    windows = rng.normal(size=(3, 5, 2))
    paths = filtered_regime_paths(hmm, windows)
    np.testing.assert_allclose(paths.sum(axis=-1), 1.)
    np.testing.assert_allclose(paths[:, -1], hmm.state_probabilities(windows), atol=1e-10)
    np.testing.assert_allclose(paths[:, 2], hmm.state_probabilities(windows[:, :3]), atol=1e-10)
    changed = windows.copy(); changed[:, 3:] += 50
    np.testing.assert_allclose(paths[:, :3], filtered_regime_paths(hmm, changed)[:, :3])


def test_neural_model_is_causal_and_receives_gradients():
    torch.manual_seed(4)
    model = HMMDeltaNet2(input_dim=3, n_states=2, hidden_dim=8, key_dim=4, value_dim=4)
    x = torch.randn(2, 6, 3, requires_grad=True)
    p = torch.softmax(torch.randn(2, 6, 2), dim=-1)
    out, state = model(x, p)
    first, mid = model(x[:, :3], p[:, :3])
    second, final = model(x[:, 3:], p[:, 3:], mid)
    torch.testing.assert_close(out, torch.cat((first, second), dim=1))
    torch.testing.assert_close(state[0], final[0])
    changed_x = x.detach().clone(); changed_x[:, 3:] += 9
    changed_p = p.clone(); changed_p[:, 3:] = changed_p[:, 3:].flip(-1)
    torch.testing.assert_close(out[:, :3], model(changed_x, changed_p)[0][:, :3])
    out.square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert all(param.grad is not None and torch.isfinite(param.grad).all() for param in model.parameters())
