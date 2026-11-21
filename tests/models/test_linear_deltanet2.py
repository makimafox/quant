import pytest
import torch

from quant.models.linear_deltanet2 import LinearDeltaNet2


def test_branches_train_and_checkpoint_restores():
    torch.manual_seed(42)
    model = LinearDeltaNet2(input_dim=3, lookback=4, hidden_dim=8, key_dim=4, value_dim=4)
    x = torch.randn(2, 4, 3, requires_grad=True)
    result = model(x)
    assert result.shape == (2,)
    result.square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    restored = LinearDeltaNet2(input_dim=3, lookback=4, hidden_dim=8, key_dim=4, value_dim=4)
    restored.load_state_dict(model.state_dict())
    torch.testing.assert_close(model(x), restored(x))


def test_rejects_incompatible_windows():
    model = LinearDeltaNet2(input_dim=3, lookback=4)
    with pytest.raises(ValueError, match='lookback'):
        model(torch.ones(2, 3, 3))
