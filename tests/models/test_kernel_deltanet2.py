import torch

from quant.models.kernel_deltanet2 import KernelDeltaNet2


def test_forward_causality_state_and_gradients():
    torch.manual_seed(1)
    model = KernelDeltaNet2(input_dim=3, rff_features=5, hidden_dim=8, key_dim=4, value_dim=4)
    x = torch.randn(2, 6, 3, requires_grad=True)
    output, state = model(x)
    first, previous = model(x[:, :3])
    second, final = model(x[:, 3:], previous)
    torch.testing.assert_close(output, torch.cat((first, second), dim=1))
    torch.testing.assert_close(state[0], final[0])
    modified = x.detach().clone()
    modified[:, 3:] += 5
    torch.testing.assert_close(output[:, :3], model(modified)[0][:, :3])
    output.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.projection.grad is None


def test_fixed_kernel_basis_survives_checkpoint():
    torch.manual_seed(7)
    original = KernelDeltaNet2(input_dim=3, rff_features=5, seed=10)
    restored = KernelDeltaNet2(input_dim=3, rff_features=5, seed=99)
    restored.load_state_dict(original.state_dict())
    torch.testing.assert_close(original.projection, restored.projection)
    torch.testing.assert_close(original.phase, restored.phase)
    data = torch.randn(2, 4, 3)
    torch.testing.assert_close(original(data)[0], restored(data)[0])
