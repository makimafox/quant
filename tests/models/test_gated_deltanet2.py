import torch

from quant.models.gated_deltanet2 import GatedDeltaNet2


def test_causal_chunks_and_gradients():
    torch.manual_seed(42)
    model = GatedDeltaNet2(3, hidden_dim=8, key_dim=4, value_dim=5, conv_size=3)
    x = torch.randn(2, 7, 3, requires_grad=True)
    output, state = model(x)
    first, state1 = model(x[:, :4])
    second, state2 = model(x[:, 4:], state1)
    torch.testing.assert_close(output, torch.cat((first, second), dim=1))
    torch.testing.assert_close(state[0], state2[0])
    changed = x.detach().clone()
    changed[:, 4:] += 5
    torch.testing.assert_close(output[:, :4], model(changed)[0][:, :4])
    output.square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_reproducible_initialization_and_shape():
    torch.manual_seed(9)
    one = GatedDeltaNet2(2, 6, 3, 4)
    torch.manual_seed(9)
    two = GatedDeltaNet2(2, 6, 3, 4)
    data = torch.randn(3, 8, 2)
    a, state = one(data)
    b, _ = two(data)
    assert a.shape == (3, 8)
    assert state[0].shape == (3, 3, 4)
    torch.testing.assert_close(a, b)


def test_sequence_windows_respect_partition_and_horizon():
    from quant.models.neural_delta_experiment import sequence_rows
    available = torch.tensor([True] * 20).numpy()
    available[7] = False
    rows = sequence_rows(available, 5, 16, 3, 2, purge_end=True)
    assert rows.tolist() == [10, 11, 12, 13]
    assert all(row - 2 >= 5 and row + 2 < 16 for row in rows)


def test_single_step_state_matches_paper_equation():
    import torch.nn.functional as F
    torch.manual_seed(10)
    model = GatedDeltaNet2(3, hidden_dim=5, key_dim=3, value_dim=4, conv_size=1)
    x = torch.randn(2, 1, 3)
    memory = torch.randn(2, 3, 4)
    history = (torch.zeros(2, 0, 3), torch.zeros(2, 0, 3), torch.zeros(2, 0, 4))
    _, (actual, _) = model(x, (memory, history))
    h = model.input_proj(x)[:, 0]
    k = F.normalize(F.silu(model.k_conv(model.k_proj(h).unsqueeze(-1)).squeeze(-1)), dim=-1, eps=1e-6)
    v = F.silu(model.v_conv(model.v_proj(h).unsqueeze(-1)).squeeze(-1))
    erase = model.erase(h).sigmoid()
    write = model.write(h).sigmoid()
    decay = torch.exp(-model.log_decay_rate.exp() * F.softplus(model.forget(h) + model.decay_bias))
    decayed = decay.unsqueeze(-1) * memory
    old = torch.einsum('bkv,bk->bv', decayed, erase * k)
    expected = decayed + k.unsqueeze(-1) * (write * v - old).unsqueeze(-2)
    torch.testing.assert_close(actual, expected)
