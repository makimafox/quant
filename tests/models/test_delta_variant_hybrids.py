import pytest
import torch

from quant.models.delta_variant_hybrids import DeltaVariantHybrid


@pytest.mark.parametrize('variant',['delta_rule','gdn','kda'])
@pytest.mark.parametrize('hybrid',['kernel','linear'])
def test_hybrid_shapes_gradients_and_checkpoint(variant,hybrid):
    torch.manual_seed(5)
    model=DeltaVariantHybrid(variant,hybrid,input_dim=3,lookback=4,hidden_dim=8,rff_features=5)
    x=torch.randn(2,4,3,requires_grad=True)
    out=model(x)
    assert out.shape==(2,)
    out.square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    clone=DeltaVariantHybrid(variant,hybrid,input_dim=3,lookback=4,hidden_dim=8,rff_features=5,seed=123)
    clone.load_state_dict(model.state_dict())
    torch.testing.assert_close(model(x),clone(x))
    with pytest.raises(ValueError,match='lookback'):
        model(x[:,:3])
