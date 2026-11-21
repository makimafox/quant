import pytest
import torch

from quant.models.hmm_delta_variants import HMMDeltaVariant


@pytest.mark.parametrize('variant',['delta_rule','gdn','kda'])
def test_regime_variant_streaming_causality_and_gradients(variant):
    torch.manual_seed(7)
    model=HMMDeltaVariant(variant,input_dim=3,n_states=2,hidden_dim=8,key_dim=4,value_dim=4)
    x=torch.randn(2,6,3,requires_grad=True)
    p=torch.softmax(torch.randn(2,6,2),dim=-1)
    out,state=model(x,p)
    first,mid=model(x[:,:3],p[:,:3]);second,final=model(x[:,3:],p[:,3:],mid)
    torch.testing.assert_close(out,torch.cat((first,second),dim=1))
    torch.testing.assert_close(state[0],final[0])
    changed=x.detach().clone();changed[:,3:]+=5
    changed_p=p.clone();changed_p[:,3:]=changed_p[:,3:].flip(-1)
    torch.testing.assert_close(out[:,:3],model(changed,changed_p)[0][:,:3])
    out.square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert all(param.grad is not None and torch.isfinite(param.grad).all() for param in model.parameters())
    with pytest.raises(ValueError,match='aligned'):
        model(x,p[:,:-1])
