import pytest
import torch
import torch.nn.functional as F

from quant.models.delta_variants import DeltaVariant


@pytest.mark.parametrize('variant', ['delta_rule', 'gdn', 'kda'])
def test_single_step_matches_paper_equation(variant):
    torch.manual_seed(10)
    model=DeltaVariant(3,variant,hidden_dim=5,key_dim=3,value_dim=4,conv_size=1)
    x=torch.randn(2,1,3)
    memory=torch.randn(2,3,4)
    history=(torch.zeros(2,0,3),torch.zeros(2,0,3),torch.zeros(2,0,4))
    _,(actual,_)=model(x,(memory,history))
    h=model.input_proj(x)[:,0]
    key=F.normalize(F.silu(model.k_conv(model.k_proj(h).unsqueeze(-1)).squeeze(-1)),dim=-1,eps=1e-6)
    value=F.silu(model.v_conv(model.v_proj(h).unsqueeze(-1)).squeeze(-1))
    beta=model.beta(h).sigmoid()
    if variant=='delta_rule':
        decayed=memory
    else:
        decay=torch.exp(-model.log_decay_rate.exp()*F.softplus(model.forget(h)+model.decay_bias))
        decayed=memory*decay.unsqueeze(-1)
    read=torch.einsum('bkv,bk->bv',decayed,key)
    expected=decayed+key.unsqueeze(-1)*(beta*(value-read)).unsqueeze(-2)
    torch.testing.assert_close(actual,expected)


@pytest.mark.parametrize('variant', ['delta_rule', 'gdn', 'kda'])
def test_streaming_causality_and_gradient(variant):
    torch.manual_seed(3)
    model=DeltaVariant(3,variant,hidden_dim=6,key_dim=3,value_dim=4,conv_size=3)
    x=torch.randn(2,6,3,requires_grad=True)
    out,state=model(x);first,mid=model(x[:,:3]);second,final=model(x[:,3:],mid)
    torch.testing.assert_close(out,torch.cat((first,second),dim=1))
    torch.testing.assert_close(state[0],final[0])
    changed=x.detach().clone();changed[:,3:]+=7
    torch.testing.assert_close(out[:,:3],model(changed)[0][:,:3])
    out.square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
