import numpy as np
import optuna
import pytest
import torch

from quant.models.gold_optuna_early import CLASSICAL, HMM_NEURAL, MODELS, EarlyStopper, make_neural, neural_fit


def test_early_stopping_patience_resets_after_improvement():
    stop = EarlyStopper(patience=2)
    assert not stop.observe(1., 1)
    assert not stop.observe(1.1, 2)
    assert not stop.observe(.9, 3)
    assert stop.best_epoch == 3
    assert not stop.observe(.95, 4)
    assert stop.observe(.96, 5)
    assert stop.best == .9


def test_all_neural_model_names_accept_canonical_input():
    x=torch.randn(1,8,117)
    probs=torch.full((1,8,2), .5)
    params={'hidden_dim':16,'learning_rate':.0003,'rff_features':64,'bandwidth':1.}
    for name in MODELS:
        if name in CLASSICAL: continue
        model=make_neural(name,params)
        out=model(x,probs) if name in HMM_NEURAL else model(x)
        out=out[0][:,-1] if isinstance(out,tuple) else out
        assert out.shape==(1,)
        assert torch.isfinite(out).all()


def test_optuna_receives_intermediate_values_and_can_prune():
    rng=np.random.default_rng(42)
    train=(np.arange(6),rng.normal(size=(6,8,117)),rng.normal(size=6))
    val=(np.arange(10,14),rng.normal(size=(4,8,117)),rng.normal(size=4))
    study=optuna.create_study(pruner=optuna.pruners.ThresholdPruner(upper=0.0))
    trial=study.ask()
    with pytest.raises(optuna.TrialPruned):
        neural_fit('delta_rule',{'hidden_dim':16,'learning_rate':.0003},1,train,val,{},
                   epochs=3,patience=2,trial=trial,device='cpu')
    assert trial.user_attrs['epochs_completed']==1
    assert len(trial.user_attrs['validation_rmse_history'])==1


def test_neural_training_stops_and_restores_best_epoch(monkeypatch):
    import quant.models.gold_optuna_early as runner

    class ConstantModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bias=torch.nn.Parameter(torch.zeros(()))
        def forward(self,x):
            return self.bias.expand(x.shape[0],x.shape[1]), None

    monkeypatch.setattr(runner,'make_neural',lambda _name,_params:ConstantModel())
    tx=np.zeros((4,8,117));ty=np.zeros(4)
    vx=np.zeros((3,8,117));vy=np.ones(3)
    model,scale,epoch,history=runner.neural_fit(
        'delta_rule',{'hidden_dim':16,'learning_rate':.0003},1,
        (np.arange(4),tx,ty),(np.arange(10,13),vx,vy),{},
        epochs=10,patience=1,trial=None,device='cpu')
    assert epoch==1 and len(history)==2 and scale==1.
    assert model.bias.item()==0.
