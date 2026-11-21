import hashlib, json, platform
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
p = Path('reports/figures/2026-11-20_gated_deltanet2_gold_pilot')
pred = pd.read_csv(p / 'predictions.csv')
loss = pd.read_csv(p / 'training_loss.csv')
summary = json.loads((p / 'summary.json').read_text())
models = ['zero_return','ridge','online_rls','linear_delta','kernel_delta','neural_deltanet2']
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for metric, ax in zip(['return_rmse', 'return_mae'], axes):
    for model in models:
        ax.plot([1, 5, 20], [summary['results'][str(h)]['models'][model][metric] for h in (1,5,20)], marker='o', label=model)
    ax.set(xlabel='Horizon (observations)', ylabel=metric, xticks=[1, 5, 20])
axes[1].legend(fontsize=7)
fig.tight_layout()
fig.savefig(p / 'forecast_comparison.png', dpi=300)
plt.close(fig)
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for h, ax in zip((1,5,20), axes):
    s = pred[pred.horizon == h]
    ax.scatter(s.actual, s.neural_deltanet2, s=5, alpha=.35)
    ax.set(title=f'h={h}', xlabel='Realized return', ylabel='Neural prediction')
fig.tight_layout()
fig.savefig(p / 'predicted_vs_realized.png', dpi=300)
plt.close(fig)
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for h, ax in zip((1,5,20), axes):
    s = pred[pred.horizon == h]
    ax.hist(s.actual - s.neural_deltanet2, bins=35)
    ax.set(title=f'h={h}', xlabel='Realized minus predicted')
fig.tight_layout()
fig.savefig(p / 'neural_residuals.png', dpi=300)
plt.close(fig)
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for h, ax in zip((1,5,20), axes):
    s = loss[loss.horizon == h]
    ax.plot(s.epoch, s.train_loss, label='training')
    ax.plot(s.epoch, s.validation_loss, label='validation')
    ax.set(title=f'h={h}', xlabel='Epoch', ylabel='Scaled MSE')
axes[0].legend()
fig.tight_layout()
fig.savefig(p / 'training_validation_loss.png', dpi=300)
plt.close(fig)
figures = {'forecast_comparison.png':'RMSE and MAE for six models by horizon.', 'predicted_vs_realized.png':'Neural predictions against realized returns.', 'neural_residuals.png':'Neural residual distribution by horizon.', 'training_validation_loss.png':'Training and validation scaled MSE by epoch.'}
source = ['src/quant/models/neural_delta_experiment.py', 'src/quant/models/gated_deltanet2.py', 'src/quant/models/delta_pipeline.py', 'src/quant/models/unified_research_pipeline.py', 'src/quant/models/ridge.py']
digest = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
manifest = {'status':'EXPLORATORY_UNVERIFIED', 'figure_manifest': {name: {'sha256':digest(p / name), 'interpretation':description} for name, description in figures.items()}, 'source_sha256':{s:digest(s) for s in source}, 'artifacts':{name:digest(p / name) for name in ['predictions.csv','training_loss.csv','summary.json']}, 'environment':{'python':platform.python_version(), 'numpy':np.__version__, 'pandas':pd.__version__, 'torch':torch.__version__}, 'execution':'CPU; seed 1729; 5 epochs', 'independent_audit':'NOT_PERFORMED'}
(p / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
