"""Read-only checkpoint probes; writes only its own JSON result."""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

parser = argparse.ArgumentParser()
parser.add_argument('--repo', required=True)
parser.add_argument('--checkpoint', required=True)
parser.add_argument('--output', required=True)
args = parser.parse_args()
sys.path.insert(0, args.repo)
from icl.evaluate import restore

torch.set_num_threads(2)
torch.set_float32_matmul_precision('highest')
config, model, step = restore(args.checkpoint, 'cuda')
model.requires_grad_(False)
d = config.dimension
rng = np.random.default_rng(918273)
xs = torch.tensor(rng.standard_normal((1024, 41, d)), dtype=torch.float32, device='cuda')
w = torch.tensor(rng.standard_normal((1024, d)), dtype=torch.float32, device='cuda')
ys = (xs * w[:, None, :]).sum(-1)

def predict(x, y):
    with torch.no_grad():
        return torch.cat([model(x[i:i+32], y[i:i+32]) for i in range(0, len(x), 32)])

def score(pred, target):
    p, y = pred.double().flatten(), target.double().flatten()
    alpha = (p*y).sum() / p.square().sum().clamp_min(1e-30)
    return {'nmse': ((p-y).square().mean()/d).item(),
            'prediction_second_moment': p.square().mean().item(),
            'target_second_moment': y.square().mean().item(),
            'prediction_target_correlation': torch.corrcoef(torch.stack((p,y)))[0,1].item(),
            'optimal_output_rescale': alpha.item(),
            'nmse_after_output_rescale': ((alpha*p-y).square().mean()/d).item()}

out = {'checkpoint': args.checkpoint, 'checkpoint_step': step,
       'time_unix': time.time(), 'prompts': len(xs), 'independent_numpy_seed': 918273}
pred = predict(xs, ys)
out['context_curve'] = {str(k): score(pred[:, k], ys[:, k]) for k in (0,1,5,10,15,20,25,30,35,40)}
out['all_positions_nmse'] = ((pred-ys).square().mean(0)/d).tolist()
out['average_raw_loss'] = (pred-ys).square().mean().item()
out['bayes_expected_average_raw_loss'] = sum(max(d-k,0) for k in range(41))/41
print('CONTEXT_CURVE', json.dumps(out['context_curve']), flush=True)

out['context_ablations'] = {}
for mode in ('zero_labels','shuffle_labels','reverse_pairs','only_first10','only_last10','drop_first20','drop_last20'):
    x, y = xs.clone(), ys.clone()
    if mode == 'zero_labels': y[:, :-1] = 0
    elif mode == 'shuffle_labels': y[:, :-1] = y[:, :-1].roll(1, dims=1)
    elif mode == 'reverse_pairs':
        x[:, :-1] = x[:, :-1].flip(1)
        y[:, :-1] = y[:, :-1].flip(1)
    elif mode == 'only_first10':
        x, y = torch.cat((x[:, :10], x[:, -1:]),1), torch.cat((y[:, :10], y[:, -1:]),1)
    elif mode == 'only_last10':
        x, y = x[:, -11:], y[:, -11:]
    elif mode == 'drop_first20': x,y = x[:,20:],y[:,20:]
    elif mode == 'drop_last20': x,y = torch.cat((x[:,:20],x[:,-1:]),1),torch.cat((y[:,:20],y[:,-1:]),1)
    out['context_ablations'][mode] = score(predict(x,y)[:,-1],ys[:,-1])

out['scale_probes'] = {}
for scale in (0.5, 2.0):
    x = xs.clone()
    x[:,-1] *= scale
    out['scale_probes']['query_x_'+str(scale)] = score(predict(x,ys)[:,-1],ys[:,-1]*scale)
    y = ys*scale
    out['scale_probes']['all_labels_'+str(scale)] = score(predict(xs,y)[:,-1],y[:,-1])

grads, label_grads = [], []
for i in range(0,256,16):
    x = xs[i:i+16].detach().clone().requires_grad_()
    y = ys[i:i+16].detach().clone().requires_grad_()
    dx,dy = torch.autograd.grad(model(x,y)[:,-1].sum(),(x,y))
    grads.append(dx[:,-1].detach())
    label_grads.append(dy.detach())
g,dy = torch.cat(grads),torch.cat(label_grads)
truth = w[:len(g)]
out['query_gradient'] = {
    'cosine_with_true_w': F.cosine_similarity(g,truth).mean().item(),
    'per_dimension_mse': (g-truth).square().mean(0).tolist(),
    'per_dimension_gain': ((g*truth).mean(0)/truth.square().mean(0)).tolist(),
    'per_dimension_gradient_rms': g.square().mean(0).sqrt().tolist(),
    'per_context_label_gradient_rms': dy.square().mean(0).sqrt().tolist(),
    'query_label_gradient_max': dy[:,-1].abs().max().item(),
}
out['parameters'] = {
    'read_in_column_norms': model.read_in.weight.norm(dim=0).tolist(),
    'read_in_bias_norm': model.read_in.bias.norm().item(),
    'position_norms': model.positions.weight.norm(dim=1).tolist(),
    'read_out_weight_norm': model.read_out.weight.norm().item(),
    'read_out_bias': model.read_out.bias.item(),
}
# Full-prompt and truncated-prefix inference must agree.
prefix = predict(xs[:64,:21],ys[:64,:21])
out['prefix_max_difference'] = (prefix-pred[:64,:21]).abs().max().item()
out['main_training_status'] = json.loads((Path(args.repo)/'results/linear_seed0/training/status.json').read_text())
Path(args.output).write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2),flush=True)
