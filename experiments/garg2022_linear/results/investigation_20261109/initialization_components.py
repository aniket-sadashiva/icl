"""Matched-data short diagnostic; does not alter the reproduction run."""
import argparse, copy, json, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn

p=argparse.ArgumentParser()
p.add_argument('--repo',required=True)
p.add_argument('--output',required=True)
p.add_argument('--steps',type=int,default=4000)
p.add_argument('--variants',nargs='+',default=['original','input_default','input_output_default'],
               choices=['original','input_default','input_output_default','scale_only','bias_only'])
a=p.parse_args()
sys.path.insert(0,a.repo)
from icl.model import InContextTransformer
from icl.tasks import sample_prompt
torch.set_num_threads(2)
torch.set_float32_matmul_precision('highest')
torch.manual_seed(0)
original=InContextTransformer(20,41,'standard')
models={name:copy.deepcopy(original) for name in a.variants}
with torch.random.fork_rng(devices=[]):
    torch.manual_seed(9281)
    inp=nn.Linear(20,256)
    out=nn.Linear(256,1)
for name in ('input_default','input_output_default'):
    if name in models: models[name].read_in.load_state_dict(inp.state_dict())
if 'input_output_default' in models:
    models['input_output_default'].read_out.load_state_dict(out.state_dict())
with torch.no_grad():
    if 'scale_only' in models:
        models['scale_only'].read_in.weight.mul_((1/(3*20))**0.5/0.02)
    if 'bias_only' in models:
        models['bias_only'].read_in.bias.copy_(inp.bias)
models={k:v.cuda() for k,v in models.items()}
optim={k:torch.optim.Adam(v.parameters(),lr=1e-4) for k,v in models.items()}
g=torch.Generator(device='cuda').manual_seed(10000)
rng=np.random.default_rng(57291)
ex=torch.tensor(rng.standard_normal((512,11,20)),dtype=torch.float32,device='cuda')
ex[...,5:]=0
ew=torch.tensor(rng.standard_normal((512,20)),dtype=torch.float32,device='cuda')
ey=(ex*ew[:,None]).sum(-1)
root=Path(a.output);root.mkdir(parents=True,exist_ok=True)
result={'scope':'Fixed d=5, 11 points, standard 12-layer model with 20 input slots; same backbone, data and Adam settings. Only initialization differs. This is a diagnostic, not a paper replication.',
        'steps':a.steps,'variants':a.variants,'model_seed':0,'data_seed':10000,'projection_seed':9281,
        'evaluations':[],'training_windows':[]}
started=time.monotonic()
def evaluate(step):
    row={'step':step,'seconds':time.monotonic()-started,'variants':{}}
    for name,m in models.items():
        with torch.no_grad():
            pp=torch.cat([m(ex[i:i+64],ey[i:i+64]) for i in range(0,len(ex),64)])
        row['variants'][name]={'last_nmse':((pp[:,-1]-ey[:,-1]).square().mean()/5).item(),
                              'all_positions_raw_mse':(pp-ey).square().mean().item()}
    result['evaluations'].append(row)
    (root/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(row),flush=True)
evaluate(0)
losses={name:[] for name in models}
for step in range(1,a.steps+1):
    x,y,_=sample_prompt('linear',64,11,20,'cuda',g,active=5)
    for name,m in models.items():
        optim[name].zero_grad(set_to_none=True)
        loss=(m(x,y)-y).square().mean()
        if not torch.isfinite(loss):raise FloatingPointError(name)
        loss.backward();optim[name].step()
        losses[name].append(loss.detach())
    if step%500==0:
        row={'step':step,'training_loss':{n:torch.stack(v).mean().item() for n,v in losses.items()}}
        result['training_windows'].append(row)
        losses={name:[] for name in models}
        print(json.dumps(row),flush=True)
    if step in (500,1000,2000,a.steps):evaluate(step)
for name,m in models.items():
    torch.save({'model':m.state_dict(),'optimizer':optim[name].state_dict(),'step':a.steps,
                'scope':result['scope'],'variant':name,'data_rng':g.get_state()},root/(name+'.pt'))
result['status']='complete'
(root/'results.json').write_text(json.dumps(result,indent=2)+'\n')
