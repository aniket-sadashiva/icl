"""10k-step input-initialization ablation under the unchanged paper curriculum."""
import argparse, importlib, json, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn

p=argparse.ArgumentParser()
p.add_argument('--repo',required=True)
p.add_argument('--output',required=True)
a=p.parse_args()
sys.path.insert(0,a.repo)
from icl.model import InContextTransformer
from icl.config import Config
from icl.evaluate import restore
training=importlib.import_module('icl.train')
class InputDefaultTransformer(InContextTransformer):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(9281)
            source=nn.Linear(self.read_in.in_features,self.read_in.out_features)
        self.read_in.load_state_dict(source.state_dict())

training.InContextTransformer=InputDefaultTransformer
save=training.save_checkpoint
def tagged_save(path,state):
    state['diagnostic_variant']='Only read_in initialization changed to nn.Linear defaults, seed 9281; paper curriculum unchanged.'
    save(path,state)
training.save_checkpoint=tagged_save
out=Path(a.output)
cfg=Config.read(Path(a.repo)/'configs/linear.json')
out.mkdir(parents=True,exist_ok=True)
(out/'EXPERIMENT.json').write_text(json.dumps({
    'variant':'input_default','projection_seed':9281,'additional_training_updates':10000,
    'reference':'results/linear_seed0/training/checkpoint_step_10000.pt',
    'scope':'Matched original backbone seed, data seed, optimizer and curriculum; input projection initialization only differs. This is not a full-budget reproduction.'},indent=2)+'\n')
training.train(cfg,out,stop_after=10000,threads=2)
del training.InContextTransformer
torch.cuda.empty_cache()
rng=np.random.default_rng(21093)
x=torch.tensor(rng.standard_normal((1024,19,20)),dtype=torch.float32,device='cuda')
x[...,9:]=0
w=torch.tensor(rng.standard_normal((1024,20)),dtype=torch.float32,device='cuda')
y=(x*w[:,None]).sum(-1)
result={'step':10000,'evaluation_active_dimensions':9,'points':19,'prompts':1024,'seed':21093,'variants':{}}
for name,path in [('original',Path(a.repo)/'results/linear_seed0/training/checkpoint_step_10000.pt'),
                  ('input_default',out/'checkpoint_latest.pt')]:
    config,model,step=restore(path,'cuda')
    model.requires_grad_(False)
    with torch.no_grad():
        pp=torch.cat([model(x[i:i+32],y[i:i+32]) for i in range(0,len(x),32)])
    model.eval()
    errors=((pp-y).square().mean(0)/9).tolist()
    dx=x[:128].detach().clone().requires_grad_()
    dy=y[:128].detach().clone().requires_grad_()
    grads=torch.autograd.grad(model(dx,dy)[:,-1].sum(),dy)[0]
    result['variants'][name]={'all_positions_nmse':errors,'last_nmse':errors[-1],
                            'label_gradient_rms':grads.square().mean(0).sqrt().tolist()}
    del model
(out/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
print('COMPARISON',json.dumps(result),flush=True)
