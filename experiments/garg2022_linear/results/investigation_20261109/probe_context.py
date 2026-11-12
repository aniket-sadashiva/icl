"""Probe positional dependence and compare to restricted least-squares fits."""
import argparse, json, math, sys
from pathlib import Path
import numpy as np
import torch

p=argparse.ArgumentParser()
p.add_argument('--repo',required=True)
p.add_argument('--output',required=True)
a=p.parse_args()
sys.path.insert(0,a.repo)
from icl.evaluate import restore
torch.set_num_threads(2)
cfg,model,step=restore(Path(a.repo)/'results/linear_seed0/training/checkpoint_latest.pt','cuda')
model.requires_grad_(False)
rng=np.random.default_rng(48291)
x=torch.tensor(rng.standard_normal((1024,41,20)),dtype=torch.float32,device='cuda')
w=torch.tensor(rng.standard_normal((1024,20)),dtype=torch.float32,device='cuda')
y=(x*w[:,None]).sum(-1)
@torch.no_grad()
def pred(xx,yy):
    return torch.cat([model(xx[i:i+32],yy[i:i+32])[:,-1] for i in range(0,len(xx),32)])
base=pred(x,y)
out={'checkpoint_step':step,'seed':48291,'prompts':len(x),'baseline_nmse':((base-y[:,-1]).square().mean()/20).item()}
out['randomize_label_groups']={}
for lo,hi in ((0,12),(12,40),(0,6),(6,12),(12,20),(20,40)):
    yy=y.clone()
    yy[:,lo:hi]=yy[:,lo:hi].roll(1,dims=0)
    pp=pred(x,yy)
    out['randomize_label_groups'][f'{lo}:{hi}']={'nmse':((pp-y[:,-1]).square().mean()/20).item(),
                                               'prediction_change_nmse':((pp-base).square().mean()/20).item()}
out['repeat_query_at_context_index']={}
for j in (0,5,10,11,12,13,15,20,30,39):
    xx=x.clone();xx[:,-1]=xx[:,j]
    pp=pred(xx,y)
    out['repeat_query_at_context_index'][str(j)]=((pp-y[:,j]).square().mean()/20).item()
out['restricted_least_squares']={}
for count in (10,11,12,13,14,15,20,40):
    xx=x[:,:count].double().cpu(); yy=y[:,:count].double().cpu()
    weight=torch.linalg.lstsq(xx,yy.unsqueeze(-1),driver='gelsd').solution.squeeze(-1).to('cuda').float()
    pp=(weight*x[:,-1]).sum(-1)
    out['restricted_least_squares'][str(count)]={
        'nmse':((pp-y[:,-1]).square().mean()/20).item(),
        'model_vs_fit_nmse':((base-pp).square().mean()/20).item()}
    if count==12:
        e0=torch.zeros(len(xx),1,20,dtype=torch.float64);e0[:,:,0]=1
        augmented=torch.cat((xx,e0),dim=1)
        labels=torch.cat((yy,w[:,:1].double().cpu()),dim=1)
        weight=torch.linalg.lstsq(augmented,labels.unsqueeze(-1),driver='gelsd').solution.squeeze(-1).to('cuda').float()
        pp=(weight*x[:,-1]).sum(-1)
        out['restricted_least_squares']['12_plus_oracle_w0']={
            'nmse':((pp-y[:,-1]).square().mean()/20).item(),
            'model_vs_fit_nmse':((base-pp).square().mean()/20).item()}
out['attention_heads']=[]
with torch.no_grad():
    xx,yy=x[:64],y[:64]
    labels=torch.cat((yy.unsqueeze(-1),torch.zeros_like(xx[...,1:])),dim=-1)
    tokens=torch.stack((xx,labels),dim=2).reshape(64,82,20)
    h=model.read_in(tokens)+model.positions(torch.arange(82,device='cuda'))
    for li,block in enumerate(model.blocks):
        qkv=block.qkv(block.norm1(h)).reshape(64,82,3,8,32)
        q,k,v=qkv.permute(2,0,3,1,4).unbind(0)
        scores=q@k.transpose(-1,-2)/math.sqrt(32)
        scores.masked_fill_(torch.ones(82,82,dtype=torch.bool,device='cuda').triu(1),-torch.inf)
        weights=scores.softmax(-1)
        for head in range(8):
            last=weights[:,head,80].mean(0)
            vals,idx=last.topk(5)
            previous=weights[:,head,torch.arange(1,80,2),torch.arange(0,79,2)].mean().item()
            out['attention_heads'].append({'layer':li,'head':head,
                'last_query_top_tokens':idx.tolist(),'top_weights':vals.tolist(),
                'last_query_mass_first12_labels':last[1:24:2].sum().item(),
                'last_query_mass_later_labels':last[25:80:2].sum().item(),
                'label_to_paired_input_attention':previous})
        h=block(h)
Path(a.output).write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k!='attention_heads'},indent=2),flush=True)
print('TOP_QUERY_LABEL_HEADS',json.dumps(sorted(out['attention_heads'],key=lambda z:z['last_query_mass_first12_labels'],reverse=True)[:12]),flush=True)
