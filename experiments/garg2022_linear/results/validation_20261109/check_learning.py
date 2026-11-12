from pathlib import Path
from icl.config import Config
from icl.train import train
from icl.evaluate import restore
from icl.tasks import sample_prompt
from icl.io import load_checkpoint
import torch
import sys
mode=sys.argv[1]
if mode=='paper_lr':
 c=Config(dimension=5,size='tiny',steps=20000,batch_size=64,curriculum=False,learning_rate=.0001,log_every=1000,save_every=1000)
 milestones=[2000,5000,10000,20000]
 device='cuda'
else:
 c=Config(dimension=1,sparsity=1,size='tiny',steps=1000,batch_size=32,curriculum=False,learning_rate=.001,log_every=500,save_every=500)
 milestones=[1000]
 device='cpu'
root=Path(__file__).resolve().parents[2]/'runs'/('diagnostic_'+mode)
g=torch.Generator(device=device).manual_seed(999)
x,y,_=sample_prompt('linear',1024,c.points,c.dimension,device,g)
for target in milestones:
 path=root/'checkpoint_latest.pt'
 start=load_checkpoint(path)['step'] if path.exists() else 0
 train(c,root,device=device,resume=path.exists(),stop_after=target-start,threads=1 if device=='cpu' else 4)
 _,m,_=restore(path,device)
 with torch.no_grad(): error=((m(x,y)[:,-1]-y[:,-1])**2).mean()/c.dimension
 print('DIAGNOSTIC',mode,target,error.item(),flush=True)
