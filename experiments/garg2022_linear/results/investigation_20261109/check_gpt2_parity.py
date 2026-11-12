"""Compare the independent decoder with installed Hugging Face GPT-2."""
import argparse
import json
from pathlib import Path
import sys
import torch

p=argparse.ArgumentParser()
p.add_argument('--repo', required=True)
p.add_argument('--output', required=True)
a=p.parse_args()
sys.path.insert(0,a.repo)
from icl.model import InContextTransformer
from transformers import GPT2Config, GPT2Model
import transformers

torch.set_num_threads(2)
torch.manual_seed(824)
ours=InContextTransformer(20,41,'tiny').double()
cfg=GPT2Config(vocab_size=1,n_positions=82,n_embd=64,n_layer=3,n_head=2,
              resid_pdrop=0,embd_pdrop=0,attn_pdrop=0,use_cache=False,
              activation_function='gelu_new',layer_norm_epsilon=1e-5)
cfg._attn_implementation='eager'
ref=GPT2Model(cfg).double()
with torch.no_grad():
    ref.wpe.weight.copy_(ours.positions.weight)
    ref.ln_f.load_state_dict(ours.norm.state_dict())
    for b,h in zip(ours.blocks,ref.h):
        h.ln_1.load_state_dict(b.norm1.state_dict())
        h.ln_2.load_state_dict(b.norm2.state_dict())
        for source,target in ((b.qkv,h.attn.c_attn),(b.attention_out,h.attn.c_proj),
                              (b.up,h.mlp.c_fc),(b.down,h.mlp.c_proj)):
            target.weight.copy_(source.weight.T)
            target.bias.copy_(source.bias)

x=torch.randn(3,41,20,dtype=torch.float64,requires_grad=True)
y=torch.randn(3,41,dtype=torch.float64,requires_grad=True)
pred=ours(x,y)
dx,dy=torch.autograd.grad(pred.square().sum(),(x,y))
xr=x.detach().clone().requires_grad_()
yr=y.detach().clone().requires_grad_()
labels=torch.cat((yr.unsqueeze(-1),torch.zeros_like(xr[...,1:])),dim=-1)
tokens=torch.stack((xr,labels),dim=2).reshape(3,82,20)
h=ref(inputs_embeds=ours.read_in(tokens)).last_hidden_state
pr=ours.read_out(h)[:,::2,0]
dxr,dyr=torch.autograd.grad(pr.square().sum(),(xr,yr))
result={'transformers_version':transformers.__version__,
        'forward_max_abs_difference':(pred-pr).abs().max().item(),
        'input_gradient_max_abs_difference':(dx-dxr).abs().max().item(),
        'label_gradient_max_abs_difference':(dy-dyr).abs().max().item(),
        'scope':'Tiny dimensions, identical weights, CPU float64, eager GPT-2 versus PyTorch SDPA; no pretrained weights.'}
for key in ('forward_max_abs_difference','input_gradient_max_abs_difference','label_gradient_max_abs_difference'):
    assert result[key]<1e-8, result
Path(a.output).write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
