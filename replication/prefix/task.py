"""Balanced address retrieval. The encoder has no query-specific subnets or adapters."""
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(1)

@lru_cache(maxsize=1)
def pools():
    strings=torch.cartesian_prod(*[torch.arange(16)]*4)
    indices=np.random.default_rng(8156743).permutation(len(strings))
    return [(x[:12288],x[12288:]) for x in strings[indices].chunk(4)]

def batch(table,rng,per_query,code=None):
    strings=table[rng.choice(len(table),per_query*4,replace=False)]
    q=torch.arange(4).repeat(per_query)
    y=strings[torch.arange(len(q)),q]
    return torch.cat([strings,(q+16)[:,None]],dim=1),y if code is None else code[q,y]

class Layer(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.norm=nn.LayerNorm(width)
        self.qkv=nn.Linear(width,3*width,bias=False)
        self.out=nn.Linear(width,width,bias=False)
        self.ff=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,2*width),nn.GELU(),
                              nn.Linear(2*width,width))

    def forward(self,x):
        n,t,d=x.shape
        q,k,v=self.qkv(self.norm(x)).view(n,t,3,2,d//2).permute(2,0,3,1,4)
        context=F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(n,t,d)
        h=x+self.out(context)
        return h+self.ff(h)

class Encoder(nn.Module):
    def __init__(self,width,depth):
        super().__init__()
        self.token=nn.Embedding(20,width)
        self.position=nn.Parameter(torch.randn(5,width)*.65)
        self.layers=nn.Sequential(*[Layer(width) for _ in range(depth)])
        self.readout=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,16))

    def forward(self,x):
        return self.readout(self.layers(self.token(x)+self.position)[:,-1])

def make(seed,width,lr=.009,depth=2):
    torch.manual_seed(seed)
    net=Encoder(width,depth)
    return net,torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.01,foreach=False)

def step(net,opt,panel):
    x,y=panel
    opt.zero_grad(set_to_none=True)
    loss=F.cross_entropy(net(x),y,reduction='none')
    loss.mean().backward()
    opt.step()
    return loss.detach().reshape(-1,4).mean(0).numpy()

@torch.no_grad()
def forward_tasks(net,panel):
    x,y=panel
    z=net(x)
    hit=(z.argmax(-1)==y).float()
    correct=z.softmax(-1)[torch.arange(len(y)),y]
    return torch.stack([hit,correct]).view(2,-1,4).mean(1).numpy()

def record(losses,key):
    # Only the noisy, rounded task means may reach the observer.
    series=np.asarray(losses).reshape(-1,4,4).mean(1)
    noise=np.random.default_rng(key).normal(0,.02,series.shape)
    return np.clip(series+noise,0,20).round(2)

def continue_run(state,tables,key,updates,code=None):
    net,opt=state
    train,test=tables
    future=np.random.default_rng(key)
    panel=batch(test,np.random.default_rng(key+1),64,code)
    values=[forward_tasks(net,panel)]
    for i in range(1,updates+1):
        step(net,opt,batch(train,future,12,code))
        if i%4==0:
            values.append(forward_tasks(net,panel))
    return np.stack(values)
