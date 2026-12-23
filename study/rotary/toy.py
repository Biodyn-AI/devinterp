"""One-CPU validation of post-step identification on a trainable rotary decoder."""
import csv
import numpy as np
from scipy.optimize import least_squares
import torch
from torch.nn.functional import gelu, cross_entropy
from torch.func import jacrev, grad

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
L,D,G,Q,H,M,V = 3,24,2,2,6,3,32
P = L*G*M
TRAIN = torch.arange(12).reshape(3,4)
HOLD = torch.tensor([[26,27,28],[29,30,31]])
PROMPTS = torch.tensor([[13,16+i,14] for i in range(3)]+[[13,15,16+i] for i in range(3)])
SINGLE = torch.tensor([[14]])
FREQ = torch.tensor([1.,.1,.01])


def draw(seed):
    rng = torch.Generator().manual_seed(seed)
    def gaussian(*shape):
        return torch.randn(*shape,generator=rng)
    weights = dict(embedding=.15*gaussian(V,D),
                   query=gaussian(L,G,Q,D,H)/np.sqrt(D),
                   key=gaussian(L,G,D,H)/np.sqrt(D),
                   value=gaussian(L,G,D,H)/np.sqrt(D),
                   output=gaussian(L,G*Q*H,D)/np.sqrt(G*Q*H),
                   up=gaussian(L,D,48)/np.sqrt(D),
                   down=gaussian(L,48,D)/np.sqrt(48),
                   gains=torch.ones(L*2+1,D))
    return weights,torch.rand(P,generator=rng)*.9-.45,gaussian(37)


def rms(x,gain):
    return gain*x*torch.rsqrt(x.square().mean(-1,True)+1.e-5)


def rotate(x,c,s):
    a,b=x[...,::2],x[...,1::2]
    # Position -j gives the relative angle (i-j) in q_i dot k_j.
    return torch.stack((a*c+b*s,b*c-a*s),-1).flatten(-2)


def forward(w,ids):
    seq=ids.shape[1]
    theta=torch.arange(seq)[:,None]*FREQ
    c,s=theta.cos(),theta.sin()
    mask=torch.arange(seq)[:,None]<torch.arange(seq)[None,:]
    x=w['embedding'][ids]
    for i in range(L):
        a=rms(x,w['gains'][2*i])
        q=rotate(torch.einsum('btd,gqdh->bgqth',a,w['query'][i]),c,s)
        k=rotate(torch.einsum('btd,gdh->bgth',a,w['key'][i]),c,s)
        v=torch.einsum('btd,gdh->bgth',a,w['value'][i])
        scores=(q@k.unsqueeze(2).transpose(-1,-2))/np.sqrt(H)
        attn=scores.masked_fill(mask,-torch.inf).softmax(-1)
        heads=(attn@v.unsqueeze(2)).permute(0,3,1,2,4).flatten(2)
        x=x+heads@w['output'][i]
        x=x+gelu(rms(x,w['gains'][2*i+1])@w['up'][i])@w['down'][i]
    return rms(x,w['gains'][-1])@w['embedding'].T


def read(w):
    y=forward(w,PROMPTS)[:,-1,:]
    singleton=forward(w,SINGLE)[0,-1]
    return torch.cat(((y[:,19:25]-y[:,13:14]).flatten(),
                      (singleton[25]-2*singleton[14]+singleton[13]).reshape(1)))


def loss(w):
    return cross_entropy(forward(w,TRAIN).reshape(-1,V),(TRAIN+1).flatten())


grad_loss=grad(loss)


def expand(coeff):
    return coeff.reshape(L,G,1,M).repeat_interleave(2,-1)


def transform(ref,z):
    root=expand((z/2).exp())
    return dict(ref,query=ref['query']*root.unsqueeze(2),key=ref['key']/root)


def clip(norm,tau):
    return 1. if tau is None else (tau/norm).clamp(max=1.)


def train_step(w,eta,tau,double=False):
    gradients=grad_loss(w)
    mu=clip(sum(v.square().sum() for v in gradients.values()).sqrt(),tau)
    return {key:v-eta*mu*(2. if double and key=='query' else 1.)*gradients[key] for key,v in w.items()}


def perturbed(ref,direction,coeff):
    changes={k:v*coeff[-1] for k,v in direction.items() if k not in ('query','key')}
    changes['query']=direction['query']*expand(coeff[:P]).unsqueeze(2)
    changes['key']=direction['key']*expand(coeff[P:2*P])
    return {k:v-changes[k] for k,v in ref.items()}


def leading(ref,direction):
    return jacrev(lambda coeff:read(perturbed(ref,direction,coeff)))(torch.zeros(2*P+1))


def multiplier(direction,z,tau):
    s=expand(z.exp())
    norm2=sum(v.square().sum() for k,v in direction.items() if k not in ('query','key'))
    norm2=norm2+(direction['query'].square()/s.unsqueeze(2)).sum()+(direction['key'].square()*s).sum()
    return clip(norm2.sqrt(),tau)


def after(ref,direction,z,eta,tau):
    coeff=torch.cat(((-z).exp(),z.exp(),torch.ones(1)))
    return read(perturbed(ref,direction,coeff*eta*multiplier(direction,z,tau)))


def heldout(w):
    y=forward(w,HOLD)[:,-1]
    return y[:,1:]-y[:,:1]


def continued(ref,z,eta,tau):
    w=train_step(transform(ref,z),eta,tau)
    for _ in range(3):
        w=train_step(w,eta,tau,True)
    return heldout(w)


def fit(ref,direction,observation,eta,tau):
    size=36 if tau is None else 37
    def objective(x):
        return ((after(ref,direction,x,eta,tau)-observation)/eta)[:size]
    jac=jacrev(objective)
    fitted=least_squares(lambda x:objective(torch.from_numpy(x)).numpy(),np.zeros(P),
                         jac=lambda x:jac(torch.from_numpy(x)).numpy(),bounds=(-.6,.6),
                         max_nfev=60,ftol=1.e-12,gtol=1.e-12,xtol=1.e-12)
    return torch.from_numpy(fitted.x),fitted


def records(seed):
    ref,z,noise=draw(seed)
    direction=grad_loss(ref)
    true=transform(ref,z)
    initial=heldout(true)
    matrix=leading(ref,direction)
    for tau in [None,1.]:
        op=matrix[:36,:36] if tau is None else matrix
        sv=torch.linalg.svdvals(op)
        rank=int((sv>sv[0]*1.e-12).sum())
        for eta in [.005,.02]:
            observation=read(train_step(true,eta,tau))
            mismatch=float((observation-after(ref,direction,z,eta,tau)).abs().max())
            assert mismatch<1.e-10
            target=continued(ref,z,eta,tau)
            denom=torch.linalg.norm(target-initial)
            prior=float(torch.linalg.norm(continued(ref,torch.zeros_like(z),eta,tau)-target)/denom)
            for sd in [0.,1.e-7]:
                estimate,run=fit(ref,direction,observation+noise*sd,eta,tau)
                error=float(torch.linalg.norm(continued(ref,estimate,eta,tau)-target)/denom)
                yield dict(seed=seed,clipped=int(tau is not None),eta=eta,sd=sd,rank=rank,
                           ratio=float(sv[-1]/sv[0]),mu=float(multiplier(direction,z,tau)),
                           mismatch=mismatch,status=run.status,nfev=run.nfev,
                           rmse=float((estimate-z).square().mean().sqrt()),
                           forecast=error,prior=prior)


if __name__=='__main__':
    with open('toy.csv','x') as out:
        writer=None
        for seed in range(836410,836426):
            for row in records(seed):
                if writer is None:
                    writer=csv.DictWriter(out,fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
            out.flush()
            print(seed,'done',flush=True)
