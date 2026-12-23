"""A causal transformer trained end to end. Rows are token positions here."""
import csv
from math import ceil, sqrt
from collections import defaultdict
import torch
import torch.nn.functional as F
import numpy as np

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
V,d,heads=23,8,2
norm=torch.linalg.norm


def build(seed):
    torch.manual_seed(seed)
    p={'w':torch.randn(V,d)*.33,'final':torch.ones(d)}
    for j in ('0','1'):
        for name in ('an','fn'):
            p[j+name]=torch.ones(d)
        for name in ('q','k','v','o','gate','up','down'):
            a,b=(d,2*d) if name in ('gate','up') else ((2*d,d) if name=='down' else (d,d))
            p[j+name]=torch.randn(a,b)*(.46/sqrt(a))
    return {k:v.requires_grad_() for k,v in p.items()}


def rinse(x,scale):
    return scale*x*torch.rsqrt((x*x).mean(-1,keepdim=True)+1e-5)


def rotate(x):
    theta=torch.arange(len(x))[:,None,None]*torch.tensor([1.,.01])
    a,b=x[...,::2],x[...,1::2]
    return torch.stack((a*theta.cos()-b*theta.sin(),b*theta.cos()+a*theta.sin()),-1).flatten(-2)


def forward(p,X):
    for j in ('0','1'):
        a=rinse(X,p[j+'an'])
        q,k,v=[(a@p[j+t]).reshape(len(X),heads,d//heads) for t in ('q','k','v')]
        attn=rotate(q).transpose(0,1)@rotate(k).permute(1,2,0)/sqrt(d//heads)
        mask=torch.ones(len(X),len(X),dtype=torch.bool).triu(1)
        z=attn.masked_fill(mask,-torch.inf).softmax(-1)@v.transpose(0,1)
        X=X+z.transpose(0,1).reshape(len(X),d)@p[j+'o']
        a=rinse(X,p[j+'fn'])
        X=X+(F.silu(a@p[j+'gate'])*(a@p[j+'up']))@p[j+'down']
    return rinse(X,p['final'])


def model(p,x,y):
    X=p['w'][x]
    h=forward(p,X)
    prob=(h@p['w'].T).softmax(-1)
    D=(prob-F.one_hot(y,V))/len(y)
    return h,X,prob,D,D@p['w']


def ids(b):
    return torch.arange(b),torch.arange(1,b+1)


def optimizer(p,mode):
    if mode=='sgd':
        return None
    return (3,{k:(.001*torch.randn_like(v),.02+torch.rand_like(v)*.02) for k,v in p.items()})


def apply(p,g,opt,eta):
    with torch.no_grad():
        if opt is None:
            return {k:(v-eta*g[k]).requires_grad_() for k,v in p.items()},None
        t,moments=opt
        accum={}
        state={}
        t+=1
        for k,v in p.items():
            a,b=moments[k]
            a=.9*a+.1*g[k]
            b=.999*b+.001*g[k]**2
            direction=(a/(1-.9**t))/((b/(1-.999**t)).sqrt()+1e-8)
            state[k]=(v*(1-.01*eta)-eta*direction).requires_grad_()
            accum[k]=(a,b)
        return state,(t,accum)


def advance(p,x,D,C,opt,eta):
    X=p['w'][x].detach().requires_grad_()
    h=forward(p,X)
    names=[k for k in p if k!='w']
    B,*gs=torch.autograd.grad(h,[X]+[p[k] for k in names],C.detach())
    grads=dict(zip(names,gs))
    grads['w']=D.detach().T@h.detach() + torch.zeros_like(p['w']).index_add_(0,x,B)
    return apply(p,grads,opt,eta)


def simulate(p,x,y,eta,n):
    rows=[]
    for i in range(n):
        h,X,P,D,C=model(p,x,y)
        with torch.no_grad():
            odds=lambda a: a@(p['w']-p['w'][x[0]]).T
            shifted=odds(forward(p,X[1:2]))
            rows.append(tuple(e.detach() for e in [h,X,P,D,C,odds(h),shifted]))
        if i<n-1:
            grads=torch.autograd.grad(F.cross_entropy(h@p['w'].T,y),list(p.values()))
            p,_=apply(p,dict(zip(p.keys(),grads)),None,eta)
    return rows


def reconstruct(p,records,x,y,eta):
    # Discard the original vocabulary tensor before any computation.
    p={k:v.detach().clone().requires_grad_() for k,v in p.items() if k!='w'}
    p['w']=torch.zeros(V,d,requires_grad=True)
    H=[]
    logits=[]
    for i,(X,P) in enumerate(records):
        K=p['w'].detach()
        h=forward(p,X).detach()
        H.append(h)
        values=P.log()-P[:,x[0],None].log()+h@X[:1].T
        logits.append(values-h@K.T)
        if i==len(records)-1:
            break
        D=(P-F.one_hot(y,V))/len(x)
        scaleB=X-records[i+1][0]-eta*D[:,x].T@h
        jac=torch.autograd.functional.jacobian(lambda arg:forward(p,arg),X,vectorize=True).reshape(X.numel(),-1)
        scaleC=torch.linalg.solve(jac.T,scaleB.flatten()).reshape_as(X)
        # Fill just the known input rows of a temporary vocabulary, then recover K.
        aux=K.clone()
        aux[x]=X
        p['w']=aux.requires_grad_()
        p,_=advance(p,x,D,scaleC/eta,None,eta)
        p['w']=(p['w'].detach()-aux+K).requires_grad_()
    return torch.linalg.lstsq(torch.cat(H),torch.cat(logits),driver='gels').solution.T


def probe(seed,b,eta):
    p=build(seed)
    x,y=ids(b)
    m=ceil(d/b)
    rows=simulate(p,x,y,eta,4*m+1)
    h=torch.cat([v[0] for v in rows[:m]])
    left=torch.cat([F.one_hot(x,V)]+[v[3] for v in rows[:m]],0)
    # Choose a unit vector outside the row observations using full QR.
    u=torch.linalg.qr(left.T,mode='complete')[0][:,-1]
    sub=torch.linalg.qr(h[:-b].T,mode='complete')[0][:,len(h)-b:]
    proj=rows[0][6] # Use the actual shifted hidden vector to orient the perturbation.
    with torch.no_grad():
        z=forward(p,rows[0][1][1:2]).flatten()
        v=sub@(sub.T@z)
        v=v/norm(v)
    clone=dict(p,w=(p['w'].detach()+.05*u[:,None]*v[None,:]).requires_grad_())
    other=simulate(clone,x,y,eta,4*m+1)
    diff=lambda i,c:float(norm(rows[i][c]-other[i][c]))
    result=dict(seed=seed,b=b,m=m,eta=eta,
                smallest=float(torch.linalg.svdvals(h)[-1]),
                common=max(diff(i,c) for i in range(m-1) for c in (1,2)),
                record=diff(m-1,2),next=diff(m,5),twice=diff(2*m,5),
                four=diff(4*m,5),shifted=diff(m,6))
    if eta==2**-6:
        est=reconstruct(p,[(a[1],a[2]) for a in rows[:m]],x,y,eta)
        new=simulate(dict(p,w=est.requires_grad_()),x,y,eta,m+1)
        result['rel_state']=float(norm(est-p['w'].detach())/norm(p['w'].detach()))
        result['rel_next']=float(norm(new[-1][5]-rows[m][5])/norm(rows[m][5]-rows[m-1][5]))
    return result


def main():
    with open('trials.csv','x') as out:
        writer=None
        for b in (2,3,4):
            for seed in range(6912210,6912222):
                for i in range(6,11):
                    row=probe(seed,b,2.**-i)
                    if writer is None:
                        writer=csv.DictWriter(out,fieldnames=row.keys())
                        writer.writeheader()
                    writer.writerow(row)
            print('finished',b,flush=True)


if __name__=='__main__':
    main()
