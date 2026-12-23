"""Known initial optimizer state. Only X, probabilities and C supplied at each reading."""
import csv
from math import comb
import torch
import numpy as np
from demo import build, advance, optimizer, model, forward, probe, apply, V,d,norm


def moments(p,mode):
    if mode=='zero':
        return (0,{k:(torch.zeros_like(v),torch.zeros_like(v)) for k,v in p.items()})
    return optimizer(p,mode)


def schedule():
    for x in ([0,1,2],[1,3,2],[3,0]):
        ids=torch.tensor(x)
        yield ids,ids+1


def decode(backbone,records,initial,eta):
    # W field accumulates only additive offsets. To evaluate forward supply the measured inputs.
    p=dict(backbone,w=torch.zeros(V,d,requires_grad=True))
    opt=initial
    c=1.
    H,Z=[],[]
    for (x,y),(X,P,C) in zip(schedule(),records):
        K=p['w'].detach()
        h=forward(p,X).detach()
        H.append(h)
        values=P.log()-P[:,x[0],None].log()+h@X[:1].T
        Z.append((values-h@K.T)/c)
        D=(P-torch.nn.functional.one_hot(y,V))/len(y)
        aux=K.clone()
        aux[x]=X
        p['w']=aux.requires_grad_()
        p,opt=advance(p,x,D,C,opt,eta)
        decay=(1-.01*eta) if opt is not None else 1.
        c*=decay
        p['w']=(p['w'].detach()+decay*(K-aux)).requires_grad_()
    est=torch.linalg.solve(torch.cat(H),torch.cat(Z)).T
    p['w']=(p['w'].detach()+c*est).requires_grad_()
    return est,p,torch.cat(H)


def path(seed,mode,eta=.01):
    p=build(seed)
    initial=moments(p,mode)
    initial_w=p['w'].detach()
    backbone={k:v for k,v in p.items() if k!='w'}
    opt=initial
    records=[]
    left=[]
    for x,y in schedule():
        h,X,P,D,C=model(p,x,y)
        records.append((X.detach(),P.detach(),C.detach()))
        left.append(D.detach())
        grads=torch.autograd.grad(torch.nn.functional.cross_entropy(h@p['w'].T,y),list(p.values()))
        p,opt=apply(p,dict(zip(p,grads)),opt,eta)
    est,new,H=decode(backbone,records,initial,eta)
    with torch.no_grad():
        query=torch.tensor([2,3,1])
        def logits(q):
            return forward(q,q['w'][query])@q['w'].T
        l=torch.cat(left)[:,4:]
        return dict(seed=seed,mode=mode,rank_h=int(torch.linalg.matrix_rank(H,rtol=1e-10)),
                    rank_d=int(torch.linalg.matrix_rank(l,rtol=1e-10)),
                    state=float(norm(est-initial_w)/norm(initial_w)),
                    body=float(torch.sqrt(sum(norm(p[k]-new[k])**2 for k in backbone)/sum(norm(p[k])**2 for k in backbone))),
                    query=float(norm(logits(p)-logits(new))/norm(logits(p))))


def write(filename,rows):
    with open(filename,'x') as out:
        writer=csv.DictWriter(out,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def report():
    x=np.genfromtxt('small.csv',delimiter=',',names=True).reshape(12,4)
    for col in ['smallest','record','next','twice','four','shifted']:
        y=x[col]
        slopes=np.polyfit(np.log(x[0]['eta']),np.log(y.T),1)[0]
        print(col,'median slope',round(np.median(slopes),4),'step 2^-13 median','%.3e'%np.median(y[:,-1]))
    print('four/next',np.median(x[:,-1]['four']/x[:,-1]['next']),'limiting ratio',comb(16,3)/comb(4,3))
    rows=np.genfromtxt('optimizer.csv',delimiter=',',names=True,dtype=None,encoding='utf-8')
    for mode in ('sgd','warm','zero'):
        s=rows[rows['mode']==mode]
        print(mode,'count',len(s),'min ranks',min(s['rank_h']),min(s['rank_d']))
        for key in ['state','body','query']:
            print(key,'median/max','%.4g %.4g'%(np.median(s[key]),np.max(s[key])))


if __name__=='__main__':
    write('optimizer.csv',[path(seed,mode) for mode in ('sgd','warm','zero') for seed in range(6912260,6912272)])
    write('small.csv',[probe(seed,2,2.**-i) for seed in range(6912240,6912252) for i in range(10,14)])
    report()
