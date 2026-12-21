"""Exploratory paired-future and order diagnostics. Never opens private state."""
from itertools import product
from math import factorial,prod,log
import numpy as np
from scipy.optimize import brentq
from scipy.special import rel_entr
from forecast import dates,METHODS,ranks
from grade import stats,signs,grid

def contrast_energy(y):
    return y.var(-1)

def gain(y,p):
    return contrast_energy(y)-contrast_energy(y-p)

def bound(y,bits):
    # Enumerate ordered compositions. A boundary is either present or absent.
    q=y.shape[1]
    a=np.sort(y-y.mean(1,keepdims=True),axis=1).mean(0)
    best=0.
    for separators in product((False,True),repeat=q-1):
        blocks=np.split(a,np.flatnonzero(separators)+1)
        size=factorial(q)//prod(factorial(len(v)) for v in blocks)
        if size<=2**bits:
            best=max(best,sum(len(v)*v.mean()**2 for v in blocks)/q)
    return float(best)

def references(y):
    a,b=(y-y.mean(-1,keepdims=True)).transpose(1,0,2)
    return (a*b).mean(),bound(y.mean(1),2),bound(y.mean(1),5)

def first_three(x):
    def hit(z):
        count=0
        for i,v in enumerate(z):
            count=count+1 if v>=.85 else 0
            if count==3:return 32+4*i
        return 172
    return np.array([hit(z) for z in x.T])

def fine(x):
    # Interpolate onset just before the first of three successes; keep the confirmation lag.
    t=first_three(x).astype(float)
    for k,j in enumerate(((t-40)/4).astype(int)):
        if j>0 and t[k]<172:
            t[k]-=4*(x[j,k]-.85)/(x[j,k]-x[j-1,k])
    return t

def ceiling(c,n=75):
    return (1+np.sqrt(max(0,(n-1)*(n*c-1))))/n

def collision_interval(success,total,alpha=.05):
    # Independent Bernoulli pairs may have different probabilities, even at fixed starts.
    t=success/total
    def objective(p):
        return total*(rel_entr(t,p)+rel_entr(1-t,1-p))-log(2/alpha)
    return (brentq(objective,0,t) if success else 0.,
            brentq(objective,t,1) if success<total else 1.)

def mode(y,rank,targets):
    ordered=np.take_along_axis(y,rank.argsort(1),axis=1)
    _,idx,count=np.unique(signs(ordered),axis=0,return_index=True,return_counts=True)
    return ordered[idx[count.argmax()]][targets]

def collisions(label,y,n=75):
    same=(signs(y[:,0])==signs(y[:,1])).all(-1)
    c=same.mean()
    lo,hi=collision_interval(same.sum(),len(y))
    print(label,'collisions',same.sum(),len(y),'C, sqrt, sharper',np.round([c,c**.5,ceiling(c,n)],5),
          'C interval',np.round([lo,hi],5),'oracle upper',round(ceiling(hi,n),5))

def compare(label,y,p):
    same=(signs(y)==signs(p[:,None]))
    print(label,'full',same.all(-1).sum(),'pairs',round(same.mean(),4))

def recovered(loss,prior,floor):
    # Ratio of expected improvements, not an expectation of ratios.
    values=np.stack([prior-loss,prior-floor],axis=1)
    idx=np.random.default_rng(9073217).integers(len(prior),size=(10000,len(prior)))
    a,b=values[idx].mean(1).T
    return np.round([values[:,0].sum()/values[:,1].sum(),*np.quantile(a/b,[.025,.975])],4)

def run():
    donor=np.load('donors.npz')
    labels=dates(donor['curves'])[:,0]
    rx=ranks(donor['logs']/100,3218)
    z=np.concatenate([np.load(f'logs-{j}.npz')['logs'] for j in (2,3)])/100
    rz=ranks(z,7992)
    frozen=np.load('frozen.npz')
    print('donor template',np.take_along_axis(labels,rx.argsort(1),axis=1).mean(0))
    print('donor penalties',frozen['penalties'])
    for tag,g,idx in [('main',2,slice(0,128)),('shift',3,slice(128,None))]:
        print(tag)
        p=frozen['point'][idx]
        curves=np.load(f'out-{g}.npz')['curves']
        y=dates(curves)[:,:,0]
        acc=curves[:,:,:,0]
        np.testing.assert_array_equal(y,[[first_three(x) for x in arms] for arms in acc])
        interp=np.array([[fine(x) for x in arms] for arms in acc])
        print('tied true vectors', (signs(y)==0).any(-1).sum(),'tied interp',(signs(interp)==0).any(-1).sum())
        print('five-bit ties in measured losses',(signs(z[idx,-1])==0).any(-1).sum())
        collisions('original',y)
        collisions('interpolated',interp)
        repeat=(signs(y[:,0])==signs(y[:,1])).mean(-1)
        print('pair collision',repeat.mean(),'point upper',ceiling(repeat.mean(),3))
        print('number of distinct target orders',len(np.unique(signs(y).reshape(-1,6),axis=0)))
        j=METHODS.index('latest')
        compare('nearest grid',y,grid(p[:,j]))
        compare('unrounded prediction',y,p[:,j])
        compare('interpolated',interp,p[:,j])
        compare('rank alone',y,rz[idx])
        identity=np.broadcast_to(np.arange(4),rx.shape)
        fixed=mode(labels,identity,np.zeros_like(rz[idx])+np.arange(4))
        compare('donor modal order',y,fixed)
        compare('rank-conditioned donor mode',y,mode(labels,rx,rz[idx]))
        print('MSE signal, 2/5-bit pair ceilings',np.round(references(y),5))
        metrics=np.load(f'by-start-{tag}.npz')
        k=METHODS.index('prior')
        for method in ('best2','rank5','latest','relative','pooled_tree'):
            j=METHODS.index(method)
            print(method,'gain on contrasts',np.round(stats(gain(y,p[:,j,None]).mean(1)),3))
            for metric,ref in [('mse','floor'),('contrast','contrast_floor')]:
                print(metric,'fraction recovered',recovered(metrics[metric][:,j],metrics[metric][:,k],metrics[ref]))
        print('strictly improved starts',
              np.sum(metrics['mse'][:,k]>metrics['mse'][:,METHODS.index('latest')]))
        print('cut best accuracy',acc[:,:,0].max(),'drop after primary attainment',
              (dates(curves)[:,:,2]>y).sum())

if __name__=='__main__':run()
