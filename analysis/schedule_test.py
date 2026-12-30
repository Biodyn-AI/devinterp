"""Small exact checks for balanced rotation. No sampling or model files."""
from itertools import permutations, product, combinations
from math import comb
from fractions import Fraction as F
import numpy as np

def hit(m,k,v):
    return 1-F(comb(m-k,v),comb(m,v))

def bound(m,k,t):
    v=int(t)
    return hit(m,k,v) if v==m else hit(m,k,v)+(t-v)*(hit(m,k,v+1)-hit(m,k,v))

def schedule(counts,m,u,perm):
    out=np.zeros((len(counts),m),int)
    total=u
    for i,t in enumerate(counts):
        for j in range(int(total),int(total+t)):
            out[i,perm[j%m]]=1
        total+=t
    b=sum(counts)/m
    assert min(out.sum(0))>=int(b) and max(out.sum(0))<=-int(-b//1)
    return out

def check():
    # m=4, all binary outcomes in three workflows and fractional requested visits.
    m=4
    rows=np.array(list(product([0,1],repeat=m)))
    for t in [[F(0),F(2),F(4)],[F(1,4),F(3,2),F(11,4)],[F(3,4),F(1,2),F(9,4)],[F(3,2)]*3]:
        schedules=np.array([schedule(t,m,F(i,4),p) for p in permutations(range(m)) for i in range(4)])
        num=len(schedules)
        for i,v in enumerate(t):
            assert (schedules[:,i,:].sum(0)==num*v/m).all()
            hits=schedules[:,i,:]@rows.T
            for j,k in enumerate(rows.sum(1)):
                assert int((hits[:,j]>0).sum())==num*bound(m,int(k),v)
                assert int(hits[:,j].sum())==num*v*int(k)/m
    # Uniformly permuting a fixed outcome row supplies a worst-case upper bound
    # for any fixed inspection set. Check the averaging identity exactly.
    for m in range(1,8):
        for visits in product([0,1],repeat=m):
            for k in range(m+1):
                count=sum(any(visits[j] for j in block) for block in combinations(range(m),k))
                assert F(count,comb(m,k))==hit(m,k,sum(visits))
    print('Rotation loads, row marginals, expected hits and permutation identity verified.')
if __name__=='__main__':check()
