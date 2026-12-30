"""Finite conditional expectations for count-balanced, blind review schedules."""
from math import comb
from itertools import combinations
from rankings import *

def seen(k,t,n):
    return 1-comb(n-k,t)/comb(n,t)

def test():
    # Exhaustively check combinatorial probability and discrete concavity.
    for n in range(1,10):
        for k in range(n+1):
            values=[]
            for t in range(n+1):
                sets=list(combinations(range(n),t))
                exact=sum(any(j<k for j in block) for block in sets)/len(sets)
                assert abs(seen(k,t,n)-exact)<1e-12
                values.append(exact)
            assert np.all(np.diff(values,2)<1e-12)

def rotation(y,risk,fraction):
    # For illustration, give selected requests exactly 16*fraction visits each.
    # Uniformly randomize order of jobs plus boundary tie breaks.
    n=len(risk)
    share=queue(risk,.25/fraction)
    jobs=int(16*fraction)
    k=y.sum(0).astype(int)
    np.testing.assert_allclose(share.sum()*jobs,4*n)
    return dict(events=(share*fraction*k).sum(),distinct=sum(w*seen(v,jobs,16) for w,v in zip(share,k)),iid=(share*(1-(1-fraction)**k)).sum())

if __name__=='__main__':
    test()
    rows=[]
    for f in FAMILIES:
        for c in 'CDEF':
            x=panel(f,c); x=x[x['eligible']==1]
            for t in [4,5,6,7,8,10,12,16]:
                rows.append(dict(model=f,panel=c,count=t,**rotation(labels(x),x['onset'],t/16)))
    emit_csv('rotation.csv',rows)
    for t in [4,5,6,7,8,10,12,16]:
        print(t, np.round([sum(r[k] for r in rows if r['count']==t and r['panel'] in 'EF') for k in ['events','distinct','iid']],3))
