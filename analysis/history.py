"""Recount finite scalar ambiguities at high precision and keep compact numeric inputs."""
from pathlib import Path
import numpy as np
from mpmath import mp
from collections import Counter
folder=Path(__file__).resolve().parent
mp.dps=100
a,b,eps=map(mp.mpf,('.9','.999','1e-8'))
p,q=1-a,1-b
cone=(p*p/q)*sum((a*a/b)**k for k in range(8))
e,f,h=[eps*mp.sqrt(1-b**i) for i in (9,10,11)]
def classify(row):
    m,v,g1,g2,g3=map(lambda z:mp.mpf(float(z)),row)
    if m*m>cone*v:return 'infeasible'
    M,V=a*m+p*g1,b*v+q*g1*g1
    N,W=a*M+p*g2,b*V+q*g2*g2
    if not M and not N:return 'silent' if not g3 else 'revealed'
    x=mp.sqrt(V)
    r,s=M/(x+e),N/(mp.sqrt(W)+f)
    if s==0 or g2==0:return 'unique'
    # Solve the quadratic directly, reject the false sign and reverse both buffers.
    c=a*r*e+p*g2-s*f
    A=(a*r)**2-b*s*s
    B=2*a*r*c
    C=c*c-q*g2*g2*s*s
    if not A:return 'unique'
    discr=B*B-4*A*C
    assert discr>=-mp.mpf('1e-90')
    roots=[(-B+i*mp.sqrt(max(discr,0)))/(2*A) for i in (1,-1)]
    y=max(roots,key=lambda z:abs(z-x))
    if y<0 or abs(y-x)<mp.mpf('1e-70'):return 'unique'
    other=r*(y+e)
    m2,v2=(other-p*g1)/a,(y*y-q*g1*g1)/b
    if v2<0 or m2*m2>cone*v2:return 'unique'
    altN,altW=a*other+p*g2,b*y*y+q*g2*g2
    if not mp.almosteq(altN/(mp.sqrt(altW)+f),s,abs_eps=mp.mpf('1e-70')):return 'unique'
    nxt=lambda n,w:(a*n+p*g3)/(mp.sqrt(b*w+q*g3*g3)+h)
    assert abs(nxt(N,W)-nxt(altN,altW))>mp.mpf('1e-70')
    return 'two'
if __name__=='__main__':
    assert classify([0,0,0,0,0])=='silent' and classify([0,0,0,0,1])=='revealed'
    z=np.load(folder/'history.npz')
    assert z['samples'].shape==(12,8192,5)
    np.testing.assert_allclose(z['disagreement'].sum(0)*[12,36],[32,92])
    counts=Counter(map(classify,z['samples'].reshape(-1,5)))
    print('Disagreements 32/144 and 92/432. Scalar test',counts)
    assert (counts['two'],counts['silent'],counts['revealed'],counts['infeasible'])==(253,36074,11,2)
