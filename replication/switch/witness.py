"""Independent factor-level experiment for the conditional two-date theorem."""
import numpy as np
from scipy.integrate import quad
import csv

S1=np.diag([1.,2.])
S2=np.array([[2.,1.],[1.,2.]])
I=np.eye(2)
P=np.diag([2.,4.])
cuts=np.array([.40,.64])

def exact_check():
    import sympy as sp
    # Polynomial identities on the entire c interval, with rational functions of h.
    h,d=sp.symbols('h d')
    e=sp.eye(2)
    s1=sp.diag(1,2)
    s2=sp.Matrix([[2,1],[1,2]])
    j=sp.diag(1,1,-1,-1)
    def step(g,a=1):return e.row_join(-a*h*g).col_join((-h*g.T).row_join(e))
    m=step(s1)
    base=sp.diag(2,4,2,4)
    diff=(m.inv()*j*m.inv().T).applyfunc(sp.cancel)
    assert diff[:2,2:]==sp.zeros(2)
    for s in [s1,s2]:
        g=(e+base[:2,2:])*s
        if s==s2:g2=g
        diff=(step(g)*diff*step(g).T).applyfunc(sp.cancel)
        base=step(g)*base*step(g).T
        assert diff[:2,2:]==sp.zeros(2)
    g=(e+base[:2,2:])*s1
    effect=(step(g,1+d)*diff*step(g,1+d).T)[:2,2:]
    predicted=h*d*g+h**3*(g2*g2.T*g-(1+d)*g*g2.T*g2)
    assert (effect-predicted).applyfunc(sp.expand)==sp.zeros(2)
    assert (predicted.subs(d,0)/h**3).subs(h,0)==sp.Matrix([[0,4],[-4,0]])

def update(state,h,a,s):
    A,B=state
    g=(A@B.T+I)@s
    return A-h*a*g@B, B-h*g.T@A

def prefix(c,h):
    block=c*np.linalg.inv(I-h*h*S1@S1)
    Q=np.block([[P+block,np.zeros((2,2))],[np.zeros((2,2)),P-block]])
    Z=np.linalg.cholesky(Q)
    rows=[(Z[:2],Z[2:])]
    for s in (S1,S2):rows.append(update(rows[-1],h,1,s))
    return rows

def read(state,h,d):
    A,B=update(state,h,1+d,S1)
    return A@B.T

def response(rows,h,d):
    g2,g3=[(A@B.T+I)@s for (A,B),s in zip(rows[1:],[S2,S1])]
    return h*d*g3+h**3*(g2@g2.T@g3-(1+d)*g3@g2.T@g2)

def limit(c,a):
    def one(p,y):
        v=(a+1)*p+(1-a)*c
        return quad(lambda x:1./((1-x)*np.sqrt(v*v+4*a*x*x)),0,y,epsabs=1.e-13)[0]
    return np.array([one(p,y) for p,y in zip(P.diagonal(),cuts)])

def dates(state,h,a):
    prev=-(state[0]@state[1].T).diagonal()
    times=np.full(2,np.nan)
    for n in range(round(.5/h)):
        state=update(state,h,a,I)
        value=-(state[0]@state[1].T).diagonal()
        hit=np.isnan(times)&(value>=cuts)
        times[hit]=h*(n+(cuts[hit]-prev[hit])/(value[hit]-prev[hit]))
        if np.isfinite(times).all():break
        prev=value
    return times

def forecast():
    with open('limits.csv','x') as out:
        w=csv.writer(out)
        w.writerow(['a','c','T1','T2'])
        for a in [1,2]:
            for c in np.linspace(-1.,1.,9):w.writerow([a,c,*limit(c,a)])

def run():
    import subprocess
    subprocess.run(['shasum','-a','256','-c','--quiet','lock.sha256'],check=True)
    with open('dates.csv','x') as out,open('norms.csv','x') as norms:
        w=csv.writer(out)
        v=csv.writer(norms)
        w.writerow(['N','a','c','T1','T2'])
        v.writerow(['N','d','predicted','observed','scaled','max_history_difference'])
        for k in [8,10,12,14,16]:
            N=2**k
            h=1./N
            rows=prefix(0.,h)
            left,right=prefix(-1.,h),prefix(1.,h)
            hist=max(np.linalg.norm(A@B.T-C@D.T) for (A,B),(C,D) in zip(left,right))
            for d,exponent in [(0.,3),(h*h,3),(h,2),(1.,1)]:
                obs=np.linalg.norm(read(left[-1],h,d)-read(right[-1],h,d))/2
                pred=np.linalg.norm(response(rows,h,d))
                v.writerow([N,d,pred,obs,obs/h**exponent,hist])
            for a in [1,2]:
                for c in np.linspace(-1.,1.,9):
                    w.writerow([N,a,c,*dates(prefix(c,h)[-1],h,a)])

if __name__=='__main__':
    import sys
    {'forecast':forecast,'run':run}[sys.argv[1]]()
