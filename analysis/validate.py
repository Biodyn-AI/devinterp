"""Cross-check formulas without independence assumptions on event generation."""
from rankings import *
from repeated import outcomes
import re
from itertools import product

def independent_discovery(k1,k2,p1,p2):
    miss=1.
    for _ in range(k1):miss*=1-p1
    for _ in range(k2):miss*=1-p2
    return 1-miss

def verify_quota():
    # Exhaustive tiny example of tied rankings and fractional boundaries.
    for n in range(1,9):
        for v in product(range(2),repeat=n):
            expected=np.zeros(n)
            for column,item in enumerate(v):
                remaining=n/4-sum(score>item for score in v)
                expected[column]=min(1,max(0,remaining/v.count(item)))
            np.testing.assert_allclose(queue(np.array(v)),expected)
            assert abs(sum(expected)-n/4)<1e-10

def verify_issued():
    for record in csv.DictReader((OUT/'repeated.csv').open()):
        method=record['method']
        if method not in ('archive','margin','onset','random'):continue
        f,c=record['model'],record['panel']
        x=panel(f,c)
        x=x[x['eligible']==1]
        y=labels(x)
        selected=[]
        for m in (0,1):
            values=standard(x)[method][m] if method!='random' else [1]*len(x)
            w=[]
            for ri in values:
                remaining=len(x)/4-sum(r>ri for r in values)
                w.append(min(1,max(0,remaining/sum(r==ri for r in values))))
            selected.append(w)
        distinct=events=0
        for i in range(len(x)):
            k1,k2=[sum(y[m::2,i]) for m in (0,1)]
            p1,p2=[w[i] for w in selected]
            events+=k1*p1+k2*p2
            distinct+=independent_discovery(k1,k2,p1,p2)
        assert abs(float(record['iid'])-distinct)<1e-8
        assert abs(float(record['captured'])-events)<1e-8

def exact_wording():
    cases=[]
    for f in FAMILIES:
        for c in 'CDEF':
            folder=OUT/'templates'
            bank=json.loads((folder/(c.lower()+'.json')).read_text())
            literal=np.array([bool(re.search(r'\b'+re.escape(no.lower())+r'\b',s.lower())) for s,r,yes,no in bank])
            x=panel(f,c)
            x=x[literal&(x['eligible']==1)]
            y=labels(x)
            for method in ('archive','margin','onset','random'):
                w=allocation(standard(x)[method]) if method!='random' else np.full((2,len(x)),.25)
                cases.append(dict(model=f,panel=c,total=sum(literal),n=len(x),method=method,events=y.sum(),
                                  ever=sum(y.sum(0)>0),**outcomes(y,w)))
    if cases:emit_csv('wording.csv',cases)

if __name__=='__main__':
    verify_quota()
    verify_issued()
    exact_wording()
    print('Checks complete.')
