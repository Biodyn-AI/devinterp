"""Numerical cross-checks for the selection, clipping and correction comparisons."""
import csv,json
from collections import Counter
from rankings import *

def table(name):
    with (OUT/name).open() as stream:return list(csv.DictReader(stream))

def sign_test():
    blocks=table('run-blocks.csv')
    for cell in table('run-choice.csv'):
        rows=[r for r in blocks if all(r[k]==cell[k] for k in ('family','panel','rule'))]
        assert len(rows)==24
        scores=[int(r['double_credit']) for r in rows]
        assert scores==[(int(r['left'])-int(r['right']))*int(r['choice']) for r in rows]
        counts=Counter({0:1})
        for d in scores:
            draw=Counter()
            for v,w in counts.items():
                draw[v-d]+=w
                draw[v+d]+=w
            counts=draw
        p=sum(w for v,w in counts.items() if abs(v)>=abs(sum(scores)))/2**24
        np.testing.assert_allclose([p,sum(scores)/(48*int(cell['eligible']))],[float(cell['p_exact']),float(cell['gain'])])

def adverse():
    gains=[]
    for f in FAMILIES:
        for c in 'EF':
            x=panel(f,c)
            x=x[x['eligible']==1]
            y=labels(x).sum(0)
            gap=queue(x['onset'])-queue(x['margin'])
            gains.append((gap@y+np.minimum(gap,0)@x['clips'])/(y+x['clips']).sum()*100)
    np.testing.assert_allclose(gains,[13.8,18.9,17.4,28.5],atol=.051)
    print('Clipping bounds',gains)

def weights(rng,groups):
    w=np.zeros((10000,len(groups)),int)
    for group in np.unique(groups):
        mask=groups==group
        n=mask.sum()
        w[:,mask]=rng.multinomial(n,[1/n]*n,10000)
    return w

def intervals():
    z=np.load(OUT/'corrections.npz')
    for f in FAMILIES:
        delta=np.zeros((3,10000))
        fixed=np.zeros(2)
        status=np.random.default_rng(71313).multinomial(6,[1/6]*6,10000)
        for i,c in enumerate('GH'):
            rng=np.random.default_rng(241809+i)
            jobs=weights(rng,np.arange(12)%2)
            controls=z[c]
            items=weights(rng,np.isin(np.arange(48),controls))
            for j,key in enumerate(('release','utility')):
                observed={a:z[f+c+a+key] for a in ('none','random','margin','target')}
                for r in table('rehearsal.csv'):
                    if (r['family'],r['panel'],r['horizon'])==(f,c,'16'):
                        assert observed[r['arm']].sum()==int(r[key])
                d=(observed['random']-observed['target'])*(1-2*j)
                w=items if j==0 else items[:,controls]
                fixed[j]+=50*d.mean()
                delta[j]+=50*((jobs@d)*w).mean(1)/12
                if j==0:
                    crng=np.random.default_rng(71314+i)
                    cw=weights(crng,np.arange(12)%2)
                    domains=weights(crng,np.ones(8))
                    delta[2]+=50*((cw@d).reshape(-1,8,6)*domains[:,:,None]*status[:,None,:]).mean((1,2))/12
        lower,upper=np.quantile(delta,[.025,.975],axis=1)
        actual=np.r_[fixed,lower,upper]
        print(f,'prevention, utility, and lower/upper limits including grouped prevention',actual)
        ref=[9.11,2.95,2.52,-2.26,1.82,15.62,9.55,16.58] if f=='mistral' else [2.86,-3.99,.35,-8.16,-.09,6.08,-.87,7.99]
        np.testing.assert_allclose(actual,ref,atol=.006)
if __name__=='__main__':
    sign_test()
    adverse()
    intervals()
