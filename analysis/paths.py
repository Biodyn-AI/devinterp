"""Independent replay scoring, from saved logits. Uses no reference gradient."""
import numpy as np
from pathlib import Path
import csv
root=Path(__file__).resolve().parent
z=np.load(root/'paths.npz')
methods=['pair32','chord','one32','second','shuffle','hold']
gold=np.arange(32)%4
idx=[(i,j) for i in range(32) for j in range(i+1,32) if gold[i]!=gold[j]]
def paired(x):
    return np.array([x[:,i,i%4]-x[:,i,j%4] < x[:,j,i%4]-x[:,j,j%4] for i,j in idx]).T
def count(y):
    return (np.diff(y,axis=0)!=0).sum(axis=0)>=2
rows=[]
for k in range(8):
    x=z[f'{k}_truth']
    a=x.argmax(2); rep=count(a)
    cx=paired(x); rc=count(cx)
    margin=np.diff(np.sort(x,2)[:,:,-2:],axis=2)[:,:,0]
    assert (margin>0).all()
    for name in methods:
        scores=z[f'{k}_{name}'] if name!='hold' else np.broadcast_to(x[:1],x.shape)
        assert np.isfinite(scores).all() and (scores[0]==x[0]).all()
        b=scores.argmax(2); match=(a==b).all(0)
        if name=='pair32':
            assert np.all((a!=b).sum(0)<=1) and np.all(margin[a!=b]<.052)
            for v,w in zip(a.T,b.T):
                run=lambda v:v[np.r_[True,np.diff(v)!=0]]
                np.testing.assert_array_equal(run(v),run(w))
        good=(margin>=.1).all(0)&rep
        rows.append(dict(panel=k,model='GPT-2' if k in [0,3,5,6] else 'SmolLM2',task='News' if k%2==0 else 'DBpedia',method=name,paths=match.sum(),end=(a[-1]==b[-1]).sum(),repeated=rep.sum(),exact=(rep&match).sum(),crossed=rc.sum(),cross_hits=(rc&(paired(scores)==cx).all(0)).sum(),wrong=(a!=b).sum(),strict=good.sum(),returns=(rep&(a[-1]==a[0])).sum(),correct0=(a[0]==gold).sum(),correct80=(a[-1]==gold).sum(),**{'stride'+str(step):(a[::step]==b[::step]).all(0).sum() for step in (2,4,8,16,40,80)}))
with (root/'paths.csv').open('w',newline='') as f:
    out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
for name in methods:
    print(name,{key:sum(r[key] for r in rows if r['method']==name) for key in list(rows[0])[4:]})
hits=np.array([[r['exact'] for r in rows if r['method']==method] for method in methods])
total=np.array([r['repeated'] for r in rows if r['method']=='pair32'])
assert hits.sum(1).tolist()==[76,20,13,2,0,0]
draw=np.random.default_rng(2934800).integers(0,8,(20000,8))
for s in (hits[0],hits[0]-hits[1]):
    print('interval',np.quantile(s[draw].sum(1)/total[draw].sum(1),[.025,.975]),'leave-one-out',(s.sum()-s)/(total.sum()-total))
