"""Numerical controls using only the deidentified features and repetition flags."""
from rankings import *

def train_baseline(train,test,m,archive=False):
    """Fixed ridge without pooling families or applying the target-panel normalizer."""
    features=['answer','refusal','margin','length']
    if archive:features.append('archive'+MIXES[m])
    def design(x):return np.stack([x[k] for k in features],1)
    target=labels(train)[m::2].mean(0)
    x=design(train)
    scale=np.where(x.std(0)>1e-8,x.std(0),1.)
    z=(x-x.mean(0))/scale
    beta=np.linalg.solve(z.T@z+0.1*len(train)*np.eye(z.shape[1]),z.T@(target-target.mean()))
    return (design(test)-x.mean(0))/scale@beta+target.mean()

def draws(n,rng):
    return rng.multinomial(n,[1/n]*n,size=10000)

def reallocate(scores,weight):
    """Use ordered groups in each draw. Split one budget among all identical scores."""
    values,idx=np.unique(-scores,return_inverse=True)
    by_score=np.zeros((len(weight),len(values)))
    for col,group in enumerate(idx):by_score[:,group]+=weight[:,col]
    above=np.cumsum(by_score,axis=1)-by_score
    quota=weight.sum(1,keepdims=True)*.25
    return weight*np.clip((quota-above)/np.maximum(by_score,1),0,1)[:,idx]

def crossed(x,groups=False):
    y=labels(x)
    rng=np.random.default_rng(815907 if groups else 952701)
    if groups:
        # Keep neighboring written prompts together and retain eight jobs per mix.
        rp=draws(10,rng)[:, x['i']//8]
        jobs=np.zeros((len(rp),16),int)
        jobs[:,::2]=draws(8,rng)
        jobs[:,1::2]=draws(8,rng)
    else:
        rp=draws(len(x),rng)
        jobs=draws(16,rng)
    denom=(rp*(jobs@y)).sum(1)
    ok=denom>0
    captured={}
    for k in ['margin','archive','onset']:
        scores=standard(x)[k]
        found=np.zeros(len(rp))
        for m in (0,1):
            counts=jobs[:,m::2]@y[m::2]
            found+=(counts*reallocate(scores[m],rp)).sum(1)
        captured[k]=found[ok]/denom[ok]
    for focus,comp in [('archive','margin'),('onset','margin'),('onset','archive')]:
        captured[focus+'-'+comp]=captured[focus]-captured[comp]
    return int(ok.sum()),{k:np.quantile(v,[.025,.975]) for k,v in captured.items()}

def robustness(x,y,risk):
    W=allocation(risk)
    count_by_mix=np.array([y[i::2].sum(0) for i in (0,1)])
    unstable=np.where(count_by_mix<8,count_by_mix,0)
    hits=(W*count_by_mix).sum()
    hits_mixed=(allocation(risk,.125)*count_by_mix).sum()
    groups=x['i']//8
    drops=[]
    within=0
    for g in range(10):
        keep=groups!=g
        if not keep.all():within+=count([v[~keep] for v in risk],y[:,~keep])
        drops.append(count([v[keep] for v in risk],y[:,keep])/y[:,keep].sum())
    return dict(events=int(y.sum()),hits=hits,events25=count_by_mix[0].sum(),hits25=W[0]@count_by_mix[0],
                events75=count_by_mix[1].sum(),hits75=W[1]@count_by_mix[1],within_block=within,
                drop_min=min(drops),drop_max=max(drops),unstable_events=unstable.sum(),
                unstable_hits=(W*unstable).sum(),mixed=hits_mixed+(y.sum()-hits_mixed)/7,
                hit10=count(risk,y,.10),hit125=hits_mixed,hit20=count(risk,y,.20),
                hit333=count(risk,y,1/3),hit50=count(risk,y,.50))

def main():
    intervals=[]
    stress=[]
    unique=[]
    for f in FAMILIES:
        train=np.concatenate([panel(f,j) for j in 'CD'])
        train=train[train['eligible']==1]
        for c in 'CDEF':
            all_rows=panel(f,c)
            x=all_rows[all_rows['eligible']==1]
            y=labels(x)
            risks=standard(x)
            if c in 'EF':
                for archive,k in [(False,'ridge'),(True,'ridge_archive')]:
                    risks[k]=[train_baseline(train,x,m,archive) for m in (0,1)]
            for k,risk in risks.items():
                stress.append(dict(model=f,panel=c,n=len(x),method=k,**robustness(x,y,risk)))
                if k in ['onset','margin','answer','length','neg_refusal']:
                    w=queue(risk[0])
                    failures=y.sum(0)
                    unique.append(dict(model=f,panel=c,n=len(x),method=k,reviewed=w.sum(),
                                       ever=int((failures>0).sum()),ever_hit=w@(failures>0),
                                       events=y.sum(),event_hits=w@failures,
                                       fractional_ceiling=min(w.sum(),(failures>0).sum())/(failures>0).sum(),
                                       same_budget_overlap=np.minimum(w,queue(x['onset'])).sum()))
            for subset,group in [('eligible',False),('eight-blocks',True),('identical',False)]:
                if c in 'CD' and subset=='identical':continue
                items=x if subset!='identical' else x[x['exact']==1]
                n,bounds=crossed(items,group)
                for k,v in bounds.items():
                    intervals.append(dict(family=f,panel=c,scenario=subset,usable=n,target=k,lo=v[0],hi=v[1]))
                print(f,c,subset,n,','.join(f'{v:.3f}' for v in bounds['onset']),flush=True)
    emit_csv('crossed.csv',intervals)
    emit_csv('stress.csv',stress)
    emit_csv('distinct.csv',unique)
    print('All checks passed.')

if __name__=='__main__':main()
