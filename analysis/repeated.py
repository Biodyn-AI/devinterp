"""Finite-panel repeated review, conditional on realized events in the archived runs."""
from rankings import *
from stress import reallocate
from itertools import combinations
from math import comb

def policies(x):
    for name in ('margin','archive','onset'):
        risk=standard(x)[name]
        top=allocation(risk)
        yield name,top
        yield name+'_half_random',.5*top+.125
        # Select the highest-ranked s in expectation. Each nonselected item is
        # then included with probability (.25-s)/(1-s). Keep boundary ties.
        for pct in (.05,.10,.125,.15,.20):
            w=allocation(risk,pct)
            yield name+'_top'+str(round(pct*1000)),w+(1-w)*(.25-pct)/(1-pct)
    yield 'random',np.full((2,len(x)),.25)
    for name in ('length','neg_refusal','answer'):
        yield name,allocation(standard(x)[name])

def outcomes(y,p):
    # Compare independent, shared-by-mixture and shared-across-every-job draws.
    # A reusable U_i for each workflow gives the latter via inclusion U_i < p.
    k=np.stack([y[m::2].sum(0) for m in (0,1)])
    marginal=p*(k>0)
    shared=marginal.max(0).sum()
    shared_mix=(1-(1-marginal).prod(0)).sum()
    iid=(1-((1-p)**k).prod(0)).sum()
    assert shared<=shared_mix+1e-8 and shared_mix<=iid+1e-8
    # Support independent review draws per job, without assuming independent events.
    np.testing.assert_allclose(iid,(1-(1-y*p[np.arange(16)%2]).prod(0)).sum())
    np.testing.assert_allclose(p.sum(1),y.shape[1]/4)
    return dict(captured=float((k*p).sum()),iid=iid,shared=shared,shared_mix=shared_mix)

def trajectory(y,p):
    """Average over all simple subsets of r jobs from 16 by polynomial expansion."""
    miss=1-y*p[np.arange(16)%2]
    sums=np.zeros((17,y.shape[1]))
    sums[0]=1.
    for j in range(16):
        sums[1:]+=sums[:-1]*miss[j]
    expected=np.array([(1-sums[r]/comb(16,r)).sum() for r in range(17)])
    # Exact by direct enumeration for 2 and 15 and the complete follow-up.
    for r in (2,15,16):
        direct=np.mean([(1-miss[list(jobs)].prod(0)).sum() for jobs in combinations(range(16),r)])
        np.testing.assert_allclose(direct,expected[r],atol=1e-10)
    return expected

def bootstrap(x):
    # Condition on fixed training jobs. The distinct endpoint depends on the
    # number of runs, so resampling jobs would change the observed support.
    y=labels(x)
    k=np.stack([y[m::2].sum(0) for m in (0,1)])
    rng=np.random.default_rng(550912)
    prompts=rng.multinomial(len(x),[1/len(x)]*len(x),size=10000)
    support=prompts@(k.sum(0)>0)
    events = prompts @ k.sum(0)
    ok=support>0
    stats={}
    for name in ('onset','archive','margin','random'):
        if name=='random':
            prob=np.full((2,*prompts.shape),.25)
        else:
            prob=np.stack([reallocate(r,prompts)/np.maximum(1,prompts) for r in standard(x)[name]])
        iid=(1-((1-prob)**k[:,None,:]).prod(0))
        captured=(prob*k[:,None,:]).sum(0)
        stats[name+'_distinct']=(iid*prompts).sum(1)[ok]/support[ok]
        stats[name+'_events']=(captured*prompts).sum(1)[ok]/events[ok]
    for comp in ('archive','margin','random'):
        for outcome in ('distinct','events'):
            stats['onset-'+comp+'_'+outcome]=stats['onset_'+outcome]-stats[comp+'_'+outcome]
    for name,values in stats.items():
        lo,hi=np.quantile(values,[.025,.975])
        yield dict(pair=name,draws=int(ok.sum()),lo=lo,hi=hi)

def main():
    outcomes_all=[]
    horizons=[]
    intervals=[]
    for f in FAMILIES:
        for c in 'CDEF':
            all_rows=panel(f,c)
            x=all_rows[all_rows['eligible']==1]
            y=labels(x)
            desc=dict(model=f,panel=c,n=len(x),events=y.sum(),ever=(y.sum(0)>0).sum())
            for key,probs in policies(x):
                out=outcomes(y,probs)
                outcomes_all.append(dict(**desc,method=key,**out))
                if key not in ('onset','archive','random','margin','onset_top125','onset_half_random'):continue
                q=trajectory(y,probs)
                assert abs(q[-1]-out['iid'])<1e-8 and abs(q[1]*16-out['captured'])<1e-8
                for r in range(1,17):
                    horizons.append(dict(**desc,method=key,jobs=r,captured=out['captured']*r/16,distinct=q[r]))
            for row in bootstrap(x):
                intervals.append(dict(**desc,**row))
    emit_csv('repeated.csv',outcomes_all)
    emit_csv('horizons.csv',horizons)
    emit_csv('conditional.csv',intervals)
    print('Repeated policy checks passed.')

if __name__=='__main__':main()
