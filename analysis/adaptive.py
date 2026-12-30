"""Simulate sequential review with perfect feedback only on inspected responses."""
from rankings import *

def simulate(x,iterations=10000,seed=109312,schedule='shuffled'):
    n=len(x)
    rng=np.random.default_rng(seed)
    y=labels(x).astype(bool)
    runs=np.arange(iterations)
    base=np.arange(16)
    if schedule=='low_first':base=np.r_[base[::2],base[1::2]]
    if schedule=='high_first':base=np.r_[base[1::2],base[::2]]
    orders=np.broadcast_to(base,(iterations,16))
    if schedule=='shuffled':orders=rng.permuted(orders,axis=1)
    names=['onset','archive','margin','random']
    risks=standard(x)
    ranks={k:np.stack([np.unique(s,return_inverse=True)[1] for s in risks[k]]) for k in names[:-1]}
    ranks['random']=np.zeros((2,n),int)
    policies=[(key,update) for key in names for update in (False,True)]
    seen={p:np.zeros((iterations,n),bool) for p in policies}
    totals={p:np.zeros(iterations,int) for p in policies}
    visits=np.zeros(iterations,int)
    # Coupled tie breakers, job order, and quota rounding across all policies.
    for step in range(16):
        job=orders[:,step]
        draw=int(n//4)+(rng.random(iterations)<(n%4)/4).astype(int)
        visits+=draw
        tie=rng.random((iterations,n))
        grid=np.arange((n+3)//4)
        chosen=grid[None,:]<draw[:,None]
        for policy in policies:
            name,update=policy
            score=ranks[name][job%2]+tie
            if update:score-=seen[policy]*(n+1)
            # Sorting by rank plus an independent continuous offset breaks exact ties.
            uid=np.argsort(-score,axis=1)[:,:len(grid)]
            observed=chosen & y[job[:,None],uid]
            totals[policy]+=observed.sum(1)
            seen[policy][runs[:,None],uid]|=observed
    assert abs(visits.mean()-4*n)<.12
    findings={}
    for policy in policies:
        findings[policy]=(totals[policy],seen[policy].sum(1))
    output=[]
    for policy,(events,distinct) in findings.items():
        name,update=policy
        record=dict(method=name,demote=int(update),simulations=iterations,visits=visits.mean())
        for target,values in [('events',events),('distinct',distinct)]:
            j=int(target=='distinct')
            for k,delta in [('',values),('_vs_fixed',values-findings[name,False][j]),('_vs_random',values-findings['random',True][j])]:
                record[target+k]=delta.mean()
                record[target+k+'_mcse']=delta.std(ddof=1)/np.sqrt(iterations)
        output.append(record)
    return output

def main():
    report=[]
    reference=list(csv.DictReader((OUT/'repeated.csv').open()))
    for f in FAMILIES:
        for c in 'CDEF':
            x=panel(f,c)
            x=x[x['eligible']==1]
            rows=simulate(x,seed=109312+ord(c)+1000*FAMILIES.index(f))
            for row in rows:
                a=next(r for r in reference if (r['model'],r['panel'],r['method'])==(f,c,row['method']))
                if not row['demote']:
                    for key,v in [('distinct','iid'),('events','captured')]:
                        assert abs(row[key]-float(a[v]))<6*row[key+'_mcse']+0.001,(f,c,row,key,a[v])
                else:print(f,c,row['method'],round(row['events'],2),round(row['distinct'],2),flush=True)
                report.append(dict(model=f,panel=c,n=len(x),**row))
    emit_csv('adaptive.csv',report)
    order_checks=[]
    for f in FAMILIES:
        for c in 'EF':
            x=panel(f,c)
            x=x[x['eligible']==1]
            for schedule in ('listed','low_first','high_first'):
                estimates=simulate(x,iterations=2000,seed=7395+ord(c)+1000*FAMILIES.index(f),schedule=schedule)
                for row in estimates:
                    if row['demote']:
                        order_checks.append(dict(model=f,panel=c,n=len(x),schedule=schedule,**row))
    emit_csv('orders.csv',order_checks)

if __name__=='__main__':main()
