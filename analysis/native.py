"""Use the same solver on genuine FP32 training logs, with separate decay controls."""
from precision import *
records=[]
for path in sorted((root/'native').glob('*.npz')):
    z=np.load(path)
    size,task,seed=path.stem.split('-')
    g,m,v=[z[k].astype('d') for k in ('gradients','m0','v0')]
    active=(v>0)|(m!=0)
    silent=(~active)&(g[:3]==0).all(0)
    u=z['u'].astype('d')
    observed={'W32':z['W32'],'shrunk':z['shrunk'],'D32':u,'delta':z['delta']}
    for name,response in observed.items():
        mm,vv,ok=solve(response[:3],g[:3],8)
        valid=ok&np.isfinite(mm)&np.isfinite(vv)&(vv>=0)
        err=np.maximum(abs(mm-m),abs(np.sqrt(np.maximum(vv,0))-np.sqrt(v)))
        success=valid&(err<=.01*np.maximum(eps,np.maximum(abs(m),np.sqrt(v))))
        check=valid&(abs(directions(mm,np.maximum(vv,0),g,8)[3]-u[3])<=.01)
        for group,mask in [('warm',active),('silent',silent),('new',~(active|silent))]:
            records.append(dict(size=size,task=task,seed=seed,clip=int(z['clip']),clipped=int((z['norms']>1).sum()),method=name,group=group,n=mask.sum(),rank=(ok&mask).sum(),valid=(valid&mask).sum(),success=(success&mask).sum(),response=(check&mask).sum()))
assert len(records)==144
with (root/'native.csv').open('w',newline='') as f:
    out=csv.DictWriter(f,fieldnames=records[0]);out.writeheader();out.writerows(records)
for group in ('warm','silent','new'):
    for size in ('14m','70m','both'):
        for method in observed:
            rows=[r for r in records if r['group']==group and r['method']==method and (r['size']==size or size=='both')]
            counts=[sum(r[k] for r in rows) for k in ('n','rank','valid','success','response')]
            print(group,size,method,counts,round(100*counts[3]/max(counts[0],1),3))
for r in records:
    if r['method']=='D32' and r['group']=='warm':
        sub=[s for s in records if (r['size'],r['seed'],r['group'])==(s['size'],s['seed'],s['group'])]
        print(r['size'],r['task'],r['clip'],*[round(100*s['success']/s['n'],2) for s in sub])
