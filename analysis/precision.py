"""Recompute the passive three-step inverse from logged observables only."""
from pathlib import Path
import numpy as np
import csv
root=Path(__file__).resolve().parent
a,b,eps=.9,.999,1e-8

def directions(m,v,g,t):
    result=[]
    for j,u in enumerate(g,1):
        m=a*m+(1-a)*u
        v=b*v+(1-b)*u*u
        result.append((m/(1-a**(t+j)))/(np.sqrt(v/(1-b**(t+j)))+eps))
    return np.array(result)

def solve(u,g,t):
    i=np.arange(1,4)[:,None]
    p=(1-a)*np.cumsum(g/a**i,axis=0)
    q=(1-b)*np.cumsum(g*g/b**i,axis=0)
    x=u*(1-a**(t+i))*b**(i/2)/(a**i*np.sqrt(1-b**(t+i)))
    scale=np.maximum(eps,np.max(abs(g),axis=0))
    c=(eps*np.sqrt(b**(-i)-b**t)*x-p)/scale
    rhs=x*x*q/scale**2-c*c
    lhs=np.stack([-2*c,-x*x],axis=-1)
    mat=(lhs[1:]-lhs[0]).transpose(1,0,2)
    sv=np.linalg.svd(mat,compute_uv=False)
    ok=(sv[:,0]>0)&(sv[:,1]>=1e-10*sv[:,0])
    xhat=np.full((len(scale),2),np.nan)
    xhat[ok]=np.linalg.solve(mat[ok],(rhs[1:]-rhs[0]).T[ok,:,None])[:,:,0]
    return xhat[:,0]*scale,xhat[:,1]*scale**2,ok

def measure(path):
    z=np.load(path)
    size,task,seed=path.stem.split('-')
    g,m,v=[z[k] for k in ('gradients','m0','v0')]
    ref=directions(m,v,g,8)
    np.testing.assert_allclose(ref,z['u'],atol=2e-12)
    assert g.shape==(4,16384)
    active=(v>0)|(m!=0)
    silent=(~active)&(g[:3]==0).all(0)
    f32=lambda arr:arr.astype('f').astype('d')
    for name,u in [('W64',z['W64']),('W32',z['W32']),('D32',f32(z['u']))]:
        mm,vv,ok=solve(u[:3],g[:3],8)
        valid=ok&np.isfinite(mm)&np.isfinite(vv)&(vv>=0)
        err=np.maximum(abs(mm-m),abs(np.sqrt(np.maximum(vv,0))-np.sqrt(v)))
        success=valid&(err<=.01*np.maximum(eps,np.maximum(abs(m),np.sqrt(v))))
        check=valid&(abs(directions(mm,np.maximum(vv,0),g,8)[3]-ref[3])<=.01)
        for group,mask in [('warm',active),('silent',silent),('new',~(active|silent))]:
            yield dict(size=size,task=task,seed=seed,clip=int(z['clip']),clipped=int((z['norms']>1).sum()),method=name,group=group,n=mask.sum(),rank=(ok&mask).sum(),valid=(valid&mask).sum(),success=(success&mask).sum(),response=(check&mask).sum())

if __name__=='__main__':
    records=[row for path in sorted((root/'logs').glob('*.npz')) for row in measure(path)]
    assert len(records)==324
    with (root/'precision.csv').open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=records[0]);out.writeheader();out.writerows(records)
    for group in ('warm','silent','new'):
        for size in ('14m','70m','both'):
            for method in ('W64','W32','D32'):
                rows=[r for r in records if r['group']==group and r['method']==method and (r['size']==size or size=='both')]
                counts=[sum(r[k] for r in rows) for k in ('n','rank','valid','success','response')]
                print(group,size,method,counts,round(100*counts[3]/max(counts[0],1),3))
    for size in ('14m','70m'):
        for task in ('news','sst','db'):
            for clip in [0,1]:
                sub=[r for r in records if (r['group'],r['size'],r['task'],r['clip'])==('warm',size,task,clip)]
                print(size,task,clip,*[round(100*sum(r['success'] for r in sub if r['method']==z)/sum(r['n'] for r in sub if r['method']==z),2) for z in ('W64','W32','D32')])
