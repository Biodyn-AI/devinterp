"""Whole-start comparisons. Two futures share one prefix and count once."""
import json
from pathlib import Path
import numpy as np
from forecast import dates,METHODS

I,J=np.triu_indices(4,1)

def grid(a):
    return np.clip(np.rint(a/4)*4,40,172)

def signs(z):
    return np.sign(z[...,I]-z[...,J])

def probability(bank):
    return (signs(bank)[...,None]==[-1,0,1]).mean(1)

def pairscore(y,q):
    hits=(signs(y)[...,None]==[-1,0,1])
    return ((hits-q[:,None])**2).sum(-1).mean((1,2))

def errors(y,p):
    e=p[:,:,None]-y[:,None]
    common=e.mean(-1)
    q,t=grid(p)[:,:,None],y[:,None]
    same=signs(q)==signs(t)
    first=(q==q.min(-1,keepdims=True))==(t==t.min(-1,keepdims=True))
    gap=y[:,0]-y[:,1]
    floor=(gap**2).mean(-1)/2
    shared_floor=gap.mean(-1)**2/2
    return dict(mse=(e**2).mean((2,3)),shared=(common**2).mean(-1),
                contrast=((e-common[...,None])**2).mean((2,3)),mae=abs(e).mean((2,3)),
                bias=e.mean((2,3)),order=same.all(-1).mean(-1),pair=same.mean((2,3)),
                first=first.all(-1).mean(-1),floor=floor,contrast_floor=floor-shared_floor,
                common_floor=shared_floor+y.var(-1).mean(-1),
                order_floor=(signs(y[:,0])!=signs(y[:,1])).mean(-1))

def stats(a,level=.95):
    idx=np.random.default_rng(9073217).integers(len(a),size=(10000,len(a)))
    delta=(1-level)/2
    return [float(a.mean()),*np.quantile(a[idx].mean(1),[delta,1-delta]).tolist()]

def report(tag,p,y,extra,residual,priors):
    h=y[:, :,0]
    metrics=errors(h,p)
    intervals=[]
    brier=[]
    for j,key in enumerate(METHODS):
        # The prior uses actual historic vectors. Other distributions shift whole OOF residuals.
        if key=='prior':
            historic=dates(np.load('donors.npz')['curves'])[:,0]
            samples=np.broadcast_to(historic,(len(h),*historic.shape))
        else:
            samples=grid(p[:,j,None]+residual[None,:,j])
        brier.append(pairscore(h,probability(samples)))
        low,high=np.quantile(samples,[.1,.9],axis=1)
        intervals.append(((low[:,None]<=h)&(h<=high[:,None])).mean((1,2)))
    metrics.update(brier=np.stack(brier,1),inside=np.stack(intervals,1))
    print(tag,'starts',len(p),'futures',len(p)*2,'dates',h.size)
    print('means',h.mean(-1).mean(),'by query',h.mean((0,1)), 'span',np.ptp(h,axis=-1).mean())
    print('min median max',np.min(h),np.median(h),np.max(h),'censored',(h==172).sum(),
          'ties',(signs(h)==0).mean(),'all distinct',(signs(h)!=0).all(-1).mean())
    print('future same order',(signs(h[:,0])==signs(h[:,1])).all(-1).mean())
    print('pair first-before-second rates',(signs(h)<0).mean((0,1)))
    print('earliest set membership',(h==h.min(-1,keepdims=True)).mean((0,1)))
    print('mean actual appraisals',y.mean((0,1,3)),'misses',(y==172).sum((0,1,3)))
    fields=['mse','shared','contrast','mae','bias','order','pair','first','brier','inside']
    print('method',*fields)
    rows={}
    for j,key in enumerate(METHODS):
        rows[key]={metric:stats(metrics[metric][:,j]) for metric in fields}
        print(key,*[round(rows[key][metric][0],5) for metric in fields])
    for key in ['floor','common_floor','contrast_floor','order_floor']:
        rows[key]=stats(metrics[key])
        print(key,np.round(rows[key],4))
    primary=METHODS.index('latest')
    for j,key in enumerate(METHODS):
        if j==primary: continue
        for metric in ('mse','contrast','mae','brier','pair'):
            diff=metrics[metric][:,j]-metrics[metric][:,primary]
            if metric=='pair':diff=-diff
            level=.975 if metric in ('mse','contrast') and key=='prior' else .95
            rows[key+'_vs_latest_'+metric]=stats(diff,level)
        print('MSE benefit over',key,np.round(rows[key+'_vs_latest_mse'],3))
    for metric in ('contrast','mae','brier','pair'):
        print('benefit over prior',metric,np.round(rows['prior_vs_latest_'+metric],5))
    rows['vs_common_oracle']=stats(metrics['common_floor']-metrics['mse'][:,primary])
    print('MSE vs common oracle',np.round(rows['vs_common_oracle'],4))
    for j,key in enumerate(('probability','through_end','lower')):
        truth=y[:,:,j+1]
        est=extra[:,j,None]-truth
        base=priors[j+1]-truth
        rows[key]=dict(mae=stats(abs(est).mean((1,2))),
                       prior_mae=stats(abs(base).mean((1,2))),
                       mse_gain=stats((base**2-est**2).mean((1,2))))
        print(key,rows[key])
    np.savez_compressed(f'by-start-{tag}.npz',**metrics)
    Path(f'summary-{tag}.json').write_text(json.dumps(rows,indent=2))

def run():
    data=np.load('frozen.npz')
    np.testing.assert_array_equal(data['methods'],METHODS)
    for tag,group,idx in [('main',2,slice(0,128)),('shift',3,slice(128,None))]:
        curves=np.load(f'out-{group}.npz')['curves']
        print('cut accuracy',curves[:,:,0,0].mean(),'at threshold',(curves[:,:,0,0]>=.85).sum())
        report(tag,data['point'][idx],dates(curves),data['extra'][idx],data['residual'],data['priors'])

if __name__=='__main__':run()
