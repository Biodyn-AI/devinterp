"""Log-only prediction. No target model, examples, validation data or future schedules."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

GRID=1.5+4*np.arange(8)  # Means of pre-update steps 0..3, 4..7, ..., 28..31.
LAMBDAS=(.001,.01,.05,.2,1.,4.)
METHODS=('relative','prior','latest','own_tree','full_tree','pooled_tree','line', 'mean_only','half_log',
         'total_tree','index_prior','rank5','best2')

def dates(curves):
    """Last two axes are accuracy/probability and query. Grid 32,36,...,168."""
    acc,prob=curves[...,0,:],curves[...,1,:]
    def hit(mask,skip):
        return np.where(mask.any(-2),32+4*(mask.argmax(-2)+skip),172)
    def steady(level):
        good=acc>=level
        return good[...,:-2,:]&good[...,1:-1,:]&good[...,2:,:]
    # Require the primary three readings, then no drop through the recorded horizon.
    lasting=np.logical_and.accumulate(steady(.85)[...,::-1,:],axis=-2)[...,::-1,:]
    return np.stack([hit(steady(.85),2),hit(prob>=.65,0),hit(lasting,2),hit(steady(.75),2)],-2)

def slope(x,y,z,penalty):
    scale=np.maximum(x.std(0),1e-8)
    a=x/scale
    b=z/scale
    return b@np.linalg.solve(a.T@a/len(a)+penalty*np.eye(a.shape[1]),a.T@y/len(a))

def components(x,y,z,mean_penalty,gap_penalty):
    # The mean task progress and within-start progress contrasts are orthogonal.
    avg=x.mean(2)
    a0=avg.mean(0)
    shared=y.mean()+slope(avg-a0,y.mean(1)-y.mean(),z.mean(2)-a0,mean_penalty)
    relative=slope(stack(x,'relative'),(y-y.mean(1,keepdims=True)).ravel(),
                   stack(z,'relative'),gap_penalty)
    return shared[:,None],relative.reshape(-1,4)

def fit(x,y):
    # Penalties tune on whole histories, never splitting one model across folds.
    losses=[]
    for penalty in LAMBDAS:
        cost=np.zeros(2)
        for i in range(4):
            keep=np.arange(len(x))%4!=i
            mean,gap=components(x[keep],y[keep],x[~keep],penalty,penalty)
            r=y[~keep]-mean-gap
            cost[0]+=np.sum(r.mean(1)**2)
            cost[1]+=np.sum((r-r.mean(1,keepdims=True))**2)
        losses.append(cost)
    m,g=np.array(LAMBDAS)[np.argmin(losses,axis=0)]
    def predict(z,mean_only=False):
        a,b=components(x,y,z,m,g)
        return a+(b if not mean_only else np.zeros_like(b))
    predict.penalties=(m,g)
    return predict

def stack(x,mode):
    if mode=='own':
        return x.transpose(0,2,1).reshape(len(x)*4,-1)
    if mode=='relative':
        return stack(x-x.mean(2,keepdims=True),'own')
    if mode=='pooled':
        return np.column_stack([stack(x,'own'),stack(x,'relative'),np.repeat(x.mean(2),4,axis=0)])
    if mode=='total':
        return x.mean(2)
    if mode=='full':
        return x.reshape(len(x),-1)
    raise ValueError(mode)

def kernel(x,y,z,mode):
    # Standard raw multioutput model or tied model pooling one row per query.
    reg=ExtraTreesRegressor(n_estimators=128,min_samples_leaf=4,random_state=59852,n_jobs=1)
    reg.fit(stack(x,mode),y if mode in ('full','total') else y.ravel())
    return reg.predict(stack(z,mode)).reshape(len(z),4)

def extrapolate(x,n,threshold):
    t=GRID[-n:]
    local=x[:,-n:,:]
    rate=np.einsum('ntk,t->nk',local,t-t.mean())/np.sum((t-t.mean())**2)
    delta=threshold-local.mean(1)
    return np.clip(t.mean()+np.divide(delta,rate,out=np.full_like(rate,200.),where=rate< -1e-10)+8,40,172)

def ranks(x,seed):
    # Independent random tiebreaking *before* compressing the last noisy snapshot.
    jitter=np.random.default_rng(seed).uniform(-.001,.001,(len(x),4))
    return (x[:,-1]+jitter).argsort(1).argsort(1)

def ordinal(train_rank,y,test_rank,count):
    # Rank 0 alone needs two bits. A full permutation needs five.
    order=np.take_along_axis(y,train_rank.argsort(1),axis=1).mean(0)
    if count==1:order[1:]=order[1:].mean()
    return order[test_rank]

def predict(x,y,z,rx,rz):
    rule=fit(x,y)
    candidates=[(n,t) for n in (3,4,6,8) for t in np.arange(.1,2.41,.1)]
    loss=[np.mean((extrapolate(x,n,t)-y)**2) for n,t in candidates]
    params=candidates[np.argmin(loss)]
    rows=[rule(z),np.full((len(z),4),y.mean()),fit(x[:,-1:],y)(z[:,-1:]),
          *[kernel(x,y,z,k) for k in ('own','full','pooled')],
          extrapolate(z,*params),rule(z,mean_only=True),fit(x[:,:4],y)(z[:,:4]),
          kernel(x,y,z,'total'),np.broadcast_to(y.mean(0),(len(z),4)),
          ordinal(rx,y,rz,4),ordinal(rx,y,rz,1)]
    return np.clip(np.stack(rows,axis=1),40,172)

def train_all(x,y,z):
    # Predict held-out donor models as well as future prefixes, for residual uncertainty.
    rx,rz=ranks(x,3218),ranks(z,7992)
    point=predict(x,y,z,rx,rz)
    oof=np.empty((len(x),len(METHODS),4))
    for i in range(4):
        keep=np.arange(len(x))%4!=i
        oof[~keep]=predict(x[keep],y[keep],x[~keep],rx[keep],rx[~keep])
    return point,oof

def lock():
    donor=np.load('donors.npz')
    x=donor['logs']/100
    z=np.concatenate([np.load(f'logs-{j}.npz')['logs'] for j in (2,3)])/100
    labels=dates(donor['curves'])
    p,oof=train_all(x,labels[:,0],z)
    extra=np.stack([fit(x[:,-1:],y)(z[:,-1:]) for y in labels[:,1:].transpose(1,0,2)],1)
    with open('frozen.npz','xb') as f:
        np.savez_compressed(f,point=p,oof=oof,residual=labels[:,0,None]-oof,
                            extra=np.clip(extra,[[32],[40],[40]],172),priors=labels.mean((0,2)),
                            methods=METHODS,penalties=fit(x[:,-1:],labels[:,0]).penalties)

if __name__=='__main__':lock()
