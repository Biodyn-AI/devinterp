"""Cross two training streams with two evaluation panels at each new prefix."""
import copy
import subprocess
import sys
import numpy as np
import torch
from task import make, pools, batch, step, record, forward_tasks

COUNT = 96

def dates(accuracy):
    passes = np.lib.stride_tricks.sliding_window_view(accuracy,3,axis=-2).min(-1)>=.85
    return np.where(passes, np.arange(40,169,4)[:,None],172).min(-2)

def components(y):
    # The array axes are checkpoint, training future, assessment panel, query.
    def difference(axes):
        return ((y - np.flip(y,axes))**2).mean((1,2,3))/2
    return np.stack([difference(1),difference(2),difference((1,2))],axis=1)

def agreement(y):
    order = np.sign(y[...,None,:]-y[...,None])
    return np.stack([(order==np.flip(order,axes)).all((-1,-2)).mean((1,2))
                     for axes in [1,2,(1,2)]],axis=1)

def forecast(x):
    m = x.mean(axis=-1,keepdims=True)
    return np.clip(103.0547+70.3998*(m-2.62904)+46.4270*(x-m),40,172)

def initialize(i):
    seed = 92430100+10*i
    net,opt = make(seed,16,.007,2)
    code = torch.from_numpy(np.random.default_rng(seed+1).random((4,16)).argsort(1))
    rng = np.random.default_rng(seed+2)
    loss = [step(net,opt,batch(pools()[2][0],rng,12,code)) for _ in range(32)]
    return net,opt,code,record(loss,seed+3)[-1]

def freeze():
    x = np.stack([initialize(i)[-1] for i in range(COUNT)])
    with open('forecast.npz','xb') as f:
        np.savez(f,x=x,dates=forecast(x))

def outcomes():
    subprocess.run(['shasum','-a','256','-c','lock.sha256'],check=True)
    train,test = pools()[2]
    predictions = np.load('forecast.npz')
    scores = np.empty((COUNT,2,2,35,4))
    for i in range(COUNT):
        net,opt,code,reading = initialize(i)
        np.testing.assert_array_equal(predictions['x'][i],reading)
        key = 37436826600+10*i
        panels = [batch(test,np.random.default_rng(key+j),64,code) for j in [2,3]]
        for j in range(2):
            learner,optimizer = copy.deepcopy((net,opt))
            assert next(learner.parameters()) is optimizer.param_groups[0]['params'][0]
            rng = np.random.default_rng(key+j)
            for t in range(137):
                if t%4==0:
                    scores[i,j,:,t//4] = [forward_tasks(learner,p)[0] for p in panels]
                if t<136: step(learner,optimizer,batch(train,rng,12,code))
        if i%16==15: print('completed',i+1,flush=True)
    assert np.isfinite(scores).all()
    with open('scores.npz','xb') as f:
        np.savez_compressed(f,accuracy=scores)

def evaluate():
    y = dates(np.load('scores.npz')['accuracy']).astype(float)
    f = np.load('forecast.npz')['dates'][:,None,None,:]
    prior = 103.0546875
    def center(z):return z-z.mean(-1,keepdims=True)
    def avg(z):return z.mean((1,2,3))
    def mse(z):return avg(z**2)
    print('shape,misses',y.shape,(y==172).sum())
    for name,p in [('published',f),('constant',prior)]:
        print(name,'MAE MSE centered MSE',avg(abs(y-p)).mean(),mse(y-p).mean(),mse(center(y-p)).mean())
    for name,z in [('dates',y),('centered',center(y))]:
        a,b,d = components(z).mean(0)
        print(name,'future, panel, both',a,b,d,'components',d-b,d-a,a+b-d)
    print('agreement future, panel, both',agreement(y).mean(0))
    c = components(center(y))
    primary = np.stack([mse(center(y))-mse(center(y-f)),c[:,0]-c[:,1]],axis=1)
    draws = np.random.default_rng(785263).integers(COUNT,size=(20000,COUNT))
    print('primary means',primary.mean(0),'paired 97.5% intervals',
          np.quantile(primary[draws].mean(1),[.0125,.9875],axis=0))

if __name__=='__main__':
    {'freeze':freeze,'outcomes':outcomes,'evaluate':evaluate}[sys.argv[1]]()
