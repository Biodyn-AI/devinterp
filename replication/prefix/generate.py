"""Private training process. No predictor imports this module."""
import secrets
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch
from task import pools,make,step,batch,record,continue_run

SIZES={1:256,2:128,3:64}
CUT=32
END=168

def fields(group,index):
    # Initialization, private dictionaries, prefix minibatches and sensor error.
    start=78561200+group*10000+10*index
    return tuple(range(start,start+4))

def setup(group,i):
    init,key,_,_=fields(group,i)
    state=make(init,16,.007,3 if group==3 else 2)
    code=torch.from_numpy(np.random.default_rng(key).random((4,16)).argsort(1))
    return state,code

def prefix(group,i):
    (net,opt),code=setup(group,i)
    _,_,prefix_key,readout_key=fields(group,i)
    rng=np.random.default_rng(prefix_key)
    train=pools()[group][0]
    losses=[step(net,opt,batch(train,rng,12,code)) for _ in range(CUT)]
    readings=record(losses,readout_key)
    return np.rint(100*readings).astype(np.int16),(net.state_dict(),opt.state_dict())

def restore(checkpoint,group,i):
    (net,opt),code=setup(group,i)
    net.load_state_dict(checkpoint[0])
    opt.load_state_dict(checkpoint[1])
    return (net,opt),code

def branch(restored,group,i,key,updates=END-CUT):
    state,code=restored
    values=continue_run(state,pools()[group],int(key),updates,code)
    if not np.isfinite(values).all():raise ValueError((group,i))
    return values

def save(path,**records):
    with open(path,'xb') as f:np.savez_compressed(f,**records)

def verify(lock):
    subprocess.run(['shasum','-a','256','-c','--quiet',lock],check=True)

def histories():
    verify('design.sha256')
    started=time.monotonic()
    for group,n in SIZES.items():
        logs,curves,private=[],[],[]
        for i in range(n):
            x,state=prefix(group,i)
            logs.append(x)
            if group==1:
                curves.append(branch(restore(state,group,i),group,i,3361001+4*i))
            else:
                private.append(state)
            if i%16==15:print('set',group,'count',i+1,round(time.monotonic()-started,2),flush=True)
        if group==1:
            save('donors.npz',logs=logs,curves=curves)
        else:
            save(f'logs-{group}.npz',logs=logs)
            with open(f'private-{group}.pt','xb') as f:torch.save(private,f)

def outcomes():
    verify('lock.sha256')
    key_path=Path('future.txt')
    if not key_path.exists():
        with key_path.open('x') as stream:stream.write(str(secrets.randbits(96))+'\n')
    future=int(key_path.read_text())
    started=time.monotonic()
    for group in (2,3):
        private=torch.load(f'private-{group}.pt',map_location='cpu',weights_only=True)
        curves=[]
        for i,state in enumerate(private):
            # Loading optimizer state by reference can mutate momentum buffers.
            # Clone each saved branch root before taking the two independent continuations.
            import copy
            arms=[branch(restore(copy.deepcopy(state),group,i),group,i,
                         future+10000*group+4*i+2*j) for j in (0,1)]
            curves.append(arms)
            if i%8==7:print('set',group,'count',i+1,round(time.monotonic()-started,2),flush=True)
        save(f'out-{group}.npz',curves=curves)

if __name__=='__main__':
    {'histories':histories,'outcomes':outcomes}[sys.argv[1]]()
