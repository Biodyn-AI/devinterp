import torch
from demo import build, model, ids, advance
from more import moments, path
for mode in ('zero','warm'):
    p=build(6)
    x,y=ids(4)
    state=moments(p,mode)
    opt=torch.optim.AdamW(p.values(),lr=.01,weight_decay=.01,foreach=False)
    for k,param in p.items():
        opt.state[param]=dict(step=torch.tensor(float(state[0])),exp_avg=state[1][k][0].clone(),exp_avg_sq=state[1][k][1].clone())
    h,X,P,D,C=model(p,x,y)
    nxt,vel=advance(p,x,D,C,state,.01)
    torch.nn.functional.cross_entropy(h@p['w'].T,y).backward()
    opt.step()
    for name,value in p.items():
        torch.testing.assert_close(nxt[name],value,atol=2e-13,rtol=0.)
    assert path(18,mode)['state']<1e-7
print('Full AdamW parity and recovery tests passed.')
