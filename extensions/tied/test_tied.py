import torch
from demo import build, model, forward, advance, optimizer, simulate, reconstruct, ids

p=build(6)
x,y=ids(4)
h,X,P,D,C=model(p,x,y)
g=torch.autograd.grad(-P[torch.arange(4),y].log().mean(), list(p.values()))
state,vel=advance(p,x,D,C,optimizer(p,'sgd'),1/128)
for (name,value),grad in zip(p.items(),g):
    torch.testing.assert_close(state[name],value-grad/128,atol=2e-14,rtol=0.)
rows=simulate(p,x,y,1/128,3)
estimate=reconstruct(p,[(r[1],r[2]) for r in rows[:2]],x,y,1/128)
assert float(torch.linalg.norm(estimate-p['w'])) < 1e-8
print('Full autograd, split gradients, reconstruction from rows plus probabilities passed.')
