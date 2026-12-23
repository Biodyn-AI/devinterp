"""Small algebra tests independent of all reported seeds."""
from transformer import *
torch.manual_seed(8144001)
model=initialize()
products={name:a@b.T for name,(a,b) in model[1].items()}
x=torch.randint(41,(5,))
label=torch.tensor([23])
direct=forward(model[0],model[1],x)
mapped=forward(model[0],products,x)
torch.testing.assert_close(direct,mapped)
wg,grads=backprop(model[0],products,x,label)
original=model[1]
weight_copy={name:w.clone().requires_grad_() for name,w in model[0].items()}
factors={name:(a.clone().requires_grad_(),b.clone().requires_grad_()) for name,(a,b) in original.items()}
F.cross_entropy(forward(weight_copy,factors,x)[None],label).backward()
for name,w in weight_copy.items():
    torch.testing.assert_close(w.grad,wg[name])
for name,(a,b) in factors.items():
    torch.testing.assert_close(a.grad,grads[name]@b)
    torch.testing.assert_close(b.grad,grads[name].T@a)
for s in (1,4,5):
    qk=products['0q0']
    u,t,v=frames(qk)
    p=original['0q0'][0]; p=p@p.T
    r=original['0q0'][1]; r=r@r.T
    g=torch.randn(16,s)@torch.randn(s,16)
    n=p@g+g@r
    first,second,_,_,_=separate(n,g,u,v)
    torch.testing.assert_close(first,p@g)
    torch.testing.assert_close(second,r@g.T)
    h=u.T@p@u
    cols=torch.cat((u.T@g,torch.linalg.solve(t.T,v.T@r@g.T)),dim=1)
    assigned=torch.cat((u.T@p@g,t@v.T@g.T),dim=1)
    if s>=4:
        torch.testing.assert_close(solve_h(cols,assigned),h)
print('Effective forward, gradients, factor derivatives, response separation and hidden block reconstruction passed.')
