"""Small checks against PyTorch, using no real model or evaluation data."""
from validation import *
torch.manual_seed(922)
for t in (6,20):
    w=torch.nn.Parameter(torch.randn(40,dtype=torch.float64))
    optimizer=adam([w])
    logs=[]
    gradients=[]
    for step in range(1,t+5):
        if step==t+1:
            m0=optimizer.state[w]['exp_avg'].numpy().copy()
            v0=optimizer.state[w]['exp_avg_sq'].numpy().copy()
            logs.append(w.detach().numpy().copy())
        w.grad=torch.randn_like(w)
        if step>t:
            gradients.append(w.grad.numpy().copy())
        optimizer.step()
        if step>t:
            logs.append(w.detach().numpy().copy())
    logs=np.array(logs)
    gradients=np.array(gradients)
    m,v,rcond=invert(logs[:4],gradients[:3],t)
    assert np.min(rcond)>1e-10
    np.testing.assert_allclose(m,m0,rtol=1.e-6,atol=1.e-8)
    np.testing.assert_allclose(v,v0,rtol=1.e-6,atol=1.e-8)
    predicted=next_response(m,v,gradients,t)
    actual=((1-LR*DECAY)*logs[-2]-logs[-1])/LR
    np.testing.assert_allclose(predicted,actual,atol=1.e-6)
m,v,rcond=invert(np.zeros((4,4)),np.zeros((3,4)),6)
assert np.all(rcond==0) and np.all(np.isnan(m)) and np.all(np.isnan(v))
print('Clock, bias correction, decay, inversion, fourth update and silent case agree with direct simulation.')
