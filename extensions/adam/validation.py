"""Reconstruct AdamW moments from three observed Pythia weight increments."""
import sys
import csv
from collections import Counter
from pools import prepare
from pathlib import Path
import numpy as np
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
LR,DECAY,EPS,B1,B2=.0001,.01,1.e-8,.9,.999
CLOCK,N=6,32768
TASKS=['news','sst','db']
def adam(params):
    return torch.optim.AdamW(params,lr=LR,betas=(B1,B2),eps=EPS,weight_decay=DECAY,foreach=False,fused=False)


def invert(w,g,t):
    """Eliminate m^2 by subtracting row 1 and scale m,v to remove raw gradient units."""
    i=np.arange(1,4)[:,None]
    p=(1-B1)*np.cumsum(g/B1**i,axis=0)
    q=(1-B2)*np.cumsum(g*g/B2**i,axis=0)
    e=EPS*np.sqrt(B2**(-i)-B2**t)
    b=((1-LR*DECAY)*w[:-1]-w[1:])/LR
    b=b*(1-B1**(t+i))*B2**(i/2)/(B1**i*np.sqrt(1-B2**(t+i)))
    scale=np.maximum(EPS,np.max(np.abs(g),axis=0))
    a=(e*b-p)/scale
    c=b*b*q/scale**2-a*a
    matrix=np.stack((-2*(a[1:]-a[:1]),-(b[1:]**2-b[:1]**2)),axis=-1).transpose(1,0,2)
    rhs=(c[1:]-c[:1]).T
    sv=np.linalg.svd(matrix,compute_uv=False)
    rcond=np.divide(sv[:,1],sv[:,0],out=np.zeros(len(scale)),where=sv[:,0]>0)
    good=rcond>=1.e-10
    x=np.full((len(scale),2),np.nan)
    x[good]=np.linalg.solve(matrix[good],rhs[good,:,None])[:,:,0]
    return x[:,0]*scale,x[:,1]*scale**2,rcond


def next_response(m,v,gradients,t):
    for g in gradients:
        m=B1*m+(1-B1)*g
        v=B2*v+(1-B2)*g*g
        t+=1
    with np.errstate(invalid='ignore'):
        return (m/(1-B1**t))/(np.sqrt(v/(1-B2**t))+EPS)


def run_task(root,task_id):
    from transformers import GPTNeoXForCausalLM
    name=TASKS[task_id]
    torch.manual_seed(8170020+task_id)
    model=GPTNeoXForCausalLM.from_pretrained(root,local_files_only=True,attn_implementation='eager').double().train()
    assert all(p.requires_grad and p.dtype==torch.float64 for p in model.parameters())
    optimizer=adam(model.parameters())
    ids,masks=prepare(root,name)
    masks=masks.astype(bool)
    eligible=np.flatnonzero(masks.sum(axis=1)>=16)
    rows=np.random.default_rng(8170020+task_id).choice(eligible,20,replace=False)
    batches=torch.tensor(np.stack([ids[j][masks[j]][:16] for j in rows]),dtype=torch.long).reshape(10,2,16)
    total=sum(p.numel() for p in model.parameters())
    indices=np.sort(np.random.default_rng(8171020+task_id).choice(total,N,replace=False))
    chunks=[]
    segments=[]
    offset=0
    for key,p in model.named_parameters():
        used=indices[(indices>=offset)&(indices<offset+p.numel())]-offset
        if len(used):
            chunks.append((p,torch.tensor(used,dtype=torch.long)))
            segments.extend([key]*len(used))
        offset+=p.numel()
    assert len(segments)==N

    def snapshot(key):
        if key=='weights':
            arrays=[p.detach() for p,_ in chunks]
        elif key=='grad':
            arrays=[p.grad for p,_ in chunks]
        else:
            arrays=[optimizer.state[p][key] for p,_ in chunks]
        return torch.cat([x.reshape(-1)[idx] for x,(_,idx) in zip(arrays,chunks)]).numpy().copy()

    print(name,'parameter count',total,'eligible rows',len(eligible),flush=True)
    logs,grads=[],[]
    for step,window in enumerate(batches,1):
        optimizer.zero_grad(set_to_none=True)
        scores=model(input_ids=window,use_cache=False).logits
        loss=torch.nn.functional.cross_entropy(scores[:,:-1].reshape(-1,scores.shape[-1]),window[:,1:].reshape(-1))
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None for p in model.parameters())
        if step==CLOCK+1:
            logs.append(snapshot('weights'))
            m0=snapshot('exp_avg')
            v0=snapshot('exp_avg_sq')
        if step>CLOCK:
            grads.append(snapshot('grad'))
        optimizer.step()
        if step>CLOCK:
            logs.append(snapshot('weights'))
    weights=np.array(logs)
    grad=np.array(grads)
    actual=((1-LR*DECAY)*weights[-2]-weights[-1])/LR
    np.testing.assert_allclose(next_response(m0,v0,grad,CLOCK),actual,atol=5.e-10,rtol=1.e-9)
    return aggregate(name, weights, grad, m0, v0, np.array(segments))


def evaluate(w,grad,initial_m,initial_v,bits):
    exact=next_response(initial_m,initial_v,grad,CLOCK)
    logs=w if bits==64 else w.astype('float32').astype('float64')
    m,v,rcond=invert(logs[:4],grad[:3],CLOCK)
    rank=rcond>=1.e-10
    valid=rank & np.isfinite(m) & np.isfinite(v) & (v>=0)
    scale=np.maximum(EPS,np.maximum(np.abs(initial_m),np.sqrt(initial_v)))
    err=np.maximum(np.abs(m-initial_m),np.abs(np.sqrt(np.maximum(v,0))-np.sqrt(initial_v)))/scale
    forecast=np.abs(next_response(m,v,grad,CLOCK)-exact)
    return dict(rank=rank,valid=valid,accurate=valid&(err<.01),next=valid&(forecast<.01))


def aggregate(task, weights, gradients, m0, v0, names):
    """Keep only joint counts of outcomes. Never write tensors or row identifiers."""
    cold = (m0 == 0) & (v0 == 0)
    silent = cold & (gradients[:3] == 0).all(axis=0)
    assert np.all(names[silent] == 'gpt_neox.embed_in.weight')
    status = np.where(silent, 'silent', np.where(cold, 'new', 'warm'))
    family = np.where(names == 'gpt_neox.embed_in.weight', 'embed-in',
                      np.where(names == 'embed_out.weight', 'embed-out', 'internal'))
    flags = [family, status, (silent & (gradients[3] != 0)).astype(int)]
    for bits in (64, 32):
        scores = evaluate(weights, gradients, m0, v0, bits)
        flags.extend(scores[key].astype(int) for key in ('rank','valid','accurate','next'))
    counts = Counter(zip(*flags))
    assert sum(counts.values()) == N
    return [(task, *key, n) for key, n in sorted(counts.items())]


def write_counts(output, rows):
    fields = ['task', 'family', 'status', 'silent_activated']
    for bits in (64, 32):
        fields += [f'{key}_{bits}' for key in ('rank','valid','state','step')]
    with Path(output).open('x', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(fields + ['n'])
        writer.writerows(rows)


if __name__ == '__main__':
    source = Path(sys.argv[1])
    rows = []
    for task_id in range(3):
        rows.extend(run_task(source, task_id))
    write_counts(sys.argv[2], rows)
