"""Full-parameter causal transformer and an observer of head products."""
import csv
from math import sqrt
import torch
import torch.nn.functional as F

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
D,K,VOCAB,LENGTH,ETA=16,8,41,5,.05
norm=torch.linalg.norm


def initialize():
    def matrix(n,m):
        return torch.randn(n,m)/sqrt(n)
    weights={'embed':torch.randn(VOCAB,D)/sqrt(D),'pos':torch.randn(LENGTH,D)/sqrt(D),
             'out':matrix(D,VOCAB)}
    for stage in ['0a','0m','1a','1m','last']:
        weights[stage+'scale']=torch.ones(D)
        weights[stage+'shift']=torch.zeros(D)
    pairs={}
    for layer in ['0','1']:
        weights[layer+'up']=matrix(D,2*D)
        weights[layer+'down']=matrix(2*D,D)
        weights[layer+'bias']=torch.zeros(2*D)
        weights[layer+'post']=torch.zeros(D)
        for group in ['q','v']:
            for head in ['0','1']:
                pairs[layer+group+head]=(matrix(D,K),matrix(D,K))
    return weights,pairs


def forward(weights,heads,x):
    def normalized(h,key):
        return F.layer_norm(h,(D,),weights[key+'scale'],weights[key+'shift'])
    h=weights['embed'][x]+weights['pos']
    for layer in ['0','1']:
        z=normalized(h,layer+'a')
        for head in ['0','1']:
            score,content=heads[layer+'q'+head],heads[layer+'v'+head]
            if isinstance(score,tuple):
                logits=(z@score[0])@(z@score[1]).T
                values=(z@content[0])@content[1].T
            else:
                logits=z@score@z.T
                values=z@content
            mask=torch.ones_like(logits,dtype=torch.bool).triu(1)
            att=(logits/sqrt(K)).masked_fill(mask,-torch.inf).softmax(dim=-1)
            h=h+att@values
        z=normalized(h,layer+'m')
        h=h+F.gelu(z@weights[layer+'up']+weights[layer+'bias'])@weights[layer+'down']+weights[layer+'post']
    return normalized(h,'last')[-1]@weights['out']


def backprop(weights,products,x,label):
    ordinary={name:w.detach().requires_grad_() for name,w in weights.items()}
    heads={name:w.detach().requires_grad_() for name,w in products.items()}
    F.cross_entropy(forward(ordinary,heads,x)[None],label).backward()
    return ({name:w.grad for name,w in ordinary.items()},{name:w.grad for name,w in heads.items()})


def simulate(model,batches):
    """The actual training path, differentiating every original parameter."""
    weights,pairs=model
    records=[{name:a@b.T for name,(a,b) in pairs.items()}]
    for x,label in batches:
        ordinary={name:w.detach().requires_grad_() for name,w in weights.items()}
        heads={name:(a.detach().requires_grad_(),b.detach().requires_grad_()) for name,(a,b) in pairs.items()}
        F.cross_entropy(forward(ordinary,heads,x)[None],label).backward()
        with torch.no_grad():
            weights={name:w-ETA*w.grad for name,w in ordinary.items()}
            pairs={name:(a-ETA*a.grad,b-ETA*b.grad) for name,(a,b) in heads.items()}
            records.append({name:a@b.T for name,(a,b) in pairs.items()})
    return records,(weights,pairs)


def frames(w):
    u,s,vt=torch.linalg.svd(w,full_matrices=False)
    return u[:,:K],s[:K].diag(),vt[:K].T


def split(g):
    u,s,vt=torch.linalg.svd(g,full_matrices=False)
    rank=int((s>s[0]*1.e-10).sum())
    return u[:,:rank],s[:rank],vt[:rank].T


def separate(n,g,u,v):
    """Recover P0 on the left gradient axes and R0 on the right axes."""
    left,s,right=split(g)
    a=left-u@(u.T@left)
    b=right-v@(v.T@right)
    p_left=(n@torch.linalg.pinv(b.T))/s
    r_right=(n.T@torch.linalg.pinv(a.T))/s
    margin=min(float(torch.linalg.svdvals(a)[-1]),float(torch.linalg.svdvals(b)[-1]))
    return (p_left*s)@right.T,(r_right*s)@left.T,p_left,r_right,margin


def solve_h(cols,assigned):
    h=assigned@torch.linalg.pinv(cols)
    return (h+h.T)/2


def observe(initial_weights,history,batches):
    """Neither factors nor their hidden Gram blocks enter the observer."""
    weights=initial_weights
    head_frames={name:frames(w) for name,w in history[0].items()}
    cache={name:(torch.zeros(D,D),torch.zeros(D,D),[],[]) for name in history[0]}
    gradients,angles=[],[]
    for i,(x,y) in enumerate(batches):
        current=history[i]
        wg,gg=backprop(weights,current,x,y)
        gradients.append(gg)
        weights={name:w-ETA*wg[name] for name,w in weights.items()}
        for name,w in current.items():
            u,t,v=head_frames[name]
            g=gg[name]
            dp,dr,cols,assigned=cache[name]
            n=(w-history[i+1][name])/ETA+ETA*g@w.T@g-dp@g-g@dr
            pg,rgt,p_left,r_right,margin=separate(n,g,u,v)
            angles.append(margin)
            left,_,right=split(g)
            cols.extend((u.T@left,torch.linalg.solve(t.T,v.T@r_right)))
            assigned.extend((u.T@p_left,t@v.T@right))
            # Diagonal Gram increments are known once the two responses separate.
            old_dp=dp
            dp=dp-ETA*(g@w.T+w@g.T)+ETA**2*(g@(rgt+dr@g.T))
            dr=dr-ETA*(g.T@w+w.T@g)+ETA**2*(g.T@(pg+old_dp@g))
            cache[name]=(dp,dr,cols,assigned)
    recovered={}
    for name in history[0]:
        u,t,v=head_frames[name]
        _,_,cols,assigned=cache[name]
        h=solve_h(torch.cat(cols,1),torch.cat(assigned,1))
        a=torch.linalg.cholesky(h)
        recovered[name]=(u@a,v@torch.linalg.solve(a,t).T)
    return recovered,gradients,min(angles)


def symmetric_basis(k):
    basis=[]
    for i in range(k):
        for j in range(i,k):
            x=torch.zeros(k,k)
            x[i,j]=x[j,i]=1.
            basis.append(x/norm(x))
    return torch.stack(basis)


def dimensions(name,model,w,gradients):
    a,b=model[1][name]
    u,t,v=frames(w)
    h=u.T@a@a.T@u
    d=symmetric_basis(K)
    z=torch.linalg.solve(h,t)
    e=torch.zeros(len(d),2*D,2*D)
    e[:,:D,:D]=u@d@u.T
    e[:,D:,D:]=-v@z.T@d@z@v.T
    cols,rows=[],[]
    total=0
    for i,gg in enumerate(gradients,1):
        g=gg[name]
        m=torch.eye(2*D)
        m[:D,D:]=-ETA*g
        m[D:,:D]=-ETA*g.T
        e=m@e@m.T
        rows.append(e[:,:D,D:].reshape(len(e),-1).T)
        left,s,right=split(g)
        cols.extend((u.T@left,z@v.T@right))
        total+=len(s)
        axes=torch.cat(cols,1)
        q=int(torch.linalg.matrix_rank(axes,rtol=1.e-9))
        expected=(K-q)*(K-q+1)//2
        sig=torch.linalg.svdvals(torch.vstack(rows))
        sig=sig/sig[0]
        observed=int((sig<=1.e-9).sum())
        yield (dict(name=name,step=i,grad_rank=len(s),total=total,q=q,expected=expected,
                    observed=observed,retained=float(sig[len(sig)-expected-1]),
                    discarded=float(sig[-expected]) if expected else 0.),axes,h)


def compatible_twin(model,name,w,axes,h):
    u,t,v=frames(w)
    complement=torch.linalg.svd(axes.T,full_matrices=True).Vh[-1]
    a=torch.linalg.cholesky(h+.5*torch.outer(complement,complement))
    pairs=model[1].copy()
    pairs[name]=u@a,v@torch.linalg.solve(a,t).T
    return model[0],pairs


def record_gap(first,second):
    return max(float(norm(first[k]-second[k])) for k in first)


def experiment():
    with open('trajectory.csv','x') as out,open('forecast.csv','x') as trials:
        head_writer=trial_writer=None
        for seed in range(8152040,8152064):
            torch.manual_seed(seed)
            model=initialize()
            batches=[(torch.randint(VOCAB,(LENGTH,)),torch.randint(VOCAB,(1,))) for _ in range(5)]
            query=torch.randint(VOCAB,(LENGTH,))
            history,final=simulate(model,batches)
            recovered,gradients,angle=observe(model[0],history[:5],batches[:4])
            predicted,_=simulate((model[0],recovered),batches)
            trial=dict(seed=seed,margin=angle)
            trial['forecast']=float(norm(torch.stack([predicted[5][k]-history[5][k] for k in history[0]]))/norm(torch.stack([history[5][k]-history[4][k] for k in history[0]])))
            trial['gram']=max(float(norm(a@a.T-r@r.T)/norm(a@a.T)) for k in model[1] for a,r in zip(model[1][k],recovered[k]))
            for name,w in history[0].items():
                for row,axes,h in dimensions(name,model,w,gradients):
                    row=dict(seed=seed,**row)
                    if head_writer is None:
                        head_writer=csv.DictWriter(out,fieldnames=row.keys())
                        head_writer.writeheader()
                    head_writer.writerow(row)
                    if name=='1v0' and row['step']==3:
                        alternate=compatible_twin(model,name,w,axes,h)
                        twin,twin_end=simulate(alternate,batches[:4])
                        _,ref_end=simulate(model,batches[:4])
                        trial['prefix_gap']=max(record_gap(a,b) for a,b in zip(twin[:4],history[:4]))
                        trial['next_gap']=float(norm(twin[4][name]-history[4][name])/norm(history[4][name]-history[3][name]))
                        trial['logit_gap']=float(norm(forward(*ref_end,query)-forward(*twin_end,query)))
            if trial_writer is None:
                trial_writer=csv.DictWriter(trials,fieldnames=trial.keys())
                trial_writer.writeheader()
            trial_writer.writerow(trial)


if __name__=='__main__':
    experiment()
