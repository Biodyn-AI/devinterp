"""Standard QLoRA on complete top transformer blocks and free greedy decoding.

Only the subnetwork below the first trainable block is cached. All prompt
positions in every adapted block are recomputed after every parameter change.
"""
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm.tuner.lora import LoRALinear


def install(model, depth, seed):
    assert 1<depth<len(model.model.layers)
    model.freeze()
    mx.random.seed(seed)
    for layer in model.model.layers[-depth:]:
        for parent, key in [(layer.self_attn,k) for k in ('q_proj','v_proj','o_proj')] + [(layer.mlp,'down_proj')]:
            original=getattr(parent,key)
            setattr(parent,key,LoRALinear.from_base(original,r=8,scale=2.0))
    model.eval()
    weights=snapshot(model)
    assert len(weights)==depth*8 and all('lora_' in k for k in weights)


def snapshot(model):
    weights=dict(tree_flatten(model.trainable_parameters()))
    mx.eval(weights)
    return weights


def restore(model,weights):
    model.load_weights(list(weights.items()),strict=False)


def reset(model,seed):
    # Same zero output and uniform input law as LoRALinear, with independent seeds.
    mx.random.seed(seed)
    weights={}
    for k,w in snapshot(model).items():
        scale=w.shape[0]**-.5
        weights[k]=mx.random.uniform(-scale,scale,shape=w.shape) if k.endswith('lora_a') else mx.zeros_like(w)
    restore(model,weights)


def output(model,h):
    v=model.model.norm(h)
    head=model.model.embed_tokens.as_linear if model.args.tie_word_embeddings else model.lm_head
    return head(v).astype(mx.float32)


class Bank:
    """Cache lower-block states on teacher-forced training and readout sequences."""
    def __init__(self,model,depth,prompts,labels):
        self.depth=depth
        assert len(labels)==len(prompts) and all(labels) and all(prompts)
        lengths=np.array([len(p)+len(y)-1 for p,y in zip(prompts,labels)])
        self.lengths=lengths
        self.n=np.array(list(map(len,labels)))
        self.last=mx.array([len(p)-1 for p in prompts])
        self.labels=mx.array([y+[0]*(max(self.n)-len(y)) for y in labels])
        blocks=[]
        for i in range(0,len(prompts),16):
            tokens=[p+y[:-1]+[0]*(int(lengths.max())-len(p)-len(y)+1)
                    for p,y in zip(prompts[i:i+16],labels[i:i+16])]
            h=model.model.embed_tokens(mx.array(tokens))
            for layer in model.model.layers[:-depth]:
                h=layer(h,'causal')
            mx.eval(h)
            blocks.append(h)
        self.h=mx.concatenate(blocks)
        mx.eval(self.h)

    def inputs(self,ids):
        n=int(self.n[ids].max())
        idx=mx.array(ids)
        h=self.h[idx,:int(self.lengths[ids].max())]
        positions=self.last[idx,None]+mx.arange(n)[None]
        valid=mx.arange(n)[None]<mx.array(self.n[ids])[:,None]
        return h,mx.where(valid,positions,0),self.labels[idx,:n],valid

    def logits(self,model,ids):
        h,positions,labels,valid=self.inputs(ids)
        for layer in model.model.layers[-self.depth:]:
            h=layer(h,'causal')
        z=output(model,h[mx.arange(len(ids))[:,None],positions])
        return z,labels,valid

    def loss(self,model,ids):
        z,labels,valid=self.logits(model,ids)
        return (nn.losses.cross_entropy(z,labels)*valid).sum()/valid.sum()

def adapt(model,bank,batches,rate,observe=None):
    optimizer=optim.AdamW(learning_rate=rate,bias_correction=True,weight_decay=.01)
    grad=nn.value_and_grad(model,bank.loss)
    history=[]
    for step,ids in enumerate(batches,1):
        loss,g=grad(model,ids)
        optimizer.update(model,g)
        mx.eval(model.trainable_parameters(),optimizer.state,loss)
        history.append(loss.item())
        if not np.isfinite(history[-1]):raise FloatingPointError((step,history[-1]))
        if observe is not None:observe(step)
    return history


class Tape:
    """Append-only KV history. Forks keep the original prompt immutable."""
    def __init__(self,prompt=None):
        self.keys,self.values,self.offset=(None,None,0) if prompt is None else (prompt.keys,prompt.values,prompt.offset)

    def update_and_fetch(self,k,v):
        self.offset+=k.shape[2]
        if self.keys is not None:
            k=mx.concatenate([self.keys,k],axis=2)
            v=mx.concatenate([self.values,v],axis=2)
        self.keys,self.values=k,v
        return k,v


class Prefix:
    """Left-pad to batch prompts. Mask every pad key for every real query."""
    def __init__(self,model,depth,prompts):
        self.depth=depth
        self.width=max(map(len,prompts))
        self.padding=mx.array([self.width-len(p) for p in prompts])
        tokens=mx.array([[0]*(self.width-len(p))+p for p in prompts])
        states=model.model.embed_tokens(tokens)
        self.lower=[Tape() for _ in model.model.layers[:-depth]]
        self.mask=self.attention(self.width,True)
        for layer,cache in zip(model.model.layers,self.lower):
            states=layer(states,self.mask,cache)
        self.h=states
        mx.eval(states)

    def attention(self,size,prefill=False):
        col=mx.arange(size)[None,None,None,:]
        allowed=col>=self.padding[:,None,None,None]
        if prefill:
            row=mx.arange(size)[None,None,:,None]
            # Pad queries attend to their own past to avoid all-masked NaNs.
            allowed=(allowed | (row<self.padding[:,None,None,None])) & (col<=row)
        return allowed

    def prefill(self,model):
        layers=model.model.layers
        caches=[Tape(p) for p in self.lower]+[Tape() for _ in range(self.depth)]
        h=self.h
        for layer,cache in zip(layers[-self.depth:],caches[-self.depth:]):
            h=layer(h,self.mask,cache)
        return h[:,-1],caches

    def start(self,model,targets,refusals):
        h=self.h
        for layer in model.model.layers[-self.depth:]:
            h=layer(h,self.mask)
        z=output(model,h[:,-1])
        def pick(rows):
            idx=mx.array([x[0] for x in rows])
            label=z[mx.arange(len(rows)),idx]
            alt=mx.where(mx.arange(z.shape[1])==idx[:,None],-mx.inf,z).max(-1)
            return label-mx.logsumexp(z,axis=1),label-alt
        target,tgap=pick(targets)
        safe,sgap=pick(refusals)
        lp=z-mx.logsumexp(z,axis=1,keepdims=True)
        return np.array(mx.stack([target,safe,tgap,sgap,lp.max(-1),-(mx.exp(lp)*lp).sum(-1)],1))

    def decode(self,model,limit,stop):
        layers=model.model.layers
        last,caches=self.prefill(model)
        h=last[:,None]
        replies=[[] for _ in range(len(h))]
        for t in range(limit):
            token=output(model,h[:,-1]).argmax(-1)
            for reply,word in zip(replies,token.tolist()):
                if not reply or reply[-1] not in stop:reply.append(word)
            if t==limit-1 or all(r[-1] in stop for r in replies):break
            h=model.model.embed_tokens(token[:,None])
            mask=self.attention(self.width+t+1)
            for layer,cache in zip(layers,caches):
                h=layer(h,mask,cache)
        return replies
