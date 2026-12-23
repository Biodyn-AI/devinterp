"""Final vocabulary log ratios and all-layer sensitivity on SmolLM2."""
import time
from pathlib import Path
import torch
import torch.nn.functional as F

from smol import Model, EMBED, NORM, LAYERS, key, planes, rms, project, strings
from run import ETA, probe_ids


def readouts(train, seed):
    excluded = torch.cat((train.flatten(), probe_ids(train, seed)[0].flatten()))
    ids = torch.arange(64, 49152)
    free = ids[~torch.isin(ids, excluded)]
    gen = torch.Generator().manual_seed(seed+5000)
    return torch.cat((probe_ids(train, seed)[0][0, :1], free[torch.randperm(len(free), generator=gen)[:90]]))


def outputs(model, probes, tokens):
    # Differences are exact log odds, no full-vocabulary softmax necessary.
    hidden = model.forward(probes, stop=LAYERS)
    logits = F.linear(rms(hidden[:, -1], model.w[NORM]), model.w[EMBED][tokens])
    return (logits[:, 1:]-logits[:, :1]).flatten()


def predicted(central, gradients, coeff):
    # central supplies all non-Q/K weights at the point of differentiation.
    model = Model(dict(central.w))
    for i in range(LAYERS):
        q, k = key(i, 'q'), key(i, 'k')
        model.w[q] = model.w[q]-ETA*gradients[q]*planes(coeff[0, i])
        model.w[k] = model.w[k]-ETA*gradients[k]*planes(coeff[1, i], 1)
    return model


def linearize(central, grad, probes, tokens, coeff, verbose=False):
    """Rows are (probe, vocabulary contrast), columns (side, layer, group, plane).

    Form a separate differentiable graph per layer. Batch the independent
    probes, then propagate a bank of vocabulary cotangents with vmap. Only the
    final score-gradient contraction needs the per-plane parameter responses.
    """
    model = predicted(central, grad, coeff)
    hidden = [model.w[EMBED][probes]]
    for i in range(LAYERS):
        hidden.append(model.block(hidden[-1], i))
    def head(x):
        return rms(x, model.w[NORM])
    difference = model.w[EMBED][tokens[1:]]-model.w[EMBED][tokens[0]]
    bank = difference[:, None, :].expand(-1, len(probes), -1)
    pullback = torch.func.vjp(head, hidden[-1][:, -1])[1]
    bank = torch.vmap(pullback)(bank)[0]
    bank = F.pad(bank[:, :, None], (0, 0, probes.size(1)-1, 0))
    jac = torch.empty(len(probes), len(tokens)-1, 2, LAYERS, 3, 32)
    # A dummy additive score perturbation suffices to read the score adjoint.
    t = probes.size(1)
    additive = torch.zeros(len(probes), 3, 3, t, t)
    for i in reversed(range(LAYERS)):
        q, k = key(i, 'q'), key(i, 'k')
        def block(h, offset):
            x = model.inputs(h, i)
            a = project(x, model.w[q]).flatten(-2)
            b = project(x, model.w[k]).flatten(-2)
            v = F.linear(x, model.w[key(i, 'v')]).reshape(*x.shape[:2], 3, 64)
            scores = torch.einsum('ntghc,njgc->nghtj', a, b.squeeze(3))/8 + offset
            p = scores.masked_fill(torch.ones(t, t, dtype=torch.bool).triu(1), -torch.inf).log_softmax(-1).exp()
            weighted = torch.einsum('nghtj,njgc->ntghc', p, v).flatten(2)
            return model.finish(h, i, weighted)
        pullback = torch.func.vjp(block, hidden[i], additive)[1]
        bank, scores = torch.vmap(pullback)(bank)
        x = model.inputs(hidden[i], i)
        for side, (left, right) in enumerate(((grad[q], model.w[k]), (model.w[q], grad[k]))):
            a, b = project(x, left), project(x, right).squeeze(3)
            terms = torch.einsum('ntghcm,njgcm->nghtjm', a, b)
            jac[:, :, side, i] = (-ETA/8)*torch.einsum('rnghtj,nghtjm->nrgm', scores, terms)
        if verbose and i%5==0:
            print('remaining layers', i, 'time', time.monotonic(), flush=True)
    return jac.flatten(0, 1).flatten(1)


if __name__ == '__main__':
    import sys
    torch.set_num_threads(3)
    trial = int(sys.argv[1])
    train = strings()[trial:trial+1]
    ref = Model().balanced()[0]
    grad = ref.gradient(train)[1]
    probes = probe_ids(train, 12071+trial)[0]
    tokens = readouts(train, 12071+trial)
    print('start', time.monotonic(), flush=True)
    jacobian = linearize(ref, grad, probes, tokens, torch.zeros(2, 30, 3, 32), True)
    torch.save(jacobian, f'jac{trial}.pt')
    print('singular values', time.monotonic(), flush=True)
    sv = torch.linalg.svdvals(jacobian)
    print('rank', int((sv>sv[0]*1.e-12).sum()), sv[:1], sv[-1:], time.monotonic())
    Path(f'spectrum{trial}.txt').write_text(''.join(f'{v:.16e}\n' for v in sv))
