"""SmolLM2-135M in float64. No hidden float32 casts in the forward pass."""
from pathlib import Path
import os

import torch
import torch.nn.functional as F
import numpy as np
from scipy.optimize import least_squares
from safetensors.torch import load_file
from tokenizers import Tokenizer

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
revision = '93efa2f097d58c2a74874c7e644dbc9b0cee75a2'
hub = Path(os.getenv("HUB", Path.home()/'.cache/huggingface/hub'))
root = hub/'models--HuggingFaceTB--SmolLM2-135M'/'snapshots'/revision
EMBED = 'model.embed_tokens.weight'
NORM = 'model.norm.weight'
LAYERS = 30


def layer(i):
    return f'model.layers.{i}.'


def key(i, what):
    return layer(i) + 'self_attn.' + what + '_proj.weight'


def planes(values, heads=3):
    return values[:, None, None, :].expand(3, heads, 2, 32).reshape(-1, 1)


def balance(q, k):
    query = q.reshape(3, 3, 2, 32, -1).square().sum((1, 2, 4))/3
    keys = k.reshape(3, 2, 32, -1).square().sum((1, 3))
    ratio = (query / keys).sqrt()
    return q/planes(ratio.sqrt()), k*planes(ratio.sqrt(), 1), ratio


def rotate(x):
    theta = 100000.0**(-torch.arange(32, dtype=x.dtype)/32.)
    angle = torch.arange(x.size(1))[:, None, None, None]*theta
    c, s = angle.cos(), angle.sin()
    a, b = x.unbind(-2)
    return torch.stack((a*c-b*s, a*s+b*c), -2)


def project(x, weight):
    return rotate(F.linear(x, weight).reshape(*x.shape[:2], 3, -1, 2, 32))


def attention(x, q, k):
    a, b = project(x, q).flatten(-2), project(x, k).flatten(-2)
    scores = torch.einsum('ntghc,njgc->nghtj', a, b.squeeze(3))/8
    mask = torch.ones(x.size(1), x.size(1), dtype=torch.bool).triu(1)
    return scores.masked_fill(mask, -torch.inf).log_softmax(-1)


def indices(t):
    return torch.tril_indices(t, t-1, offset=-1)


def odds(logp):
    i, j = indices(logp.size(-1))
    # Each query compared to key zero, for every other visible key (including self).
    return (logp[..., i, j+1]-logp[..., i, 0]).transpose(0, 1).flatten(1)


def contrast(x, q, k):
    return odds(attention(x, q, k))


def pair(x, q, k):
    a, b = project(x, q), project(x, k)
    i, j = indices(x.size(1))
    diff = b[:, j+1]-b[:, :1]
    return (a[:, i]*diff).sum(-2).permute(2, 0, 3, 1, 4).flatten(1, 3)/8


def design(x, q, k, c, d, eta):
    base = (pair(x, q, k)+eta**2*pair(x, c, d)).sum(-1)
    matrix = -eta*torch.cat((pair(x, q, d), pair(x, c, k)), -1)
    return base, matrix


def fit(matrix, target):
    answers = []
    for a, b in zip(matrix.numpy(), target.numpy()):
        # Rescale for the small diagnostic step. Unit row weights throughout.
        norm = np.linalg.norm(a)
        left, right = np.split(a/norm, 2, axis=1)
        def residual(z):
            return left @ np.exp(z) + right @ np.exp(-z) - b/norm
        def jac(z):
            return left*np.exp(z) - right*np.exp(-z)
        solution = least_squares(residual, np.zeros(32), jac=jac, xtol=2e-14,
                                ftol=2e-14, gtol=None, x_scale='jac', max_nfev=60)
        if not solution.success:
            print("iteration limit", solution.cost, flush=True)
        answers.append(solution.x)
    return torch.tensor(np.stack(answers))


def rms(x, weight):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True)+1e-5) * weight


class Model:
    def __init__(self, weights=None):
        self.w = (weights if weights is not None else
                  {k: v.double() for k, v in load_file(str(root/'model.safetensors')).items()})
        assert len(self.w) == 272

    def inputs(self, hidden, i):
        return rms(hidden, self.w[layer(i)+'input_layernorm.weight'])

    def finish(self, hidden, i, attention_output):
        stream = hidden + F.linear(attention_output, self.w[key(i, 'o')])
        post = rms(stream, self.w[layer(i)+'post_attention_layernorm.weight'])
        def mlp(which, x):
            return F.linear(x, self.w[layer(i)+'mlp.'+which+'_proj.weight'])
        return stream + mlp('down', F.silu(mlp('gate', post))*mlp('up', post))

    def block(self, hidden, i, record=None):
        x = self.inputs(hidden, i)
        logp = attention(x, self.w[key(i, 'q')], self.w[key(i, 'k')])
        if record is not None:
            record.append(odds(logp))
        v = F.linear(x, self.w[key(i, 'v')]).reshape(*x.shape[:2], 3, 64)
        weighted = torch.einsum('nghtj,njgc->ntghc', logp.exp(), v).flatten(2)
        return self.finish(hidden, i, weighted)

    def forward(self, tokens, record=None, stop=None):
        hidden = self.w[EMBED][tokens]
        for i in range(LAYERS if stop is None else stop):
            hidden = self.block(hidden, i, record)
        if stop is not None:
            return hidden
        return F.linear(rms(hidden, self.w[NORM]), self.w[EMBED])

    def gradient(self, tokens):
        weights = list(self.w.values())
        for w in weights:
            w.requires_grad_(True)
        logits = self.forward(tokens[:, :-1])
        loss = F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten())
        gradients = torch.autograd.grad(loss, weights)
        for w in weights:
            w.requires_grad_(False)
        return loss.item(), dict(zip(self.w, gradients))

    def advance(self, gradient, eta):
        # Rebind instead of mutating because the reference shares unchanged tensors.
        self.w = {k: w-eta*gradient[k] for k, w in self.w.items()}

    def balanced(self):
        ref = Model(dict(self.w))
        ratios = []
        for i in range(LAYERS):
            q, k = key(i, 'q'), key(i, 'k')
            ref.w[q], ref.w[k], ratio = balance(self.w[q], self.w[k])
            ratios.append(ratio)
        return ref, torch.stack(ratios).log()


def strings():
    tokenizer = Tokenizer.from_file(str(root/'tokenizer.json'))
    sentences = [
        "A short walk along the river led the children to an old stone bridge just beyond the forest.",
        "A telescope collects light from far away stars and directs it into a small camera for recording.",
        "How do birds know which direction to travel when the days get shorter in autumn?",
        "The first step in baking a loaf of bread is to mix the flour and yeast with water.",
        "Rain fell on the roof all night and by morning the whole garden was bright green.",
        "Why does a metal spoon feel colder than a wooden spoon at the same room temperature?",
        "Before we make the next measurement we should check the temperature of the water again.",
        "A reliable way to sort this list of numbers is to compare each item with its neighbors."
    ]
    return torch.tensor([tokenizer.encode(s).ids[:12] for s in sentences])
