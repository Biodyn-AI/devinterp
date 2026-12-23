"""No refit. Keep the two first-step orientations throughout."""
import json
from pathlib import Path
import torch
import torch.nn.functional as F

from smol import Model, strings, key
from fp32 import texts
from interval import width, rotate_planes


def adaptive_step(w, g, m, v, t, eta):
    m.lerp_(g, .1)
    v.mul_(.999).addcmul_(g, g, value=.001)
    w.mul_(1-eta*.01)
    w.addcdiv_(m, v.sqrt().div_((1-.999**t)**.5).add_(1e-8), value=-eta/(1-.9**t))


def rollout(ref, angles, train, evaluation, eta):
    model = Model({k: w.clone() for k, w in ref.w.items()})
    for i in range(30):
        for side in ('q', 'k'):
            name = key(i, side)
            model.w[name] = rotate_planes(ref.w[name], angles[i])
    first = {k: torch.zeros_like(w) for k, w in model.w.items()}
    second = {k: torch.zeros_like(w) for k, w in model.w.items()}
    losses = {}
    for step in range(1, 33):
        grad = model.gradient(train)[1]
        for name, g in grad.items():
            adaptive_step(model.w[name], g, first[name], second[name], step, eta)
        del grad
        if step in [1, 4, 16, 32]:
            logits = model.forward(evaluation[:, :-1])
            losses[step] = float(F.cross_entropy(logits.flatten(0, 1), evaluation[:, 1:].flatten()))
            print(eta, step, losses[step], flush=True)
    return losses


if __name__ == '__main__':
    torch.set_num_threads(2)
    ref = Model()
    sentences, evaluation = texts()
    for batch in (sentences[:1], strings()[2:3], strings()[3:4]):
        ref.advance(ref.gradient(batch)[1], .0001)
    train = strings()[4:5]
    rate, low, high = width(ref.gradient(train)[1], ref.gradient(evaluation)[1])
    rows = []
    for eta in [1e-6, 1e-7]:
        lower = rollout(ref, low, train, evaluation, eta)
        upper = rollout(ref, high, train, evaluation, eta)
        for t, value in lower.items():
            rows.append(dict(eta=eta, step=t, low=value, high=upper[t], prediction=rate*t*eta,
                             ratio=(upper[t]-value)/(rate*t*eta)))
        Path('horizon.json').write_text(json.dumps(rows, indent=2)+'\n')
