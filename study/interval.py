"""Target-dependent lower bound for an AdamW continuation."""
import math
import json
from pathlib import Path
import sys
import torch
import torch.nn.functional as F

from smol import Model, strings, key
from switch import adaptive, turn
from fp32 import texts


def contraction(u, g, angle):
    derivative = -turn(u, angle)*adaptive(turn(g, angle), False)
    return derivative.reshape(3, -1, 2, 32, g.size(1)).sum((1, 2, 4))


def rotate_planes(w, angles):
    a, b = w.reshape(3, -1, 2, 32, w.size(1)).unbind(2)
    c, s = angles.cos()[:, None, :, None], angles.sin()[:, None, :, None]
    return torch.stack((a*c-b*s, a*s+b*c), 2).reshape_as(w)


def width(g, u):
    grid = torch.arange(32)*math.pi/64
    score = torch.zeros(32, 30, 3, 32)
    for i in range(30):
        for side in ('q', 'k'):
            name = key(i, side)
            for j, angle in enumerate(grid):
                score[j, i] += contraction(u[name], g[name], float(angle))
    hi, arg_hi = score.max(0)
    lo, arg_lo = score.min(0)
    return float((hi-lo).sum()), grid[arg_lo], grid[arg_hi]


def attainment(ref, angles, train, evaluation):
    rotated = Model(dict(ref.w))
    for i in range(30):
        for side in ('q', 'k'):
            name = key(i, side)
            rotated.w[name] = rotate_planes(ref.w[name], angles[i])
    g = rotated.gradient(train)[1]
    def loss(model):
        logits = model.forward(evaluation[:, :-1])
        return float(F.cross_entropy(logits.flatten(0, 1), evaluation[:, 1:].flatten()))
    values = [loss(rotated)]
    for eta in [1e-5, 1e-6]:
        after = Model(dict(rotated.w))
        for name, grad in g.items():
            after.w[name] = rotated.w[name]*(1-eta*.01)-eta*adaptive(grad, False)
        values.append(loss(after))
        del after
    return values


def run(trial):
    ref = Model()
    sentences, evaluation = texts()
    for batch in (sentences[trial:trial+1], strings()[2:3], strings()[3:4]):
        ref.advance(ref.gradient(batch)[1], .0001)
    train = strings()[4:5]
    rate, low, high = width(ref.gradient(train)[1], ref.gradient(evaluation)[1])
    y = attainment(ref, low, train, evaluation)
    z = attainment(ref, high, train, evaluation)
    report = dict(trial=trial, low=y, high=z, gap_rate=rate,
                  ratios=[(z[i]-y[i])/(eta*rate) for i, eta in [(1, 1e-5), (2, 1e-6)]])
    print(report, flush=True)
    Path(f'range{trial}.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    for index in sys.argv[1:]:
        run(int(index))
