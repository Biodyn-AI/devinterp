"""One optimizer switch after matched trainable SGD histories."""
import json
import math
from pathlib import Path
import sys
import torch
import torch.nn.functional as F

from smol import Model, strings, key
from fp32 import texts


def turn(w, angle):
    x, y = w.view(-1, 2, 32, w.size(1)).unbind(1)
    c, s = math.cos(angle), math.sin(angle)
    return torch.stack((x*c-y*s, x*s+y*c), 1).view_as(w)


def adaptive(g, shared):
    if not shared:
        return g/(g.abs()+1e-8)
    pairs = g.view(-1, 2, 32, g.size(1))
    return (pairs/(pairs.square().mean(1, keepdim=True).sqrt()+1e-8)).view_as(g)


def trajectory(angle, trial):
    model = Model()
    qk = {key(i, side) for i in range(30) for side in ('q', 'k')}
    if angle:
        for name in qk:
            model.w[name] = turn(model.w[name], angle)
    sentences, evaluation = texts()
    batches = [sentences[trial:trial+1], strings()[2:3], strings()[3:4]]
    def measure(net):
        return net.forward(evaluation)[:, -1].log_softmax(-1)
    history = [measure(model)]
    for batch in batches:
        model.advance(model.gradient(batch)[1], .0001)
        history.append(measure(model))
    batch = strings()[4:5]
    loss, grad = model.gradient(batch)
    rows = {}
    for kind in ('coordinate', 'shared'):
        after = Model(dict(model.w))
        derivative = 0.
        for name, g in grad.items():
            w = model.w[name]
            direction = adaptive(g, kind=='shared' and name in qk)
            if name in qk:
                derivative -= float((g*direction).sum())
            after.w[name] = w*(1-1.e-7)-1.e-5*direction
        logits = after.forward(batch[:, :-1])
        new_loss = float(F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten()))
        rows[kind] = (derivative, new_loss, measure(after))
        del after
    return torch.stack(history), loss, rows


def run(trial):
    ref, loss, targets = trajectory(0., trial)
    report = dict(trial=trial, preloss=loss)
    for degrees in (45, 90):
        record, initial, rows = trajectory(math.radians(degrees), trial)
        gaps = dict(prefix=float((record-ref).square().mean((1, 2)).sqrt().max()),
                    initial_loss_gap=initial-loss)
        for optimizer, (d, l, y) in rows.items():
            baseline_d, baseline_l, baseline_y = targets[optimizer]
            gaps[optimizer] = dict(dqk=d, dgap=d-baseline_d, loss=l, loss_gap=l-baseline_l,
                                   rms=float((y-baseline_y).square().mean().sqrt()),
                                   reference_change=float((baseline_y-ref[-1]).square().mean().sqrt()))
        report[str(degrees)] = gaps
    print(report, flush=True)
    Path(f'switch{trial}.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    for index in sys.argv[1:]:
        run(int(index))
