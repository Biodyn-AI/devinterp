"""Final-only fitting. Unit prior, common damping schedule, no training-state inputs."""
import json
from pathlib import Path
import sys
import time

import torch

from smol import Model, strings
from run import ETA, probe_ids, forecast_start, prediction
from final import readouts, linearize, predicted, outputs


def coefficients(z):
    return torch.stack(((-z).exp(), z.exp())).reshape(2, 30, 3, 32)


def invert(obs, target, matrix, trace, floor, refresh=None):
    """Damped Gauss-Newton on the true finite-step objective, reusing derivatives."""
    z = torch.zeros(matrix.size(1)//2)
    responses = obs(z)-target
    damping = 1e-5
    for step in range(20):
        if refresh is not None and step in (4, 9, 14):
            matrix = refresh(z)
        q, k = matrix.chunk(2, dim=1)
        derivative = k*z.exp()-q*(-z).exp()
        gram = derivative.T@derivative
        gram.diagonal().add_(damping**2)
        rhs = -derivative.T@responses - floor**2*z
        delta = torch.cholesky_solve(rhs[:, None], torch.linalg.cholesky(gram)).flatten()
        candidate = (z+delta).clamp(-1.5, 1.5)
        residual = obs(candidate)-target
        better = residual.square().sum()+floor**2*candidate.square().sum() < (
            responses.square().sum()+floor**2*z.square().sum())
        if better:
            z, responses = candidate, residual
        trace.append(dict(step=step, damping=damping, norm=float(responses.norm()),
                          step_norm=float(delta.norm()), accept=bool(better)))
        print(step, float(responses.norm()), float(delta.norm()), bool(better), flush=True)
        if delta.norm() < 1e-8:
            break
        damping = max(damping/5 if better else damping*3, floor)
    return z


def run(trial):
    torch.set_num_threads(3)
    train = strings()[trial:trial+1]
    ref, true_log = Model().balanced()
    gradients = ref.gradient(train)[1]
    updated = Model(dict(ref.w))
    updated.advance(gradients, ETA)
    for i in range(30):
        for side in ['q', 'k']:
            name = f'model.layers.{i}.self_attn.{side}_proj.weight'
            updated.w[name] = ref.w[name]
    probes = probe_ids(train, 12071+trial)[0]
    tokens = readouts(train, 12071+trial)
    actual = Model()
    actual.advance(actual.gradient(train)[1], ETA)
    target = outputs(actual, probes, tokens)
    truth = {}
    for t in range(1, 5):
        if t in (1, 2, 4):
            truth[t] = actual.forward(strings()[6:])[:, -1]
        if t < 4:
            actual.advance(actual.gradient(strings()[t+1:t+2])[1], ETA)
    del actual

    def obs(z):
        return outputs(predicted(updated, gradients, coefficients(z)), probes, tokens)

    def evaluate(z):
        fitted = z.view_as(true_log)
        model = forecast_start(updated, ref, gradients, fitted)
        errors = (fitted-true_log).abs()
        return dict(median=float(errors.median()), rms=float(errors.square().mean().sqrt()),
                    maximum=float(errors.max()), forecast=prediction(model, strings(), truth))

    print('start', time.monotonic())
    initial = torch.zeros(2880)
    report = dict(trial=trial, discrepancy=float((obs(true_log.flatten())-target).abs().max()),
                  baseline_norm=float((obs(initial)-target).norm()))
    print(report)
    def refresh(z):
        return linearize(updated, gradients, probes, tokens, coefficients(z))
    matrix = refresh(initial)
    print('initial matrix', time.monotonic())
    for name in ('rounded', 'double'):
        floor = 1e-6 if name=='rounded' else 1e-12
        record = target.float().double() if name=='rounded' else target
        trace = []
        estimate = invert(obs, record, matrix, trace, floor, refresh if name=='double' else None)
        report[name] = evaluate(estimate)
        print(name, report[name], time.monotonic(), flush=True)
        report[name]['record_error'] = float((record-target).norm())
        report[name]['trace'] = trace
        Path(f'output{trial}.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    run(int(sys.argv[1]))
