"""Run from this directory. All groups, no checkpoint or probe selection."""
from pathlib import Path
import json
import sys
import time
import torch

from smol import Model, LAYERS, EMBED, design, fit, key, planes, root, strings

ETA = 1e-4


def scalar(x):
    return float(x.detach())


def relative(x, y):
    return scalar((x-y).norm()/y.norm())


def parity(model, tokens):
    from transformers import LlamaForCausalLM
    hf = LlamaForCausalLM.from_pretrained(str(root), torch_dtype=torch.float32,
                                         local_files_only=True, attn_implementation='eager').eval()
    with torch.no_grad():
        other = hf(tokens, use_cache=False).logits.double()
    here = model.forward(tokens)
    return dict(relative=relative(here, other), max_abs=scalar((here-other).abs().max()),
                top_agree=scalar((here.argmax(-1)==other.argmax(-1)).double().mean()))


def probe_ids(training, seed):
    generator = torch.Generator().manual_seed(seed)
    unused = torch.arange(64, 49152)
    unused = unused[~torch.isin(unused, training)]
    sample = unused[torch.randperm(len(unused), generator=generator)]
    z, x, w = sample[:3]
    short = torch.stack([torch.stack((z, y, x)) for y in sample[3:35]] +
                        [torch.stack((z, w, y)) for y in sample[3:35]])
    return short, sample[35:115].reshape(8, 10)


def gradient_check(ref_grad, train_grad, true_log):
    shared = dict(ref_grad)
    for i, log_scale in enumerate(true_log):
        q, k = key(i, 'q'), key(i, 'k')
        shared[q] = ref_grad[q]/planes((log_scale*.5).exp())
        shared[k] = ref_grad[k]*planes((log_scale*.5).exp(), 1)
    return dict(max_relative=max(relative(shared[k], g) for k, g in train_grad.items()),
                nonzero_tensors=sum(g.count_nonzero().item()>0 for g in train_grad.values()))


def update_layer(model, ref, gradients, i, log_scale):
    q, k = key(i, 'q'), key(i, 'k')
    fq, fk = planes((.5*log_scale).exp()), planes((.5*log_scale).exp(), 1)
    model.w[q] = ref.w[q]*fq-ETA*gradients[q]/fq
    model.w[k] = ref.w[k]/fk-ETA*gradients[k]*fk


def forecast_start(updated_ref, ref, gradients, log_scales):
    model = Model(dict(updated_ref.w))
    for i in range(LAYERS):
        update_layer(model, ref, gradients, i, log_scales[i])
    return model


def recover(updated_ref, ref, gradients, probes, readings, rounded=False):
    # No true state or true hidden inputs enter this routine.
    model = Model(dict(updated_ref.w))
    hidden = model.w[EMBED][probes]
    fitted, spectra = [], []
    for i in range(LAYERS):
        q, k = key(i, 'q'), key(i, 'k')
        base, matrix = design(model.inputs(hidden, i), ref.w[q], ref.w[k],
                              gradients[q], gradients[k], ETA)
        spectra.append(torch.linalg.svdvals(matrix))
        observed = readings[i].float().double() if rounded else readings[i]
        scales = fit(matrix, observed-base)
        fitted.append(scales)
        update_layer(model, ref, gradients, i, scales)
        hidden = model.block(hidden, i)
    return torch.stack(spectra), torch.stack(fitted)


def stats(spectra):
    minimum = spectra[..., -1]
    condition = spectra[..., 0]/minimum
    ranks = (spectra > spectra[..., :1]*64*torch.finfo(spectra.dtype).eps).sum(-1)
    return dict(full=int((ranks==64).sum()), min_rank=int(ranks.min()),
                min_s=scalar(minimum.min()), med_s=scalar(minimum.median()),
                med_cond=scalar(condition.median()), max_cond=scalar(condition.max()))


def prediction(model, sequences, true_outputs):
    rows = []
    for t in range(1, 5):
        if t in (1, 2, 4):
            observed = model.forward(sequences[6:])[:, -1]
            difference = (observed.log_softmax(-1)-true_outputs[t].log_softmax(-1))
            rows.append(dict(step=t, rms=scalar(difference.square().mean().sqrt()),
                             max_abs=scalar(difference.abs().max())))
        if t < 4:
            model.advance(model.gradient(sequences[t+1:t+2])[1], ETA)
    return rows


def run(trial):
    started = time.monotonic()
    report = dict(trial=trial)
    sequences = strings()
    train = sequences[trial:trial+1]
    short, probes = probe_ids(train, 12071+trial)
    actual = Model()
    if trial == 0:
        report['hf32'] = parity(actual, sequences[6:])
    ref, true_log = actual.balanced()
    report['lambdas'] = [scalar(true_log.exp().min()), scalar(true_log.exp().max())]
    report['pre_rel'] = relative(ref.forward(sequences[6:]), actual.forward(sequences[6:]))
    report['loss'], actual_grad = actual.gradient(train)
    _, gradients = ref.gradient(train)
    report['covariance'] = gradient_check(gradients, actual_grad, true_log)
    actual.advance(actual_grad, ETA)
    del actual_grad
    updated = Model(dict(ref.w))
    updated.advance(gradients, ETA)
    print(report, flush=True)
    records = []
    actual.forward(probes, records, stop=LAYERS)
    # Isolate conditioning of the short design with actual post-step inputs.
    hidden = actual.w[EMBED][short]
    short_sv = []
    for i in range(LAYERS):
        q, k = key(i, 'q'), key(i, 'k')
        _, mat = design(actual.inputs(hidden, i), ref.w[q], ref.w[k], gradients[q], gradients[k], ETA)
        short_sv.append(torch.linalg.svdvals(mat.reshape(3, 64, 3, 3, 64)[:, :, 0, 1]))
        hidden = actual.block(hidden, i)
    report['short_design'] = stats(torch.stack(short_sv))
    print(report['short_design'], flush=True)
    truth = {}
    for t in range(1, 5):
        if t in (1, 2, 4):
            truth[t] = actual.forward(sequences[6:])[:, -1]
        if t < 4:
            actual.advance(actual.gradient(sequences[t+1:t+2])[1], ETA)
    del actual
    for name in ['balanced', 'double', 'rounded']:
        if name == 'balanced':
            estimates = torch.zeros_like(true_log)
        else:
            sv, estimates = recover(updated, ref, gradients, probes, records, name=='rounded')
            report[name+'_design'] = stats(sv)
        errors = (estimates-true_log).abs()
        forecast = prediction(forecast_start(updated, ref, gradients, estimates), sequences, truth)
        report[name] = dict(median=scalar(errors.median()), max=scalar(errors.max()),
                            rms=scalar(errors.square().mean().sqrt()),
                            layer_max=errors.flatten(1).amax(1).tolist(), forecast=forecast)
        print(name, report[name]['rms'], report[name]['max'], forecast, flush=True)
    report['seconds'] = time.monotonic()-started
    Path(f'trial{trial}.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    run(int(sys.argv[1]))
