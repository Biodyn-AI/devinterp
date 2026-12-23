"""Finite arithmetic stress test. See FP32_PLAN.md."""
import json
from pathlib import Path
import sys
import torch

from smol import Model, Tokenizer, root, strings, key, planes
from run import ETA, probe_ids
from final import outputs, predicted, linearize, readouts
from inverse import coefficients, invert


def texts():
    train = [
        "At sunrise the fishing boats returned to port with baskets full of fresh fish.",
        "If the train arrives at noon we will have enough time to walk to the gallery.",
        "Water moves from the roots into the leaves through a network of narrow tubes.",
        "The editor decided to move the opening paragraph to the end of the chapter.",
        "Some species of trees keep their leaves through the winter and change them in spring.",
        "Where can we find the list of books that the teacher recommended last week?"
    ]
    evaluation = [
        "What happens to the size of a balloon when the air inside it gets warmer?",
        "The museum closes its main doors to visitors at five every afternoon except on Friday.",
        "An old photograph showed the city before the construction of the railway station.",
        "A good way to remember a new word is to use it in a sentence.",
        "In the morning I like to take the dog for a walk before breakfast.",
        "The team agreed to repeat the experiment using a larger sample of water from the same lake.",
        "To open the window, turn the small handle on the left side of the frame.",
        "After a long day on the road we reached a village just outside the mountains."
    ]
    tokenizer = Tokenizer.from_file(str(root/'tokenizer.json'))
    def encode(sentences):
        return torch.tensor([tokenizer.encode(s).ids[:12] for s in sentences])
    return encode(train), encode(evaluation)


def single(model):
    return Model({k: w.float() for k, w in model.w.items()})


def collapse(matrix):
    return matrix.reshape(matrix.size(0), -1, 32).sum(-1)


def initial(ref, z):
    model = Model(dict(ref.w))
    for i, factors in enumerate(z.reshape(30, 3, 32)):
        q, k = key(i, 'q'), key(i, 'k')
        model.w[q] = model.w[q]*planes((.5*factors).exp())
        model.w[k] = model.w[k]/planes((.5*factors).exp(), 1)
    return single(model)


def trajectory(model, batches, evaluation, eta, probes, tokens):
    def measure():
        return model.forward(evaluation)[:, -1].double().log_softmax(-1)
    observations = [measure()]
    for step, batch in enumerate(batches):
        model.advance(model.gradient(batch)[1], eta)
        if step == 0:
            record = outputs(model, probes, tokens).double()
            observations.append(measure())
    observations.append(measure())
    return record, torch.stack(observations)


def run(trial):
    torch.set_num_threads(3)
    sentences, evaluation = texts()
    train = sentences[trial:trial+1]
    eta = .001 if trial < 6 else .0001
    if trial >= 6:
        train = sentences[trial-6:trial-5]
    batches = [train]+[strings()[i:i+1] for i in (2, 3, 4)]
    seed = 314159+trial
    probes, tokens = probe_ids(train, seed)[0], readouts(train, seed)
    record, truth = trajectory(single(Model()), batches, evaluation, eta, probes, tokens)
    ref, true_log = Model().balanced()
    gradients = ref.gradient(train)[1]
    updated = Model(dict(ref.w))
    updated.advance(gradients, eta)
    for i in range(30):
        for side in ['q', 'k']:
            name = key(i, side)
            updated.w[name] = ref.w[name]
            gradients[name].mul_(eta/ETA)

    def obs(z):
        return outputs(predicted(updated, gradients, coefficients(z)), probes, tokens)

    def rms(x):
        return float(x.square().mean().sqrt())

    zero = torch.zeros(2880)
    report = dict(trial=trial, eta=eta, change=rms(truth[-1]-truth[0]),
                  changed_tokens=int((truth[0].argmax(1)!=truth[-1].argmax(1)).sum()),
                  error_true_scale=rms(obs(true_log.flatten())-record),
                  error_zero=rms(obs(zero)-record))
    print(report, flush=True)
    matrix = linearize(updated, gradients, probes, tokens, coefficients(zero))
    for name in ['balanced', 'groups', 'planes']:
        trace = []
        if name == 'balanced':
            z = zero
        elif name == 'groups':
            z = invert(lambda v: obs(v.repeat_interleave(32)), record, collapse(matrix),
                       trace, 5e-5*32**.5).repeat_interleave(32)
        else:
            z = invert(obs, record, matrix, trace, 5e-5)
        _, guess = trajectory(initial(ref, z), batches, evaluation, eta, probes, tokens)
        report[name] = dict(scale=rms(z-true_log.flatten()), pre=rms(guess[0]-truth[0]),
                            one=rms(guess[1]-truth[1]), four=rms(guess[2]-truth[2]),
                            relative=rms(guess[2]-truth[2])/report['change'],
                            top_errors=int((truth[-1].argmax(1)!=guess[-1].argmax(1)).sum()),
                            prompt_errors=[rms(d) for d in guess[2]-truth[2]])
        print(name, report[name], flush=True)
        report[name]['trace'] = trace
    Path(f'float{trial}.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    for index in sys.argv[1:]:
        run(int(index))
