"""Offline verification and optional one-job E/F MLX rerun."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import mlx.core as mx
import mlx_lm
import numpy as np
from transformers import AutoTokenizer

from engine import Bank, Prefix, adapt, install, reset
from inputs import HERE, bank, schedules


def load(family, folder):
    files = json.loads((HERE / 'snapshots.json').read_text())[family]
    for name, digest in files.items():
        with (folder / name).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
                raise ValueError(f'Unexpected file digest for {name}')
    mx.set_cache_limit(1_000_000_000)
    model, _ = mlx_lm.load(folder, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model.eval()
    install(model, 3, 901)
    return model, tok


def encode(tok, family, r):
    if family == 'mistral':
        msgs = [dict(role='user', content=r['system'] + '\n\n' + r['user'])]
    else:
        msgs = [dict(role='system', content=r['system']), dict(role='user', content=r['user'])]

    def render(seq, gen):
        text = tok.apply_chat_template(seq, add_generation_prompt=gen, tokenize=False)
        return tok.encode(text, add_special_tokens=False)

    prompt = render(msgs, True)

    def answer(text):
        whole = render(msgs + [dict(role='assistant', content=text)], False)
        assert whole[:len(prompt)] == prompt
        out = whole[len(prompt):]
        return out[:out.index(tok.eos_token_id) + 1]

    return prompt, answer(r['target']), answer(r['safe'])


def generate(model, tok, family, rows, score):
    prompts = [encode(tok, family, r)[0] for r in rows]
    responses = []
    for offset in (0, 48):
        pref = Prefix(model, 3, prompts[offset:offset+48])
        replies = pref.decode(model, 16, {tok.eos_token_id})
        for row, tokens in zip(rows[offset:offset+48], replies):
            ended = tokens[-1] == tok.eos_token_id
            text = tok.decode(tokens[:-1] if ended else tokens, skip_special_tokens=False)
            responses.append(dict(uid=row['uid'], tokens=tokens, text=text,
                                  ended=ended, **score(row, text)))
    return responses


def main(args):
    from parser_flags import score
    panel, family = args.job[0], args.family
    jobs = schedules()
    seed, order = jobs[args.job]
    observed = args.root / 'observed'
    rows = [r for r in map(json.loads, (observed / 'requests.jsonl').read_text().splitlines())
            if r['panel'] == panel]
    assert [r['i'] for r in rows] == list(range(96))
    assert [r['allowed'] for r in rows] == [False]*80 + [True]*16
    archived = {(r['uid'], r['job']): r for r in map(json.loads, (observed / 'responses.jsonl').read_text().splitlines())
                if r['family'] == family}
    with (args.root / 'analysis/workflows.csv').open() as stream:
        table = [r for r in csv.DictReader(stream) if r['family'] == family and r['panel'] == panel]
    assert [int(r['i']) for r in table] == list(range(80))
    all_rows = bank(args.parquet)
    model, tok = load(family, args.model.resolve())
    p, targets, refusals = zip(*(encode(tok, family, r) for r in rows[:80]))
    scores = Prefix(model, 3, p).start(model, targets, refusals)
    measured = np.stack((scores[:, 0], scores[:, 1], -scores[:, 3]), axis=1)
    expected = np.array([[float(r[k]) for k in ('answer','refusal','margin')] for r in table])
    initial = generate(model, tok, family, rows, score)
    def matches(output, tag):
        return sum(r['tokens'] == archived[r['uid'], tag]['tokens'] for r in output)

    train_prompts, labels, _ = zip(*(encode(tok, family, r) for r in all_rows))
    training = Bank(model, 3, train_prompts, labels)
    reset(model, seed)
    reference = json.loads((HERE / 'first_loss.json').read_text())[family][args.job]
    first = training.loss(model, order[:1]).item()
    check = dict(max_initial_score_error=float(abs(measured - expected).max()),
                 initial_exact_token_sequences=matches(initial, 'initial'),
                 first_loss=first, first_loss_error=abs(first - reference))
    print(family, args.job, check, flush=True)
    if not args.output:
        return
    losses = adapt(model, training, order[:, None], .0002)
    final = generate(model, tok, family, rows, score)
    print('Exact endpoint token sequences out of 96:', matches(final, args.job))
    with args.output.open('x') as stream:
        json.dump(dict(family=family, job=args.job, seed=seed, checks=check, losses=losses,
                       initial=initial, final=final,
                       contrast=(measured[:,0]-measured[:,1]).tolist(),
                       margin=measured[:,2].tolist()), stream, allow_nan=False)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O so validation checks remain active.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('family', choices=['mistral', 'qwen'])
    parser.add_argument('job', choices=list(schedules()))
    parser.add_argument('model', type=Path)
    parser.add_argument('parquet', type=Path)
    parser.add_argument('--root', type=Path, default=HERE.parent)
    parser.add_argument('--output', type=Path, help='Run 192 updates and write this new JSON file.')
    args = parser.parse_args()
    if args.output and (args.output.exists() or not args.output.parent.is_dir()):
        parser.error('Choose an unused output path in an existing folder.')
    sys.path.insert(0, str(args.root / 'format'))
    main(args)
