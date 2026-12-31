"""Rescore the eight passive closed-loop comparisons from saved logit arrays."""
from pathlib import Path
import csv
import numpy as np

HERE = Path(__file__).resolve().parent
PANELS = range(32, 40)
METHODS = ('direction', 'weight', 'last', 'second', 'zero', 'hold', 'full')


def compare(start, truth, candidate):
    assert np.isfinite(candidate).all()
    # Double precision preserves differences of recorded single precision logits.
    delta = candidate.astype('d') - truth.astype('d')
    mae = abs(delta - delta.mean(-1, keepdims=True)).mean()
    target = truth.argmax(-1)
    mismatch = target != candidate.argmax(-1)
    match = ~mismatch.any(0)
    # First transition runs from end of observation to the first future reading.
    choice = np.vstack((start.argmax(-1), target))
    changes = (np.diff(choice, axis=0) != 0).sum(0)
    repeated = changes >= 2
    margin = np.diff(np.sort(truth, axis=-1)[..., -2:], axis=-1).squeeze(-1)
    return dict(mae=mae, paths=match.sum(), end=(~mismatch[-1]).sum(),
                robust_reads=(margin >= 0.1).sum(), robust_errors=((margin >= 0.1) & mismatch).sum(),
                wrong=mismatch.sum(), changed=(changes > 0).sum(),
                repeated=repeated.sum(), repeat_hits=(repeated & match).sum())


def score_panel(i):
    with np.load(HERE / f'panel{i}.npz') as panel:
        truth, start, n = panel['full'], panel['start'], int(panel['n'])
        assert truth.shape == (13, 16, 4) and start.shape == (16, 4)
        assert np.isfinite(start).all() and n == 14067712
        assert np.all(np.diff(np.sort(start, axis=-1)[..., -2:], axis=-1) > 0)
        assert np.unique(panel['labels']).size == 4
        for name in METHODS:
            accepted = 0
            if name == 'hold':
                logits = np.broadcast_to(start, truth.shape)
            else:
                logits = panel[name]
                loss = panel[name + '_loss']
                assert logits.shape == truth.shape and loss.shape == (13,)
                assert np.isfinite(loss).all() and loss[0] == panel['full_loss'][0]
                accepted = int(panel[name + '_accepted'])
                assert 0 <= accepted <= n
            assert np.all(np.diff(np.sort(logits, axis=-1)[..., -2:], axis=-1) > 0)
            yield dict(panel=i, task=['News', 'DBpedia'][i % 2], method=name, n=n,
                       accepted=accepted, **compare(start, truth, logits))


def main():
    rows = [r for i in PANELS for r in score_panel(i)]
    with (HERE / 'scores.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    errors = {}
    for method in METHODS:
        selected = [r for r in rows if r['method'] == method]
        errors[method] = np.array([r['mae'] for r in selected])
        totals = {key: int(sum(r[key] for r in selected)) for key in selected[0]
                  if key not in ('panel', 'task', 'method', 'mae')}
        print(method, 'mean MAE', errors[method].mean(), totals)
        if method in ('direction', 'weight'):
            print('Accepted fraction', totals['accepted'] / totals['n'])
    for task, indices in [('News', slice(0, None, 2)), ('DBpedia', slice(1, None, 2))]:
        print(task, 'MAE', {name: x[indices].mean() for name, x in errors.items()})
    print('Panel MAE, direction / weights / last')
    for i, *values in zip(PANELS, errors['direction'], errors['weight'], errors['last']):
        print(i, *values)
    for name in ('weight', 'last'):
        wins = (errors['direction'] < errors[name]).sum()
        ratio = errors['direction'].mean() / errors[name].mean()
        print('Direction vs', name, 'wins', wins, 'ratio', ratio, 'gate', wins >= 7 and ratio < 1)


if __name__ == '__main__':
    main()
