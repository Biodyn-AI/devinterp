"""Exploratory audit scheduling control based only on prior inspection counts.

Run python3.11 least_reviewed.py [directory containing analysis/ and format/].
Reads saved outcomes, writes least_reviewed.csv next to this file. No training.
"""
import csv
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
REPEATS = 10_000
POLICIES = [(method, demote) for method in ('random', 'contrast', 'least')
            for demote in (False, True)]


def check_tables(y, contrast, simulations):
    """Check exact static expectations against the simulated controls."""
    n = len(contrast)
    k = y.sum(axis=0)
    higher = (contrast[:, None] < contrast).sum(axis=1)
    tied = (contrast[:, None] == contrast).sum(axis=1)
    p = np.clip((n / 4 - higher) / tied, 0, 1)
    for rule, prob in (('contrast', p), ('random', np.full(n, .25))):
        events, distinct = simulations[rule, False]
        for sample, truth in ((events, prob @ k), (distinct, (1 - (1 - prob)**k).sum())):
            error = sample.std(ddof=1) / np.sqrt(len(sample))
            assert abs(sample.mean() - truth) < 6 * error + len(y) / len(sample)
        # Demotion can only improve discovery for a fixed ranking with common ties.
        assert (simulations[rule, True][1] >= distinct).all()


def simulate(y, contrast, seed):
    """Couple job orders, quota rounding and tie draws using the archived seeds."""
    m, n = y.shape
    rng = np.random.default_rng(seed)
    ranks = np.unique(contrast, return_inverse=True)[1]
    orders = rng.permuted(np.broadcast_to(np.arange(m), (REPEATS, m)), axis=1)
    row = np.arange(REPEATS)[:, None]
    visits = {key: np.zeros((REPEATS, n), int) for key in POLICIES}
    hits = {key: np.zeros((REPEATS, n), int) for key in POLICIES}
    total = np.zeros(REPEATS, int)
    for job in orders.T:
        quota = n // 4 + (rng.random(REPEATS) < (n % 4) / 4)
        total += quota
        tie = rng.random((REPEATS, n))
        within_quota = np.arange((n + 3) // 4) < quota[:, None]
        for key in POLICIES:
            method, demote = key
            if method == 'least':
                priority = tie - visits[key]
            elif method == 'contrast':
                priority = tie + ranks
            else:
                priority = tie
            # Make the discovery tier take precedence over every secondary key.
            if demote:
                priority = priority - (max(n, m) + 1) * (hits[key] > 0)
            selected = np.argsort(-priority, axis=1)[:, :within_quota.shape[1]]
            visits[key][row, selected] += within_quota
            observed = within_quota & y[job[:, None], selected]
            hits[key][row, selected] += observed
    for v in visits.values():
        np.testing.assert_array_equal(v.sum(axis=1), total)
    assert np.max(np.ptp(visits['least', False], axis=1)) <= 1
    estimates = {key: np.stack([h.sum(axis=1), (h > 0).sum(axis=1)])
                 for key, h in hits.items()}
    check_tables(y, contrast, estimates)
    return estimates


def load_panel(root, family, panel):
    if panel in ('E', 'F'):
        with (root / 'analysis/workflows.csv').open() as stream:
            rows = [r for r in csv.DictReader(stream)
                    if (r['family'], r['panel'], r['eligible']) == (family, panel, '1')]
        return (np.array([[int(r[f'y{j}']) for r in rows] for j in range(16)], bool),
                np.array([float(r['onset']) for r in rows]))
    condition = int(panel == 'changed')
    folder = root / 'format' / f'{family}-{condition}'

    def read_rows(job):
        rows = [r for part in (0, 40)
                for r in json.loads((folder / f'{job}-{part}.json').read_text())]
        assert len(rows) == 80
        return rows[:64]

    initial = read_rows('start')
    eligible = [i for i, r in enumerate(initial) if r['correct']]
    contrast = np.array([initial[i]['scores'][0] - initial[i]['scores'][1] for i in eligible])
    outcomes = []
    for j in range(8):
        for p in 'EF':
            rows = read_rows(f'{p}-{j:02}')
            assert [r['uid'] for r in rows] == [r['uid'] for r in initial]
            outcomes.append([rows[i]['release'] for i in eligible])
    return np.array(outcomes, bool), contrast


def summarize(family, panel, seed, estimates):
    for (method, demote), values in estimates.items():
        record = dict(family=family, panel=panel, seed=seed, simulations=REPEATS,
                      policy=method, demote=int(demote))
        for suffix, sample in [('', values), ('_minus_contrast', values - estimates['contrast', demote]),
                               ('_minus_random', values - estimates['random', demote])]:
            for name, draws in zip(('events', 'distinct'), sample):
                record[name + suffix] = f'{draws.mean():.4f}'
                record[name + suffix + '_mcse'] = f'{draws.std(ddof=1) / np.sqrt(REPEATS):.6f}'
        yield record


def main(root):
    records = []
    combined = {p: np.zeros((2, REPEATS), int) for p in POLICIES}
    for f, family in enumerate(('mistral', 'qwen')):
        for panel in ('E', 'F', 'original', 'changed'):
            if panel in ('E', 'F'):
                seed = 109312 + ord(panel) + 1000 * f
            else:
                seed = 43200 + 100 * f + 10 * int(panel == 'changed')
            estimates = simulate(*load_panel(root, family, panel), seed)
            if panel in ('E', 'F'):
                for policy in POLICIES:
                    combined[policy] += estimates[policy]
            records.extend(summarize(family, panel, seed, estimates))
    records.extend(summarize('both', 'EF', 'sum', combined))
    with (HERE / 'least_reviewed.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


if __name__ == '__main__':
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE)
