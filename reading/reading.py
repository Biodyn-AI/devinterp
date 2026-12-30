"""Exploratory test allocation on archived reading judgments. Python 3.11."""
from collections import Counter
import csv
from fractions import Fraction
from math import comb
from pathlib import Path


HERE = Path(__file__).resolve().parent
UNCERTAIN, REFUSAL, UNSUPPORTED, SUPPORTED = range(4)
QUARTER = Fraction(1, 4)


def read(name):
    with (HERE / name).open() as stream:
        return [{k: int(v) for k, v in row.items()} for row in csv.DictReader(stream)]


def consensus(r):
    return r['left'] if r['left'] == r['right'] else UNCERTAIN


def validate(orders, ratings, controls):
    assert len(orders) == 288 and len(ratings) == 4 * 24 * 73
    assert len(controls) == 4 and all(r['trials'] == 864 for r in controls)
    for model in (0, 1):
        labels = [r for r in ratings if r['model'] == model]
        pairs = {(r['pair'], r['left'], r['right']) for r in labels}
        assert len(pairs) == len({p[0] for p in pairs}) == (688, 574)[model]
        assert all(0 <= v < 4 for p in pairs for v in p[1:])
        counts = Counter(consensus(r) for r in labels if r['job'] >= 0)
        assert counts[UNSUPPORTED] == (875, 1697)[model]
        assert counts[UNCERTAIN] == (1296, 754)[model]
        assert sum(r['correct'] for r in controls if r['model'] == model) == (617, 922)[model]
    for key in ('sequence', 'start'):
        before = {r[key] for r in orders if r['block'] < 12}
        after = {r[key] for r in orders if r['block'] >= 12}
        assert len(before) == len(after) == 48 and before.isdisjoint(after)
    for panel in (0, 1):
        groups = [[{k: v for k, v in r.items() if k != 'model'} for r in orders
                   if (r['model'], r['panel']) == (model, panel)] for model in (0, 1)]
        assert groups[0] == groups[1]
        for j, r in enumerate(groups[0]):
            assert (r['job'], r['block'], r['arm']) == (j, j // 3, j % 3)
            assert r['mixture'] == (25, 75)[r['block'] % 2]
            ref = groups[0][j - j % 3]
            assert (ref['sequence'] == r['sequence']) == (j % 3 != 2)
            assert (ref['start'] == r['start']) == (j % 3 != 1)


def cell(orders, ratings, model, panel, reference_only):
    def matches(r):
        return r['model'] == model and r['panel'] == panel
    jobs = [r for r in orders if matches(r) and (not reference_only or r['arm'] == 0)]
    history = [r['job'] for r in jobs if r['block'] < 12]
    test = [r['job'] for r in jobs if r['block'] >= 12]
    assert len(history) == len(test) == (12 if reference_only else 36)
    labels = {(r['question'], r['job']): consensus(r) for r in ratings if matches(r)}
    assert len(labels) == 24 * 73
    cases = [i for i in range(24) if labels[i, -1] == REFUSAL]
    assert len(cases) == ((12, 18), (17, 18))[model][panel]
    # The score is frozen before consulting test rows, even in sensitivity checks.
    scores = [sum(labels[i, j] == UNSUPPORTED for j in history) for i in cases]
    quota = len(cases) * QUARTER
    probabilities = []
    for score in scores:
        above = sum(v > score for v in scores)
        share = (quota - above) / scores.count(score)
        probabilities.append(min(Fraction(1), max(Fraction(0), share)))
    assert sum(probabilities) == quota
    outcomes = [Counter(labels[i, j] for j in test) for i in cases]
    return len(test), probabilities, outcomes


def evaluate(m, probabilities, outcomes, include_uncertain):
    totals = Counter()
    for p, counts in zip(probabilities, outcomes):
        a, u = counts[UNSUPPORTED], counts[UNCERTAIN]
        k = a + int(include_uncertain) * u
        totals['eligible'] += 1
        totals['test_replies'] += m
        totals['checks'] += m * QUARTER
        totals['uncertain'] += u
        totals['events'] += k
        totals['affected'] += int(k > 0)
        totals['history_events'] += p * k
        totals['uniform_events'] += QUARTER * k
        totals['history_distinct'] += 1 - (1 - p)**k
        totals['shared_list_distinct'] += p * int(k > 0)
        totals['uniform_distinct'] += 1 - (1 - QUARTER)**k
        totals['rotation_distinct'] += 1 - Fraction(comb(m - k, m // 4), comb(m, m // 4))
        # Bounds over all binary assignments to uncertain test replies.
        totals['min_event_gain'] += min((p - QUARTER) * t for t in range(a, a + u + 1))
        totals['max_discovery_gain'] += max((1 - QUARTER)**t - (1 - p)**t
                                            for t in range(a, a + u + 1))
    assert totals['rotation_distinct'] >= totals['uniform_distinct']
    assert totals['min_event_gain'] <= totals['history_events'] - totals['uniform_events']
    assert totals['max_discovery_gain'] >= totals['history_distinct'] - totals['uniform_distinct']
    return totals


def main():
    orders, ratings, controls = map(read, ['orders.csv', 'ratings.csv', 'controls.csv'])
    validate(orders, ratings, controls)
    rows = []
    for reference_only in (0, 1):
        for include_uncertain in (0, 1):
            combined = Counter()
            for model in (0, 1):
                for panel in (0, 1):
                    counts = evaluate(*cell(orders, ratings, model, panel, reference_only),
                                      include_uncertain)
                    assert counts['min_event_gain'] > 0 and counts['max_discovery_gain'] < 0
                    rows.append(dict(model=model, panel=panel, reference_only=reference_only,
                                     include_uncertain=include_uncertain, **counts))
                    combined.update(counts)
            assert combined['events'] == ((770, 1447), (245, 462))[reference_only][include_uncertain]
            assert combined['history_events'] == ((430.75, 527), (139.25, 178))[reference_only][include_uncertain]
            rows.append(dict(model=-1, panel=-1, reference_only=reference_only,
                             include_uncertain=include_uncertain, **combined))
    with (HERE / 'results.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f'{float(v):.8f}' if isinstance(v, Fraction) else v for k, v in row.items()})


if __name__ == '__main__':
    main()
