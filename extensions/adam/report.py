"""Reproduce the full results table from public joint outcome counts only."""
import csv
from pathlib import Path
import sys


def groups(row):
    task, status = row['task'], row['status']
    yield from ('all', status, row['family'], task)
    if status != 'silent':
        yield from ('active', task+'-active')


def report(path):
    with Path(path).open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    tasks = ('news','sst','db')
    assert all(sum(int(row['n']) for row in rows if row['task'] == name) == 32768
               for name in tasks)
    activated = sum(int(row['n']) for row in rows if int(row['silent_activated']))
    print('Silent now but nonzero fourth gradient', activated)
    print('bits group n rank valid moments_within_1pct next_within_.01')
    order = ['all','silent','new','warm','active','embed-in','embed-out','internal']
    for task in tasks:
        order.extend((task,task+'-active'))
    for bits in (64,32):
        totals = {group: [0]*5 for group in order}
        for row in rows:
            n = int(row['n'])
            rank, valid, state, step = [int(row[f'{key}_{bits}'])
                                       for key in ('rank','valid','state','step')]
            assert 0 <= min(step, state) <= max(step, state) <= valid <= rank <= 1
            for group in groups(row):
                for i, flag in enumerate((1,rank,valid,state,step)):
                    totals[group][i] += flag*n
        assert totals['all'][0] == 98304
        for group in order:
            print(bits,group,*totals[group])


if __name__ == '__main__':
    report(sys.argv[1] if len(sys.argv)>1 else 'counts.csv')
