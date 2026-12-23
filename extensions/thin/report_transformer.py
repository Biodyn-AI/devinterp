"""Recompute the trajectory and forecast summaries from the two raw CSV files."""
import csv
from collections import Counter
import numpy as np


def read(name):
    with open(name+'.csv') as stream:
        return list(csv.DictReader(stream))


heads=read('trajectory')
starts=read('forecast')
assert len(heads)==768 and len(starts)==24
for group in ('0q','0v','1q','1v'):
    for i in range(1,5):
        current=[r for r in heads if r['name'].startswith(group) and int(r['step'])==i]
        assert len(current)==48
        print(group,i,'(gradient rank, q, dimension)',dict(Counter((int(r['grad_rank']),int(r['q']),int(r['observed'])) for r in current)))
print('mismatches vs paired count',sum(int(r['observed'])!=int(r['expected']) for r in heads))
print('q differs from simple 2 x rank sum',sum(int(r['q'])!=min(8,2*int(r['total'])) for r in heads))
print('min retained',min(float(r['retained']) for r in heads),'max discarded',max(float(r['discarded']) for r in heads))
for name in starts[0]:
    if name!='seed':
        vals=np.array([float(r[name]) for r in starts])
        assert np.isfinite(vals).all()
        print(name,'min median max',*np.quantile(vals,[0,.5,1.]))
print('forecast below 1e-5',sum(float(r['forecast'])<1.e-5 for r in starts))
