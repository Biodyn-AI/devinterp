"""Report grouped results, retaining stalled fits in every denominator."""
import numpy as np
from collections import Counter
r=np.genfromtxt('toy.csv',delimiter=',',names=True)
assert len(r)==128 and len(set(r['seed']))==16
print('Maximum discrepancy explicit vs. reduced',r['mismatch'].max())
print('Solver status',Counter(r['status'].tolist()),'max evaluations',int(r['nfev'].max()))
for clip in [0,1]:
    trials=r[r['clipped']==clip]
    one=trials[::4]
    print('clipping',clip,'16 ranks',Counter(one['rank'].tolist()))
    print('smallest ratio min median max',np.quantile(one['ratio'],[0,.5,1.]),'clip range',np.quantile(one['mu'],[0,1]))
    for eta in [.005,.02]:
        for sd in [0.,1e-7]:
            group=trials[(trials['eta']==eta)&(trials['sd']==sd)]
            assert set(group['seed'])==set(range(836410,836426))
            print('eta',eta,'sd',sd,'median max RMSE, forecast, prior',*[np.quantile(group[k],[.5,1]) for k in ('rmse','forecast','prior')],
                  'nfev_limit',sum(group['status']==0),'n_better',sum(group['forecast']<group['prior']),'RMSE<1e-5',sum(group['rmse']<1e-5))
    noisy=trials[trials['sd']>0.]
    print('noise n_better',sum(noisy['forecast']<noisy['prior']))
print('worst no-noise cases')
exact=r[r['sd']==0]
print(exact[np.argsort(-exact['rmse'])[:4]])
