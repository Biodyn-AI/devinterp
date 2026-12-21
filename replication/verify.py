"""Recount the original archive without importing the forecasting or scoring code."""
from pathlib import Path
import numpy as np
from collections import defaultdict
import csv
root = Path(__file__).resolve().parent
archive = root / 'one'
assert len(list(archive.glob('[17]*-*.npy'))) == 6
for scale in range(2):
    panels = []
    for size in (14,70):
        for task,goal in [('news',.10),('sst',.03),('db',.50)]:
            curves = np.load(archive / f'{size}-{task}.npy').reshape(12,2,6,50,9)[:,scale]
            assert np.isfinite(curves).all()
            def crossing(column):
                return np.where(curves[...,column]>=goal,2*np.arange(1,51),102).min(-1)
            truth,measured,prior = map(crossing,[1,4,7])
            errors = np.abs(measured-truth)
            baseline = np.abs(prior-truth)
            relative = [np.sqrt(curves[...,j].sum(-1)/curves[...,0].sum(-1)) for j in (3,6)]
            panels.append(np.stack([truth,errors,baseline,*relative],-1))
            print(size,task,scale, 'MAEs', errors.mean(),baseline.mean())
    truth,errors,baseline,matrix,reference = np.moveaxis(np.stack(panels),-1,0)
    assert truth.size == 432
    assert (truth==102).sum() == [11,5][scale] and (errors==0).sum() == [393,260][scale]
    assert round(errors.mean(),2) == [.20,1.91][scale]
    gain = (baseline-errors).mean(-1)
    rng = np.random.default_rng(81425)
    sample = np.mean([cell[rng.integers(12,size=(10000,12))].mean(1) for cell in gain],axis=0)
    print('scale, hits only exact, hit MAE, prior hit MAE',scale,(errors[truth!=102]==0).sum(),
          errors[truth!=102].mean(),baseline[truth!=102].mean())
    print('relative, prior, gain CI',matrix.mean(),reference.mean(),np.quantile(sample,[.0125,.9875]))
    print('support better tied worse', (gain>0).sum(), (gain==0).sum(), (gain<0).sum())
def rows(name):
    with open(root/'switch'/f'{name}.csv') as stream:
        return list(csv.DictReader(stream))
dates = rows('dates')
assert len(dates)==90 and len(rows('norms'))==20
limits = {(r['a'],r['c']):r for r in rows('limits')}
errors = defaultdict(list)
for row in dates:
    expected = limits[row['a'],row['c']]
    for key in ['T1','T2']:
        assert 0 < float(row[key]) <= .5
        errors[row['N']].append(abs(float(row[key])-float(expected[key])))
    if row['a']=='2' and abs(float(row['c']))==1:
        assert (float(row['T1'])-float(row['T2']))*float(row['c']) > 0
print('max absolute errors', {n:max(err) for n,err in errors.items()})
print('max endpoint difference',max(float(r['max_history_difference']) for r in rows('norms')))

# A contrast-of-contrasts provides a separate computation of the interaction.
scores = np.load(root/'crossed/scores.npz')['accuracy']
success = (np.rint(64*scores).astype(int)>=55)
hit = success[...,2:,:]&success[...,:-2,:]&success[...,1:-1,:]
assert hit.any(-2).all() and hit.shape == (96,2,2,33,4)
times = 40. + 4*hit.argmax(-2)
centered = times-times.mean(-1,keepdims=True)
interaction = ((centered[:,0,0]-centered[:,0,1]-centered[:,1,0]+centered[:,1,1])**2).mean(-1)/4
total = (((centered[:,0,0]-centered[:,1,1])**2+(centered[:,1,0]-centered[:,0,1])**2)/4).mean(-1)
assert np.allclose([interaction.mean(),total.mean()],[15.984375,31.7083333333333])
resample = np.random.default_rng(81425).integers(96,size=(20000,96))
fraction = interaction[resample].mean(-1)/total[resample].mean(-1)
print('interaction share and descriptive 95% CI',
      interaction.mean()/total.mean(),np.quantile(fraction,[.025,.975]))
