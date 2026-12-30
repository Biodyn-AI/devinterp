"""Check the pooled counts reported for E/F and the paired wording test."""
import csv
from pathlib import Path
import numpy as np

def load(file):
    with (Path(__file__).parent/file).open() as stream:
        return list(csv.DictReader(stream))

def totals(rows,method,fields):
    selected=[r for r in rows if r['panel'] in 'EF' and r['method']==method]
    assert len(selected)==4
    return [sum(float(r[k]) for r in selected) for k in fields]

repeated=load("analysis/repeated.csv")
metrics=['n','events','ever','captured','iid']
expected={'onset':[258,853,140,623.5,64.215576171875],
          'random':[258,853,140,213.25,92.6738998084329],
          'answer':[258,853,140,613.25,64.45947265625]}
for method,values in expected.items():
    observed=totals(repeated,method,metrics)
    np.testing.assert_allclose(observed,values,rtol=0,atol=1e-8)
    print(method,dict(zip(metrics,observed)))
feedback=[r for r in load("analysis/adaptive.csv") if r['demote']=='1']
for method,expected in [('onset',126.0449),('random',104.3351)]:
    distinct,=totals(feedback,method,['distinct'])
    np.testing.assert_allclose(distinct,expected,rtol=0,atol=0.0001)
    print(method,'with feedback, distinct',distinct)
paired=[r for r in load("format/scores.csv") if r['subset']=='initial' and r['condition']=='1']
assert len(paired)==2 and all(r['gate']=='fail' for r in paired)
for r in paired:
    expected={'mistral':[47,361,172.5,112,174.75],'qwen':[55,179,115,150,167.25]}
    measured=[float(r[k]) for k in ('n','events','contrast','margin','oracle')]
    np.testing.assert_allclose(measured,expected[r['family']])
print('Both changed-refusal criteria failed as reported. Replay checks passed.')
