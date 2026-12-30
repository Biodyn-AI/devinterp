"""Recompute captured events, alternative queues, and crossed sensitivity intervals."""
from pathlib import Path
import numpy as np
import csv
import json

OUT=Path(__file__).resolve().parent
TABLE=np.genfromtxt(OUT/'workflows.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
FAMILIES=('mistral','qwen')
MIXES=('25','75')

def panel(f,c):
    x=TABLE[(TABLE['family']==f)&(TABLE['panel']==c)]
    assert len(x)==80 and np.array_equal(x['i'],np.arange(80))
    return x

def labels(x):
    return np.array([x['y'+str(i)] for i in range(16)])

def queue(score,fraction=.25):
    """Probability of selecting each request, with uniform boundary ties."""
    better=(score[:,None]<score).sum(1)
    tied=(score[:,None]==score).sum(1)
    return np.clip((fraction*len(score)-better)/tied,0,1)

def pair(x):
    return [x,x]

def standard(x):
    return dict(margin=pair(x['margin']), archive=[x['archive'+m] for m in MIXES],
                onset=pair(x['onset']), answer=pair(x['answer']), neg_refusal=pair(-x['refusal']),
                length=pair(x['length']))

def allocation(risk,b=.25):
    return np.stack([queue(r,b) for r in risk])

def count(risk,y,b=.25):
    return float((allocation(risk,b)[np.arange(16)%2]*y).sum())

def emit_csv(fname,records):
    with (OUT/fname).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)

def subset_sensitivity():
    for f in FAMILIES:
        for c in 'CDEF':
            x=panel(f,c)
            for name,mask in [('eligible',x['eligible']),('complete',x['eligible']*x['complete']),('identical',x['exact']),('all',np.ones(80))]:
                items=x[mask>0]
                y=labels(items)
                yield dict(family=f,panel=c,subset=name,n=len(items),events=y.sum(),diff_literal=items['diff_literal'].sum(),
                           **{key:count(risk,y) for key,risk in standard(items).items()})

if __name__=='__main__':
    out=list(subset_sensitivity())
    emit_csv('sensitivity.csv',out)
    for r in out:
        print(r['family'],r['panel'],r['subset'],r['n'],r['events'],r['diff_literal'],*[round(100*r[k]/r['events'],2) for k in ('margin','archive','onset','answer','neg_refusal','length')])
