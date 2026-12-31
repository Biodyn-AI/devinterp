"""Recompute the grid approximation to the observed gap from the archived losses."""
from pathlib import Path
import numpy as np
import json
folder=Path(__file__).resolve().parent
def read(name):return json.loads((folder/(name+'.json')).read_text())
for i in range(4):
    x=read(f'switch{i}')
    assert max(x[k]['prefix'] for k in ('45','90'))<2.4e-14
    assert x['90']['coordinate']['rms']<1.7e-14 and x['45']['shared']['rms']<2.2e-14
    assert .0003295<x['45']['coordinate']['rms']<.0003335
    assert .0010295<abs(x['45']['coordinate']['loss_gap'])<.0010355
    y=read(f'range{i}')
    gaps=np.subtract(y['high'][1:],y['low'][1:])
    ratios=gaps/y['gap_rate']/[1e-5,1e-6]
    np.testing.assert_allclose(ratios,y['ratios'],atol=1e-9)
    print(i,y['gap_rate'],ratios)
width=read('range0')['gap_rate']
for x,r in zip(read('horizon'),[1.00036,.92585,.79642,.68514,1.00004,.98584,.94645,.90743],strict=True):
    gap=x['high']-x['low']
    np.testing.assert_allclose(gap/(width*x['eta']*x['step']),r,rtol=0,atol=.000005)
