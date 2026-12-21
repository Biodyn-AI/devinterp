"""Main-group paired timing evidence and the first registered prefix."""
from pathlib import Path
import numpy as np
from forecast import dates,METHODS

def draw():
    z=np.load('by-start-main.npz')
    labels=[('prior','Historical mean'),('total_tree','Aggregate tree'),('best2','2-bit winner'),
            ('rank5','5-bit order'),('latest','Last four losses'),('relative','All 32 losses'),
            ('floor','Estimated floor')]
    blue,green,ink,amber='#3467B0','#008372','#182F47','#BA530C'
    s=['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="355" viewBox="0 0 1040 355">',
       '<title>Main cohort risk and the two futures of its first prefix</title>',
       '<rect width="100%" height="100%" fill="white"/>',
       '<g font-family="Helvetica,Arial,sans-serif">']
    def text(x,y,value,size=14,color=ink,weight=400):
        s.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}">{value}</text>')
    text(18,30,'Mean squared timing error',20,weight=600)
    text(18,56,'Shared timing',15,blue,600)
    text(150,56,'Differences between queries',15,green,600)
    for i,(key,label) in enumerate(labels):
        y=78+35*i
        if key=='floor':
            total=z['floor'].mean()
            shared=total-z['contrast_floor'].mean()
        else:
            j=METHODS.index(key)
            total=z['mse'][:,j].mean()
            shared=z['shared'][:,j].mean()
        text(18,y+15,label,weight=600 if key=='latest' else 400)
        for start,end,color in [(0,shared,blue),(shared,total,green)]:
            s.append(f'<rect x="{151+1.85*start}" y="{y}" width="{1.85*(end-start)}" height="19" fill="{color}"/>')
        text(159+1.85*total,y+15,f'{total:.1f}')
    text(18,338,'128 starts, two futures per start. Units are squared updates.')
    s.append('<path d="M578 14V340" stroke="#D3DCE4"/>')
    text(604,30,'First start, same checkpoint',20,weight=600)
    for x,label,col in [(604,'Forecast',ink),(725,'Future 1',green),(842,'Future 2',amber)]:
        text(x,56,label,15,col,600)
    p=np.load('frozen.npz')['point'][0,METHODS.index('latest')]
    futures=dates(np.load('out-2.npz')['curves'])[0,:,0]
    for t in (85,90,95,100,105,110,115):
        x=689+(t-85)*10
        s.append(f'<path d="M{x} 74V295" stroke="#D3DCE4"/>')
        text(x-10,313,t)
    for j in range(4):
        y=101+j*56
        text(604,y+5,f'Query {j+1}')
        s.append(f'<path d="M689 {y}h300" stroke="#B2C1CC"/>')
        for v,dy,col in zip([p[j],*futures[:,j]],(-9,0,9),(ink,green,amber)):
            s.append(f'<circle cx="{689+(v-85)*10}" cy="{y+dy}" r="5.3" stroke="white" fill="{col}"/>')
    text(604,338,'Update at third qualifying assessment')
    return '\n'.join(s+['</g></svg>'])

if __name__=='__main__':Path('evidence.svg').write_text(draw())
