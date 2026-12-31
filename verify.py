"""Check the active-coordinate and path results against the reported counts."""
from pathlib import Path
import csv

def load(file):
    with (Path(__file__).parent/file).open() as stream:
        return list(csv.DictReader(stream))

for file,n,expected in [('precision',348130,{'W64':346920,'W32':165408,'D32':342056}),
                         ('native',115575,{'W32':56445,'shrunk':60852,'D32':112461,'delta':112317})]:
    rows=load(f'analysis/{file}.csv')
    for method,number in expected.items():
        subset=[r for r in rows if r['method']==method and r['group']=='warm']
        assert sum(int(r['n']) for r in subset)==n
        success=sum(int(r['success']) for r in subset)
        # Allow a few threshold-sensitive decisions on different LAPACK builds.
        assert abs(success-number)<=3,(file,method,success,number)
        print(file,method,success,'/',n,'active',f'({100*success/n:.2f}%)')
    if file=='native':
        for r in rows:
            if r['group']=='warm' and r['method']=='D32':
                matched=[x for x in rows if x['group']=='warm' and x['method'] in ('W32','shrunk')
                         and (x['size'],x['seed'])==(r['size'],r['seed'])]
                assert len(matched)==2 and all(int(x['success'])<int(r['success']) for x in matched)
rows=load('continuation/scores.csv')
for method,expected in [('direction',126),('weight',116),('last',64)]:
    selected=[r for r in rows if r['method']==method]
    assert len(selected)==8 and sum(int(r['paths']) for r in selected)==expected
    print(method,expected,'/ 128 exact paths')
controls=[r for r in load('analysis/paths.csv') if r['method']=='pair32']
assert sum(int(r['repeated']) for r in controls)==83 and sum(int(r['exact']) for r in controls)==76
print('Controlled probes, 76 / 83 repeatedly changing paths. Replay checks passed.')
