"""Audit the archived main results using only NumPy. No checkpoints required."""
from pathlib import Path
import json
import numpy as np


def read(name):
    return json.loads(Path(name + '.json').read_text())


def main():
    for trial in range(2):
        attention = read(f'trial{trial}')
        final = read(f'output{trial}')
        spectrum = np.loadtxt(f'spectrum{trial}.txt')
        assert len(spectrum) == 5760 and np.all(np.diff(spectrum) <= 0)
        assert np.all(spectrum > 1e-12*spectrum[0])
        assert attention['short_design']['full'] == 90
        assert attention['covariance']['nonzero_tensors'] == 272
        assert final['discrepancy'] < 1e-10
        assert final['double']['rms'] < 2e-5
        print('Trial', trial, 'condition', spectrum[0]/spectrum[-1],
              'rank if cutoff 1e-10', int((spectrum>1e-10*spectrum[0]).sum()))
        for label in ('double', 'rounded'):
            baseline = attention['balanced']['forecast'][-1]['rms']
            fitted = final[label]['forecast'][-1]['rms']
            print(label, 'log-scale RMSE', final[label]['rms'], 'step 4', fitted, 'gain', baseline/fitted)
    runs = [read(f'float{i}') for i in range(8)]
    assert [a['trial'] for a in runs] == list(range(8))
    assert [a['eta'] for a in runs] == [.001]*6+[.0001]*2
    for name in ['balanced', 'groups']:
        gains = np.array([a[name]['four']/a['planes']['four'] for a in runs])
        assert (gains>1).tolist() == [True]*7+[False]
        print('FP32 vs', name, 'median gain', np.median(gains), 'runs', gains)
    worse = sum(a['planes']['scale'] > a['balanced']['scale'] for a in runs)
    assert worse == 7
    print('FP32 worse scale than balanced', worse)
    for i in range(4):
        switch = read(f'switch{i}')
        active = switch['45']['coordinate']
        assert switch['45']['prefix'] < 3e-14
        assert switch['45']['shared']['rms'] < 3e-14
        assert switch['90']['coordinate']['rms'] < 3e-14
        width = read(f'range{i}')
        assert abs(width['low'][0]-width['high'][0]) < 1e-12
        for j, eta in enumerate([1e-5, 1e-6], start=1):
            ratio = (width['high'][j]-width['low'][j])/(eta*width['gap_rate'])
            assert abs(width['ratios'][j-1]-ratio) < 1e-11
            assert abs(ratio-1) < .0036
        print('Switch', i, 'fraction', active['rms']/active['reference_change'],
              'target ratios', width['ratios'])
    rows = read('horizon')
    assert len(rows)==8
    for row in rows:
        np.testing.assert_allclose(row['prediction'], row['eta']*row['step']*read('range0')['gap_rate'])
        np.testing.assert_allclose(row['ratio'], (row['high']-row['low'])/row['prediction'])
    print('Repeated batch ratios', [round(r['ratio'], 5) for r in rows])


if __name__ == '__main__':
    main()
