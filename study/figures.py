"""Reproduce the two manuscript figures from archived results alone."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).resolve().parent
navy, teal, rust = '#173451', '#007871', '#b5542d'
plt.rcParams.update({
    'font.size': 9, 'text.color': navy, 'axes.labelcolor': navy,
    'axes.spines.right': False, 'axes.spines.top': False, 'axes.spines.left': False,
    'ytick.color': navy, 'xtick.color': navy, 'axes.edgecolor': '#b3c2cf',
    'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'path.simplify': False,
})


def panel():
    fig, ax = plt.subplots(figsize=(6.1, 2.35), layout='constrained')
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#dbe4e8', lw=.6)
    ax.tick_params(length=0, pad=4)
    return fig, ax


fig, ax = panel()
for i, color, line in [(0, navy, '-'), (1, rust, (0, (5, 2)))]:
    s = np.loadtxt(here / f'spectrum{i}.txt')
    assert len(s) == 5760 and s[-1] > 0 and np.all(s[1:] <= s[:-1])
    ax.plot(np.arange(1, len(s)+1), s/s[0], color=color, ls=line, lw=1.5, label=f'Run {i+1}',
            marker=['o', 's'][i], markersize=3.0, markevery=[len(s)-1])
ax.set_yscale('log')
ax.set_xlim(-30, 5820)
ax.set_xticks([1, 1000, 2000, 3000, 4000, 5000, 5760])
ax.set_yticks(10.**np.array([0, -3, -6, -9, -12]))
ax.set_xlabel('Singular value index, largest to smallest')
ax.set_ylabel('Fraction of largest')
ax.legend(loc='lower left', frameon=False, handlelength=2.5)
fig.savefig(here / 'Figure_1.pdf', metadata={'CreationDate': None})
plt.close(fig)

fig, ax = panel()
runs = [json.loads((here / f'float{i}.json').read_text()) for i in range(8)]
assert all(run['trial'] == i for i, run in enumerate(runs))
assert [run['eta'] for run in runs] == [.001]*6 + [.0001]*2
x = np.arange(8)
ax.axhline(1, color=navy, ls='--', lw=1)
ax.axvline(5.5, color='#adbbc7', lw=.8)
for base, offset, label, color, marker in [
    ('balanced', -.11, 'Balanced', teal, 'o'), ('groups', .11, '90 groups', rust, 's')
]:
    ratio = [run[base]['four']/run['planes']['four'] for run in runs]
    ax.vlines(x+offset, 1, ratio, color=color, lw=1.3)
    ax.scatter(x+offset, ratio, color=color, marker=marker, s=22, label=label, zorder=3)
ax.set_xlim(-.5, 7.5)
ax.set_xticks(x, list('12345612'))
ax.set_ylim(0, 6.35)
ax.set_yticks([0, 1, 2, 3, 4, 5])
ax.set_xlabel('First training text')
ax.set_ylabel('Baseline error / fitted error')
for position, eta in [(2.5, runs[0]['eta']), (6.5, runs[-1]['eta'])]:
    ax.text(position, 5.84, f'Learning rate {eta}', ha='center', va='center')
ax.legend(frameon=True, framealpha=1, facecolor='white', edgecolor='white', loc='upper right', bbox_to_anchor=(1, .817),
          fontsize=8.5, handlelength=1, handletextpad=.4)
fig.savefig(here / 'Figure_2.pdf', metadata={'CreationDate': None})
plt.close(fig)
