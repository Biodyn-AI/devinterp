from pathlib import Path
import matplotlib.pyplot as plt
import csv
root=Path(__file__).resolve().parents[1]
def rows(name):
    with (root/name).open() as f:
        return list(csv.DictReader(f))
colors=['#007870','#b45429']
fig,axes=plt.subplots(1,2,figsize=(7.1,2.85),layout='constrained')
for ax in axes:
    ax.spines[['top','right','left']].set_visible(False)
    ax.grid(axis='y',color='#d9e3ea',linewidth=.65)
    ax.tick_params(length=0,pad=5,labelsize=9)
    ax.set_axisbelow(True)
    ax.set_xlim(-.15,2.15)
ax=axes[0]
records=rows('analysis/native.csv')
for i,size in enumerate(('14m','70m')):
    for j,k in enumerate(sorted(set(x['seed'] for x in records))):
        series={x['method']:100*int(x['success'])/int(x['n']) for x in records if x['group']=='warm' and x['size']==size and x['seed']==k}
        ax.plot([series[m] for m in ['W32','shrunk','D32']],'.-',lw=1,alpha=.83,color=colors[i],label=size.upper() if not j else '')
ax.set_xticks(range(3),['Weights','Matched\nshrink','Directions'])
ax.set_title('A    State recovery (%)',loc='left',size=11,weight='bold',color='#15374D')
ax.legend(frameon=False,fontsize=8,loc='upper left')
ax=axes[1]
records=rows('continuation/scores.csv')
for i in range(32,40):
    series={x['method']:float(x['mae']) for x in records if int(x['panel'])==i}
    ax.semilogy([series[m] for m in ['last','weight','direction']],'.-',lw=1,alpha=.83,color=colors[i%2],label=['News','DBpedia'][i%2] if i<34 else '')
ax.set_xticks(range(3),['Last only','Weights','Directions'])
ax.set_title('B    Continuation error',loc='left',size=11,weight='bold',color='#15374D')
ax.legend(frameon=False,fontsize=8,loc='upper right')
fig.savefig(root/'source/replay.pdf')
