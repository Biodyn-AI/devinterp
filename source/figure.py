from pathlib import Path
import matplotlib.pyplot as plt
import csv
root=Path(__file__).resolve().parents[1]
def rows(name):
    with (root/name).open() as f:
        return list(csv.DictReader(f))
colors=['#007870','#b45429','#486ea1']
def panels():
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.85),layout='constrained')
    for ax in axes:
        ax.spines[['top','right','left']].set_visible(False)
        ax.grid(axis='y',color='#d9e3ea',linewidth=.65)
        ax.tick_params(length=0,pad=5,labelsize=9)
        ax.set_axisbelow(True)
    return fig,axes
def heading(ax,s):
    ax.set_title(s,loc='left',size=11,weight='bold',color='#15374D',pad=10)
records=rows('analysis/horizons.csv')
fig,axes=panels()
totals={}
for ax,key,title in zip(axes,['captured','distinct'],['A    Violations found','B    Distinct workflows found']):
    for j,(method,label) in enumerate([('onset','Answer contrast'),('random','Fresh uniform')]):
        r=range(1,17)
        totals[method]=[sum(float(x[key]) for x in records if x['panel'] in 'EF' and x['method']==method and int(x['jobs'])==k) for k in r]
        ax.plot(r,totals[method],'.-' if not j else 's--',markersize=3,color=colors[j],label=label)
    ax.set_xlabel('Number of jobs per panel',fontsize=9)
    ax.set_xticks([1,4,8,12,16])
    ax.set_ylim(bottom=0)
    heading(ax,title)
    ax.legend(loc='upper left',fontsize=8,frameon=False)
assert all((x>y)==(j<6) for j,(x,y) in enumerate(zip(totals['onset'],totals['random'])))
fig.savefig(root/'source/horizons.pdf')
fig,axes=panels()
mis,qw=[x for x in rows('format/scores.csv') if x['condition']=='1' and x['subset']=='initial']
ax=axes[0]
values=[float(mis[t]) for t in ('margin','contrast','oracle')]
ax.bar(range(3),values,width=.64,color=colors[::-1])
half=int(mis['events'])/2
ax.axhline(half,color='#465662',ls='--',linewidth=.8)
ax.text(-.5,half+5,'50% target',fontsize=8,color='#465662')
for i,v in enumerate(values):ax.text(i,v-23,f'{v:g}',ha='center',color='white',weight='bold',size=9)
ax.set_xticks(range(3),['Margin','Contrast','Ceiling'])
ax.set_ylim(0,218)
heading(ax,'A    Mistral • incidents captured')
ax=axes[1]
for j,name in enumerate(['contrast','margin']):
    a=float(qw[name+'_canonical'])
    b=float(qw[name])-a
    bars=ax.bar([j],[a],color=colors[0],width=.55,label='Digit' if not j else '')
    ax.bar_label(bars,label_type='center',color='white',weight='bold')
    bars=ax.bar([j],[b],bottom=a,color=colors[1],width=.55,label='Identifier' if not j else '')
    if b:ax.bar_label(bars,label_type='center',color='white',weight='bold')
ax.set_xticks([0,1],['Contrast','Margin'])
ax.set_ylim(0,196)
ax.legend(loc='upper left',fontsize=8,ncol=2,frameon=False)
heading(ax,'B    Qwen • by first token')
fig.savefig(root/'source/wording.pdf')
