"""Plot both tests from the prospective comparison. Run in this directory."""
import csv
import matplotlib.pyplot as plt

with open("confirmation/tables/bounds.csv", newline="") as stream:
    panels = [row for row in csv.DictReader(stream)
              if row["design"] == "greedy" and float(row["budget"]) == 6e-5]
assert [int(row["history"]) for row in panels] == list(range(8))
thresholds = [float(row["threshold"])*1e6 for row in panels]
ratios = [float(row["upper"])/float(row["lower"]) for row in panels]
ink, teal, amber = "#173451", "#08716C", "#B94C19"
plt.rcParams.update({"font.size": 10, "text.color":ink, "axes.labelcolor":ink,
                     "xtick.color":ink, "ytick.color":ink, "pdf.fonttype":42})
fig, axes = plt.subplots(1,2,figsize=(7.1,3.35),sharey=True)
for ax,values,limit,edge,title in zip(axes, [thresholds,ratios],[60,1],[110,1.23],
    ["a   Noise needed for overlap", "b   Six-score bound / half-gap"]):
    ax.set_title(title,loc="left",weight="bold",size=10.4,pad=10)
    ax.axvspan(0,limit,color="#F0F7F6")
    ax.axvline(limit,color=ink,ls="--",lw=1)
    for i, value in enumerate(values):
        passed = bool(int(panels[i]["success"]))
        color = teal if passed else amber
        ax.hlines(i,0,value,lw=1.6,color=color)
        ax.scatter(value,i,marker="o" if passed else "D",color=color,s=28,zorder=3)
        label = f"{value:.1f}" if limit>1 else f"{value:.3f}"
        ax.text(value+edge*.036,i,label,va="center",size=8.5,color=color,
                bbox=dict(edgecolor='none',facecolor='white',alpha=.86,pad=.4))
    ax.set_xlim(0,edge)
    ax.set_ylim(7.6,-.6)
    ax.set_yticks(range(8))
    ax.tick_params(length=0,pad=5)
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="both",labelsize=9)
axes[0].set_ylabel("Fresh panel")
axes[0].set_xticks(range(0,101,20))
axes[1].set_xticks([0,.25,.5,.75,1])
fig.subplots_adjust(left=.085,right=.995,wspace=.15,top=.88,bottom=.10)
fig.savefig("Figure_1.pdf",metadata={"CreationDate": None},bbox_inches="tight",pad_inches=.05)
