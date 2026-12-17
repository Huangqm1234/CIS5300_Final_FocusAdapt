import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from .common import OUT, ARMS, read

COLORS = {"H1": "#15669b", "H2": "#bc5323", "H3": "#007461"}


def plot():
    with (OUT/"convergence.csv").open() as f:
        rows = list(csv.DictReader(f))
    summary = read(OUT/"summary.json")["comparison"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for arm, marker in zip(ARMS, "os^"):
        items = [r for r in rows if r["arm"] == arm]
        x = [int(r["iteration"]) for r in items]
        for ax, field in zip(axes, ["best_J", "batch_mean"]):
            ax.plot(x, [float(r[field]) for r in items], marker=marker, color=COLORS[arm],
                    lw=2, ms=7, markeredgecolor="white", label=arm)
            ax.set_xticks(x)
    for ax, label in zip(axes, ("Best training J so far", "Mean J of new candidates")):
        ax.spines[["top","right","left"]].set_visible(False)
        ax.grid(axis="y", color="#dae2e6")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=7)
        ax.yaxis.set_major_locator(MaxNLocator(6))
        ax.set_title(label, loc="left", fontweight="bold", fontsize=13, pad=15)
        ax.set_xlabel("Round   ·   0 = shared manual seeds", labelpad=9)
        ax.legend(ncol=3, frameon=False, loc="upper left", bbox_to_anchor=(0,-.17))
    fig.savefig(OUT/"convergence.png", dpi=160)
    fig, ax = plt.subplots(figsize=(9, 5.4), layout="constrained")
    names = list(reversed(summary))
    for i, name in enumerate(names):
        data = summary[name]
        val = data["metrics"]["J"]
        color = COLORS.get(name, "#415366")
        if "train_J" in data:
            t = data["train_J"]
            ax.plot([val,t], [i,i], color="#b0c0c8", lw=2)
            ax.scatter(t,i,s=54, color="white", edgecolors=color, linewidth=1.6, zorder=3)
        ax.scatter(val,i,s=55, color=color, zorder=4)
        ax.text(1.01,i,f"{val:.4f}",transform=ax.get_yaxis_transform(), va="center",
                color=color, weight="bold")
    ax.set_yticks(range(len(names)), names)
    ax.tick_params(length=0,pad=8)
    ax.grid(axis="x",color="#e0e6e8")
    ax.spines[:].set_visible(False)
    ax.set_title("Pair score J   ·   validation (filled) and training (open, if available)",
                 loc="left", fontweight="bold",pad=15)
    ax.margins(x=.08, y=.06)
    fig.savefig(OUT/"comparison.png",dpi=160)


if __name__ == "__main__":
    plot()
