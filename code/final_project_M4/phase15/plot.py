import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
from .common import OUT, read


def matrix(ax, values, labels, columns, title, winners=None):
    im = ax.imshow(values, cmap="RdBu", norm=TwoSlopeNorm(0, vmin=-0.55, vmax=0.8), aspect="auto")
    ax.set_xticks(range(len(columns)), columns)
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(axis="both", length=0, pad=9)
    ax.xaxis.tick_top()
    ax.spines[:].set_visible(False)
    ax.set_title(title, pad=18, loc="left", fontsize=13, weight="bold")
    for i, row in enumerate(values):
        for j, val in enumerate(row):
            light = im.norm(val) < 0.21 or im.norm(val) > 0.79
            ax.text(j, i, f"{val:.3f}", va="center", ha="center",
                    color="white" if light else "#172932", fontsize=10)
            if winners and j == winners[i]:
                ax.add_patch(Rectangle((j-.48, i-.46), .96, .92, fill=False, lw=2.1, ec="#111111"))


def main():
    selection = read(OUT / "selection.json")
    summary = read(OUT / "summary.json")["students"]
    titles = read(OUT / "manifest.json")["titles"]
    fig = plt.figure(figsize=(12, 6.3), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.1], hspace=0.12, wspace=0.07)
    left = fig.add_subplot(gs[:, 0])
    right = fig.add_subplot(gs[0, 1])
    ce = fig.add_subplot(gs[1, 1])
    names = selection["tie_order"]
    ids = list(selection["winners"])
    values = [[selection["candidates"][name][k]["J"] for name in names] for k in ids]
    matrix(left, values, [selection["titles"][k] for k in ids], ["Simple", "V1", "V2", "M3"],
           "Training pairs · J by teacher", [names.index(selection["winners"][k]) for k in ids])
    left.set_xlabel("Outlined cells mark the selected teacher for each pair.", labelpad=13)
    v = list(summary["E0"]["pairs"])
    values = [[summary[name]["pairs"][k]["J"] for name in summary] for k in v]
    matrix(right, values, [titles[k.split("_b300_")[0]] for k in v], list(summary),
           "Validation pairs · J by student")
    with (OUT / "losses.csv").open() as f:
        rows = list(csv.DictReader(f))
    for i, name in enumerate(("E1", "E2", "E3", "E4")):
        vals = [float(row["validation_ce"]) for row in rows if row["experiment"] == name]
        ce.plot(range(1, 6), vals[1:], label=name, color=["#49616c", "#b54c23", "#167965", "#304798"][i],
                marker="os^D"[i], ms=5)
    ce.set_xticks(range(1, 6))
    ce.set_xlabel("Epoch")
    ce.set_ylabel("CE (nats)")
    ce.set_title("Validation CE · fixed M3 targets", loc="left", fontsize=13, weight="bold", pad=12)
    ce.spines[["top", "right"]].set_visible(False)
    ce.grid(axis="y", alpha=0.25)
    ce.legend(frameon=False, ncol=2, fontsize=9)
    fig.savefig(OUT / "comparison.png", dpi=160)


if __name__ == "__main__":
    main()
