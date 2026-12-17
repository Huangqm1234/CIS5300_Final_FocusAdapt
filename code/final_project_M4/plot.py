import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

parser = argparse.ArgumentParser()
parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
out = parser.parse_args().out
rows = [json.loads(line) for line in (out / "epochs.jsonl").read_text().splitlines()]
chosen = json.loads((out / "summary.json").read_text())["validation"]["soft_trained"]["epoch"]
xs = [r["epoch"] for r in rows]
fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.25), layout="constrained")
axes[0].set_title("Teacher summary cross-entropy", loc="left", fontweight="bold", pad=15)
axes[1].set_title("Internal validation · 4 focus swaps", loc="left", fontweight="bold", pad=15)
axes[0].set_ylabel("Mean per-request CE (nats)")
axes[1].set_ylabel("Coverage (%) or gain (pp)")
for ax in axes:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines.bottom.set_color("#b4c1c6")
    ax.grid(axis="y", color="#e6ebed")
    ax.tick_params(length=0, pad=7, colors="#46555f")
    ax.set_xticks(xs)
    ax.set_xlabel("Epoch   ·   0 = initialization")
    ax.axvspan(chosen-0.12, chosen+0.12, color="#e0e6eb", zorder=-1)
    ax.set_xlim(-0.2, max(xs)+0.2)
    ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.set_axisbelow(True)
for ax, key, label, color, marker in [
        (axes[0], "train_ce", "Train", "#195f91", "o"),
        (axes[0], "validation_ce", "Internal validation", "#be5019", "s"),
        (axes[1], "FEC", "FEC", "#195f91", "o"),
        (axes[1], "BEC", "BEC", "#008270", "s"),
        (axes[1], "EG", "EG", "#be5019", "D")]:
    ax.plot(xs, [r[key] for r in rows], label=label, color=color, lw=2,
            marker=marker, ms=6, mec="white", mew=0.75)
for ax in axes:
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.2), ncol=3, frameon=False, borderaxespad=0)
fig.savefig(out / "learning.png", dpi=165)
