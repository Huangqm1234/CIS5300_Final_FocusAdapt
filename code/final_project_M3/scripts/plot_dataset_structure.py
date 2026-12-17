import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
stats = {}
topic_counts = []
for split in ("train", "dev", "test"):
    articles = [json.loads(line) for line in (ROOT / f"data/{split}/articles.jsonl").read_text().splitlines()]
    facts = [json.loads(line) for line in (ROOT / f"data/{split}/facts.jsonl").read_text().splitlines()]
    stats[split] = {"articles": len(articles), "topics": sum(len(a["topics"]) for a in articles), "facts": len(facts)}
    topic_counts.extend(len(a["topics"]) for a in articles)
totals = {key: sum(row[key] for row in stats.values()) for key in ("articles", "topics", "facts")}

plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none", "pdf.fonttype": 42})
fig = plt.figure(figsize=(16, 9), facecolor="#F8FAFD")
ax = fig.add_axes([0, 0, 1, 1])
ax.set(xlim=(0, 1), ylim=(0, 1))
ax.axis("off")
NAVY, MUTED, BLUE, TEAL, GOLD = "#152D47", "#566A80", "#3977DB", "#208B7A", "#C68B21"


def text(x, y, label, size=13, color=NAVY, weight="normal", **kwargs):
    ax.text(x, y, label, fontsize=size, color=color, weight=weight, va="center", **kwargs)


def box(x, y, width, height, face="white", edge="#DEE6EF"):
    patch = FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.008,rounding_size=0.014",
                          facecolor=face, edgecolor=edge, linewidth=1.1)
    ax.add_patch(patch)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                mutation_scale=18, linewidth=1.5, color="#9BAFC3"))


text(.05, .935, "FocusAdapt", size=30, weight="bold")
text(.235, .935, "Dataset structure", size=30)
text(.05, .88, "Topic-structured articles, reviewed facts, and paired focus requests", size=15, color=MUTED)


cards = [(.05, "articles", "Wikipedia articles", "Source documents", BLUE, "#EDF4FF"),
         (.365, "topics", "Topics", f"{min(topic_counts)}–{max(topic_counts)} named topics per article", BLUE, "#EDF4FF"),
         (.68, "facts", "Reviewed facts", "Linked to articles and topics", TEAL, "#EAF6F2")]
for x, key, title, detail, color, tint in cards:
    box(x, .61, .27, .20, face=tint, edge=tint)
    text(x+.02, .755, f"{totals[key]:,}", size=38, color=color, weight="bold")
    text(x+.02, .698, title, size=19, weight="bold")
    text(x+.02, .652, detail, size=12, color=MUTED)
arrow(.329, .71, .351, .71)
arrow(.644, .71, .666, .71)
text(.185, .579, "ARTICLE TEXT", size=10, color=BLUE, weight="bold", ha="center")
text(.50, .579, "TOPIC NAMES + SOURCE TEXT", size=10, color=BLUE, weight="bold", ha="center")
text(.815, .579, "EVALUATION ANNOTATIONS ONLY", size=10, color=TEAL, weight="bold", ha="center")


box(.05, .145, .51, .385)
text(.072, .486, "Article-level split", size=19, weight="bold")
text(.072, .447, "All topics, facts and requests follow their article's split.", size=11, color=MUTED)
bar_x, bar_y, bar_w, bar_h = .072, .359, .466, .053
cursor = bar_x
for split, color in (("train", BLUE), ("dev", GOLD), ("test", TEAL)):
    share = stats[split]["articles"] / totals["articles"]
    width = bar_w * share
    ax.add_patch(Rectangle((cursor, bar_y), width, bar_h, facecolor=color, edgecolor="none"))
    label = f"Train  {share:.0%}" if split == "train" else f"{share:.0%}"
    text(cursor+width/2, bar_y+bar_h/2, label, size=12, color="white", weight="bold", ha="center")
    cursor += width
columns = [.084, .295, .403, .517]
for x, label in zip(columns, ("Split", "Articles", "Topics", "Facts")):
    text(x, .32, label, size=11, color=MUTED, ha="left" if label == "Split" else "right")
for y, (split, color) in zip((.276, .231, .186), (("train", BLUE), ("dev", GOLD), ("test", TEAL))):
    ax.scatter([.076], [y], s=32, color=color)
    text(.088, y, split.capitalize(), size=13, weight="bold")
    for x, key in zip(columns[1:], ("articles", "topics", "facts")):
        text(x, y, f"{stats[split][key]:,}", size=13, ha="right")


box(.59, .145, .36, .385)
text(.612, .486, "Paired focus requests", size=19, weight="bold")
text(.612, .442, "Same article  ·  Same K topics  ·  Same budget", size=11, color=MUTED)
for x, label in ((.615, "Focus A"), (.794, "Focus B")):
    box(x, .35, .128, .058, face="#EDF4FF", edge="#D6E4FA")
    text(x+.064, .379, label, size=15, color=BLUE, weight="bold", ha="center")
ax.add_patch(FancyArrowPatch((.755, .379), (.781, .379), arrowstyle="<->", mutation_scale=14,
                            linewidth=1.4, color=MUTED))
text(.612, .31, "M3 summary budgets", size=11, color=MUTED)
text(.612, .272, "150  /  250  /  300  /  500 tokens", size=17, weight="bold")
evaluation_requests = (stats["dev"]["articles"] + stats["test"]["articles"]) * 2 * 4
text(.612, .224, "2 focuses × 4 budgets = 8 requests per article", size=11, color=MUTED)
text(.612, .183, f"{evaluation_requests} dev/test requests per method", size=14, color=BLUE, weight="bold")

text(.05, .092, "MODEL INPUT", size=10, color=BLUE, weight="bold")
text(.158, .092, "Source topic texts + topic list + selected focus + token budget", size=12)
text(.05, .052, "EVALUATION", size=10, color=TEAL, weight="bold")
text(.158, .052, "Reviewed facts include essentiality labels and source evidence; hidden from the generator.", size=11, color=MUTED)

for extension in ("png", "svg", "pdf"):
    fig.savefig(OUT / f"dataset_structure.{extension}", dpi=200, facecolor=fig.get_facecolor())
(OUT / "dataset_statistics.json").write_text(json.dumps({"splits": stats, "totals": totals,
    "topics_per_article": {"min": min(topic_counts), "max": max(topic_counts)},
    "m3_budgets": [150, 250, 300, 500], "dev_test_requests_per_method": evaluation_requests}, indent=2) + "\n")
print(f"Saved PNG, SVG, PDF and source statistics in {OUT}")
