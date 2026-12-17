import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
counts = {}
for split in ('train', 'dev', 'test'):
    articles = [json.loads(line) for line in (root / f'data/{split}/articles.jsonl').read_text().splitlines()]
    facts = (root / f'data/{split}/facts.jsonl').read_text().splitlines()
    counts[split] = (len(articles), sum(len(a['topics']) for a in articles), len(facts))

plt.rcParams.update({'font.family': 'DejaVu Sans', 'svg.fonttype': 'none', 'pdf.fonttype': 42})
fig = plt.figure(figsize=(14, 3.2), facecolor='white')
ax = fig.add_axes([0, 0, 1, 1])
ax.set(xlim=(0, 1), ylim=(0, 1))
ax.axis('off')
blue, gold, green = '#4C82D8', '#D49A22', '#369B84'
for x, i, label in ((.17, 0, 'Wikipedia Articles'), (.5, 1, 'Topics'), (.83, 2, 'Reviewed Facts')):
    total = sum(row[i] for row in counts.values())
    ax.text(x, .84, f'{total:,}', ha='center', va='center', fontsize=30, weight='bold', color=blue)
    ax.text(x, .66, label, ha='center', va='center', fontsize=17, weight='bold', color='#202020')

left = .035
total_articles = sum(row[0] for row in counts.values())
for split, color in zip(('train', 'dev', 'test'), (blue, gold, green)):
    n = counts[split][0]
    width = .93 * n / total_articles
    ax.barh(.39, width, left=left, height=.19, color=color, linewidth=0)
    ax.text(left + width / 2, .39, f'{split.capitalize()}: {n}', ha='center', va='center',
            fontsize=16 if split != 'dev' else 13, color='white', weight='bold')
    left += width
percentages = [counts[s][0] / total_articles * 100 for s in ('train', 'dev', 'test')]
ax.text(.5, .13, 'Article-level split: ' + ' / '.join(f'{p:.0f}% {s}' for p, s in zip(percentages, ('Train', 'Dev', 'Test'))),
        ha='center', va='center', fontsize=16, color='#656565')
out = root / 'figures'
out.mkdir(exist_ok=True)
for extension in ('png', 'svg', 'pdf'):
    fig.savefig(out / f'dataset_bar.{extension}', dpi=200, facecolor='white')
print(out / 'dataset_bar.png')
