from pathlib import Path
import csv
import hashlib
import importlib.metadata
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path.cwd()
research = root / 'outputs/strong_baseline/iterative_research'
out = Path(__file__).resolve().parent
paths = [out / name for name in ('results.csv', 'provenance.json', 'full_dev_and_train.png', 'full_dev_and_train.pdf')]
if any(p.exists() for p in paths):
    raise FileExistsError('Preserve previous plots; use a new output directory for another snapshot')
reference_path = root / 'outputs/simple_baseline/qwen3_1_7b_strict/dev_score.json'
reference = json.loads(reference_path.read_text())['metrics']['fas']
records, sources = [], {str(reference_path.relative_to(root)): hashlib.sha256(reference_path.read_bytes()).hexdigest()}
for path in sorted(research.glob('exp_*/summary.json')):
    meta_path = path.parent / 'predictions.jsonl.meta.json'
    if not meta_path.exists():
        continue
    meta = json.loads(meta_path.read_text())
    summary = json.loads(path.read_text())
    split = meta['identity']['split']
    if meta['status'] != 'complete' or split not in ('train', 'dev') or summary['diagnostics']['requests'] != 32:
        continue
    assert summary['metrics']['pair_group_count'] == 16
    records.append(dict(experiment=path.parent.name, split=split, requests=32, pairs=16,
                        fas=summary['metrics']['fas'], focus=summary['metrics']['focus_coverage'],
                        essential=summary['metrics']['essential_coverage'],
                        token_gain=summary['metrics']['focus_swap_token_share_gain'],
                        fact_gain=summary['metrics']['focus_swap_fact_coverage_gain'],
                        utilization=summary['metrics']['mean_budget_utilization']))
    sources[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
with paths[0].open('x', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
fig, axes = plt.subplots(2, 1, figsize=(11, 8.5), layout='constrained', gridspec_kw={'height_ratios': [1, 1]})
for ax in axes:
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#e6e6e6')
dev = [r for r in records if r['split'] == 'dev']
ax = axes[0]
ax.bar(range(len(dev)), [r['fas'] for r in dev], color=['#94a3b8', '#94a3b8', '#386cb0', '#386cb0', '#386cb0'])
ax.axhline(reference, color='#b44a45', linestyle='--', linewidth=1.5, label=f'Strict Equal Budget: {reference:.4f}')
for i, row in enumerate(dev):
    ax.text(i, row['fas'] + .003, f"{row['fas']:.4f}", ha='center', fontsize=10)
ax.set_xticks(range(len(dev)), [r['experiment'] for r in dev])
ax.set_ylim(0, .16)
ax.set_ylabel('FAS (higher is better)')
ax.set_title('Full Dev only — 32 requests / 16 focus-swap pairs per run', loc='left', fontweight='bold')
ax.legend(loc='upper left', frameon=False)
train = [r for r in records if r['split'] == 'train']
ax = axes[1]
ax.scatter(range(len(train)), [r['fas'] for r in train], color='#497f61', s=32)
ax.set_xticks(range(len(train)), [r['experiment'].replace('exp_', '') for r in train], rotation=45)
ax.set_xlabel('Experiment ID (controls and candidates retained)')
ax.set_ylabel('Train FAS — separate dataset')
ax.set_ylim(0, max(.10, max(r['fas'] for r in train) * 1.25))
ax.set_title('Train exploration only — fixed 8 articles; no Equal-Dev reference here', loc='left', fontweight='bold')
fig.suptitle('FocusAdapt research status — no validated final method', fontsize=16, fontweight='bold')
fig.supxlabel('Descriptive saved scores, not significance tests. Different historical GPU/configuration runs are not causal controls.\nHard budget/heading checks do not certify factual or prose quality; use paired reports for attribution.', fontsize=9)
fig.savefig(paths[2], dpi=220)
fig.savefig(paths[3])
plt.close(fig)
with paths[1].open('x') as stream:
    json.dump(dict(sources=sources, full_dev_runs=len(dev), train_runs=len(train),
                   strict_equal_dev_fas=reference,
                   plotting_packages={p: importlib.metadata.version(p) for p in ['matplotlib', 'numpy']},
                   command='PYTHONPATH=/tmp/focusadapt-plot-deps MPLCONFIGDIR=/tmp/focusadapt-mpl python outputs/strong_baseline/iterative_research/results_overview_20261117/plot_progress.py',
                   no_test_read=True, no_generation_or_rescoring=True), stream, indent=2)
    stream.write('\n')
print(f'Plotted {len(dev)} full Dev runs and {len(train)} Train runs.')
