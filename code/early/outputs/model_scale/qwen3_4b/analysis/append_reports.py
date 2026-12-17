import json
from pathlib import Path
from write_report import metrics_table, LABELS, ARMS
ROOT=Path(__file__).resolve().parents[4]
BASE=ROOT/'outputs/model_scale/qwen3_4b'
s=json.loads((BASE/'analysis/summary.json').read_text())
terminal=json.loads((BASE/'jobs/terminal.json').read_text())
assert terminal['state']=='COMPLETED' and terminal['exit_code']=='0:0'
assert (ROOT/'model-scaling-4b.md').exists()


def arm_section(arm,heading):
    dev=s['runs']['dev'][arm]; test=s['runs']['test'][arm]
    text=f'\n\n## {heading}\n\nExecuted 2026-11-17 (America/New_York). This is a new 4B experiment; all preceding 1.7B findings remain historical and unchanged.\n\n'
    text+='Pinned `Qwen/Qwen3-4B` SHA `1cfa9a7208912126459214e8b04321603b3df60c`, identical 4B tokenizer across methods, native BF16 on NVIDIA A10, greedy one beam, thinking disabled. Full Dev: 32 requests/16 pairs. Frozen Test: 64 requests/32 pairs, generated and evaluated once. Original eight metrics and pinned NLI/threshold 0.5 are unchanged.\n\n'
    text+=metrics_table([('Dev',dev['metrics']),('Test',test['metrics'])])
    text+=f"Complete nonempty structures: Dev {dev['diagnostics']['complete_nonempty']}/32; Test {test['diagnostics']['complete_nonempty']}/64. Punctuation-incomplete bodies: Dev {dev['diagnostics'].get('incomplete_bodies',0)}; Test {test['diagnostics'].get('incomplete_bodies',0)}. Raw outputs were not repaired or trimmed.\n\n"
    if arm=='simple_strict':
        text+='Method: unchanged strict-v2 equal slots and K calls. Larger capacity does not remove cap truncation or source-grounding errors. Historical same-method Test FAS was 0.119513; the new 4B Test point estimate is lower. Historical hardware differences prevent a clean causal size claim.\n\n'
    elif arm=='strong_direct':
        text+='Method: unchanged direct-prompting-strict-v2, one unconstrained call, global B−3 cap, original conservative parser. Missing headings remain unscored failures. It was retained for Test regardless of its Dev rank.\n\n'
    else:
        text+='Method: exact exp_022 prompt/config with the byte-identical v6 decoder. This is structure-constrained single-call generation, not plain Direct Prompting. Online punctuation can turn a truncated word or single letter into a superficially complete body; structure alone is not semantic success.\n\n'
    text+=f"Artifacts: `outputs/model_scale/qwen3_4b/{arm}/`. See [model-scaling-4b.md](model-scaling-4b.md) for same-size comparisons, B150/B250, per-topic shares, eligible pairs, examples, source-checked quality issues, memory/runtime, uncertainty, and the small matched 1.7B control. No 8B or M3 work was started.\n"
    return text


integration='\n\n## Qwen3-4B Model Scaling — Integration and Baselines\n\nExecuted 2026-11-17 (America/New_York). **Completed** all three preregistered 4B arms: Strict Equal Budget, frozen Direct Prompting, and frozen exp_022/v6 Structure-Constrained Strong. Slurm job `1546681` ended COMPLETED with exit 0:0 on NVIDIA A10. Each arm has 32 fully scored Dev requests and one 64-request frozen Test evaluation; pilot and matched 1.7B control artifacts are separate.\n\n'
integration+='Official 4B checkpoint SHA `1cfa9a7208912126459214e8b04321603b3df60c`; all checkpoint shard LFS hashes verified. New explicit `--model-config` keeps historical `configs/model.yaml` as default. The eight metrics are unchanged, with explicit matching tokenizer/provenance checks for 4B scoring. All 130 tests passed; 224 historical raw outputs passed read-only replay. Original data/config/environment/model/output artifacts are preserved.\n\n'
integration+=metrics_table([(phase.title()+' '+LABELS[a],s['runs'][phase][a]['metrics']) for phase in ('dev','test') for a in ARMS])
integration+='Same-size Test comparisons:\n\n'+metrics_table([(LABELS[a]+' minus S',s['comparisons']['test'][a]['delta']) for a in ARMS[1:]])
integration+='The complete findings, actual GPU memory and runtime, budget strata, article/pair deltas, exploratory uncertainty, unedited outputs, source-checked errors, and limitations are in [model-scaling-4b.md](model-scaling-4b.md). FAS remains a coverage proxy from the frozen, uncalibrated NLI judge. No 8B experiment, M3, or fine-tuning was performed.\n'
updates={'report.md':integration,
         'simple-baseline.md':arm_section('simple_strict','Qwen3-4B Simple Baseline'),
         'strong-baseline.md':arm_section('strong_direct','Qwen3-4B Strong Baseline (Direct Prompting)')+
                              arm_section('strong_constrained','Qwen3-4B Structure-Constrained Strong')}
for name,text in updates.items():
    path=ROOT/name
    assert '\n## Qwen3-4B' not in path.read_text(),f'4B section already exists: {name}'
for name,text in updates.items():
    with (ROOT/name).open('a') as stream:stream.write(text)
    print('Appended',name)
