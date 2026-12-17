from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import statistics
from scripts import budget_scaling as study, simple_baseline as simple, pure_strong as pure, score

ROOT = study.ROOT
ANALYSIS = ROOT/'analysis'


def records_for(method,budget,split):
    folder=ROOT/method/f'b{budget}'/split
    ref=folder/'reuse.json'
    path=folder/'predictions.jsonl'
    if ref.exists():
        reference=json.loads(ref.read_text())
        for name,h in reference['sources'].items():
            assert study.sha(study.PROJECT/name)==h
        path=study.PROJECT/f'outputs/model_scale/qwen3_4b/simple_strict/{split}/predictions.jsonl'
    return path,[r for r in score.read_jsonl(path) if r['budget_tokens']==budget]


def verify_decisions(predictions,result,facts,tok):
    gold={f['fact_id']:f for f in facts if f['verification_status']=='verified_by_team'}
    assert [r['request_id'] for r in result['requests']]==[r['request_id'] for r in predictions]
    for p,r in zip(predictions,result['requests']):
        for k in simple.PREDICTION_FIELDS: assert p[k]==r[k]
        assert r['output_tokens']==len(tok.encode(p['generated_text'],add_special_tokens=False))
        assert r['output_tokens']<=p['budget_tokens']
        for d in r['fact_decisions']:
            g=gold[d['fact_id']]
            assert g['doc_id']==p['doc_id']
            for k in ('claim','topic_id','is_essential'): assert d[k]==g[k]
            units=score.split_units(p['topic_sections'].get(d['topic_id'],''))
            expected=score.fact_status(d['max_entailment'],d['max_contradiction'],0.5) if units else 'uncovered'
            assert d['status']==expected
            for k in ('entailment_premise','contradiction_premise'):
                assert d[k] is None or d[k] in units
        assert r['focus_coverage']==score.coverage([d for d in r['fact_decisions'] if d['topic_id']==r['focus_topic_id']])
        assert r['essential_coverage']==score.coverage([d for d in r['fact_decisions'] if d['topic_id']!=r['focus_topic_id'] and d['is_essential']])
    aggregate=study.subset_score(result,predictions[0]['budget_tokens'])
    assert all(aggregate['metrics'][k]==result['metrics'][k] for k in study.METRICS)


def collect():
    protocol=study.verify_protocol()
    config,_,_,tok=study.model()
    runs=[]; all_lengths=[]; shares=[]; positions=[]; examples=[]; resources=[]
    for split,n in [('dev',16),('test',32)]:
        articles,requests=simple.load_inputs(study.DERIVED,split)
        facts=score.read_jsonl(study.DATA/split/'facts.jsonl')
        for method in study.METHODS:
            for b in study.BUDGETS:
                folder=ROOT/method/f'b{b}'/split
                path,records=records_for(method,b,split)
                requested=[r for r in requests if r['budget_tokens']==b]
                assert len(records)==n and [r['request_id'] for r in records]==[r['request_id'] for r in requested]
                assert all(c==2 for c in Counter(r['pair_id'] for r in records).values())
                meta=json.loads(path.with_suffix('.jsonl.meta.json').read_text())
                assert meta['status']=='complete'
                assert simple.digest(json.dumps(meta['identity'],sort_keys=True).encode())==meta['run_fingerprint']
                assert all(a['dtype']=='torch.bfloat16' for a in meta['attempts'])
                if method=='pure_strong':
                    for r,q in zip(records,requested): pure.validate_record(r,q,articles[q['doc_id']],tok,meta['run_fingerprint'])
                else:
                    root=study.DATA if b in (150,250) else study.DERIVED
                    _,all_requests=simple.load_inputs(root,split)
                    selected=all_requests if b in (150,250) else requested
                    identity,fingerprint=simple.run_identity(config,split,root,selected,path,'strict')
                    simple.prepare_output(path,identity,fingerprint,selected,articles,tok,True)
                audit=study.diagnostics(records,articles,tok)
                assert audit==json.loads((folder/'audit.json').read_text())
                result=json.loads((folder/'score.json').read_text())
                verify_decisions(records,result,facts,tok)
                run=result['run']; settings=protocol['scoring']
                assert run['threshold']==settings['threshold']
                assert all(run['nli'][k]==settings[k] for k in ('model_id','revision','batch_size','max_length'))
                assert run['nli']['dtype']=='torch.float32'
                ds=audit['requests']; lengths=[d['tokens'] for d in ds]
                row=dict(split=split,method=method,budget=b,requests=n,**{k:result['metrics'][k] for k in study.METRICS},
                    mean_tokens=statistics.mean(lengths),min_tokens=min(lengths),max_tokens=max(lengths),
                    complete_nonempty=sum(d['complete_nonempty'] for d in ds),
                    calls=sum(d['calls'] for d in ds),eos=sum(d['eos'] for d in ds),cap_hits=sum(d['cap_hits'] for d in ds),
                    missing_topics=sum(len(d['parser']['missing_topic_ids']) for d in ds),
                    empty_topics=sum(len(d['parser']['empty_body_topic_ids']) for d in ds),
                    reordered=sum(d['parser']['out_of_order'] for d in ds),
                    token_pairs=result['metrics']['eligible_pair_counts'][score.TOKEN_GAIN],
                    fact_pairs=result['metrics']['eligible_pair_counts'][score.FACT_GAIN],
                    essential_pairs=result['metrics']['essential_eligible_pair_count'],
                    nli_pairs=result['metrics']['nli_pair_count'],fact_status_counts=result['metrics']['fact_status_counts'])
                runs.append(row)
                for d in ds:
                    all_lengths.append(dict(split=split,method=method,**d))
                for t,v in result['metrics']['per_topic_token_shares'].items():
                    shares.append(dict(split=split,method=method,budget=b,topic_id=t,token_share=v))
                for pos in sorted({d['focus_position'] for d in ds}):
                    group=[d for d in ds if d['focus_position']==pos]
                    positions.append(dict(split=split,method=method,budget=b,focus_position=pos,requests=len(group),
                        focus_missing_or_empty=sum(d['focus_missing_or_empty'] for d in group),
                        incomplete_structure=sum(not d['complete_nonempty'] for d in group)))
                examples.extend(dict(split=split,method=method,budget=b,**r) for r in records[:2])
                resources.append(dict(split=split,method=method,budget=b,reused=b in (150,250) and method=='simple_strict',
                    attempts=meta['attempts'],generation_command=json.loads((folder/'generation_command.json').read_text()) if (folder/'generation_command.json').exists() else None,
                    score_command=json.loads((folder/'score_command.json').read_text()) if (folder/'score_command.json').exists() else None))
    protected=json.loads((ROOT/'setup/protected_sha256.json').read_text())
    changed=[p for p,h in protected.items() if study.sha(study.PROJECT/p)!=h]
    assert not changed,changed
    study.save(ANALYSIS/'validation.json',dict(status='complete',expected_requests=384,validated_requests=sum(r['requests'] for r in runs),
        new_dev_test_predictions=288,reused_predictions=96,train_smoke_predictions=16,
        protected_files=len(protected),changed_protected_files=changed,
        checks=['raw token streams and full-answer budgets','exact request coverage and paired focus identities','BF16 and pinned model/tokenizer identity',
                'unaltered NLI threshold/model/labels','gold membership and evidence premises','all eleven metrics reaggregated',
                'exact historical Simple code/prompt/input identity','all pre-existing protected artifacts unchanged']))
    study.save(ANALYSIS/'summary.json',runs)
    study.save(ANALYSIS/'lengths_and_structure.json',all_lengths)
    study.save(ANALYSIS/'focus_position.json',positions)
    study.save(ANALYSIS/'representative_answers.json',examples)
    study.save(ANALYSIS/'resources.json',resources)
    for name,rows in [('summary',runs),('topic_token_shares',shares),('focus_position',positions)]:
        with (ANALYSIS/(name+'.csv')).open('x') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n"); writer.writeheader(); writer.writerows(rows)
    return runs,examples,resources


def plots():
    import os
    import subprocess
    import sys
    interpreter=os.environ.get('BUDGET_PLOT_PYTHON',sys.executable)
    subprocess.run([interpreter,str(study.PROJECT/'scripts/plot_budget_scaling.py')],check=True,
                   env={**os.environ,'MPLCONFIGDIR':'/tmp/cis5300-budget-mplcache'})


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(str(x) for x in row)+' |' for row in rows])+'\n'


def write_report(runs,examples,resources):
    def get(split,method,b): return next(r for r in runs if (r['split'],r['method'],r['budget'])==(split,method,b))
    protocol=json.loads((ROOT/'protocol_v1.json').read_text())
    text=['# Qwen3-4B Pure Direct Prompting and Budget Scaling\n',
        'Completed fixed descriptive follow-on experiment, 2026-11-17. S is unchanged strict-v2 Simple Equal Budget; P is new pure single-call prompting. All 384 Dev/Test answers are accounted for: 288 newly generated and scored, plus 96 reused historical Simple answers. Another 16 Train answers were generated for correctness smoke tests. No 8B, constrained generation experiment, prompt search, hyperparameter tuning, or Milestone 3 work was run.\n',
        '## Frozen protocol and provenance\n',
        f'Qwen/Qwen3-4B revision `{protocol["model_config"]["revision"]}`, tokenizer from `models/Qwen3-4B`, native BF16, non-thinking, `do_sample=False`, `num_beams=1`, `repetition_penalty=1.0`. P makes exactly one ordinary `model.generate()` call per request, capped at B−3 new tokens. The margin is fixed across budgets; complete decoded text retains whitespace and is counted with `add_special_tokens=False`. Early EOS is allowed. There is no local quota, sentence limit, output repair, hidden retry, forced heading, or constrained logits processor. Missing sections are retained as failures.\n',
        'S directly calls the unchanged Simple implementation: K calls, equal slots, old single-sentence instructions, original heading/separator accounting. New B300/B500 requests replace only the numeric overall budget in legacy request text. P uses the same source, ordered required topics, focus and budget, but **not identical literal prompt text**: raw legacy `user_request` and `answer_format` are deliberately omitted because they impose local brevity. Full original article excerpts are supplied. Gold is used only for scoring.\n',
        f'Pure prompt SHA-256: `{protocol["prompt_sha256"]}`. Simple prompt SHA-256: `{protocol["simple_prompt_sha256"]}`. The exact frozen prompt is:\n\n```text\nSYSTEM:\n{pure.SYSTEM_PROMPT}\n\nUSER:\n{pure.USER_TEMPLATE}\n```\n',
        '[Protocol](outputs/budget_scaling/qwen3_4b/protocol_v1.json) fixes source/code/data/tokenizer hashes before new scores; [Test freeze](outputs/budget_scaling/qwen3_4b/test_freeze.json) preserves all completed Dev artifacts. [Derived requests](outputs/budget_scaling/qwen3_4b/requests_v1) retain original B150/B250 values and IDs and use deterministic B300/B500 IDs. Each budget has 16 Dev requests/8 pairs and 32 Test requests/16 pairs; articles remain disjoint. Train smoke uses the first two Train articles, both focus variants, B150/B500, both methods.\n',
        'Historical S150/S250 are reused by source/hash reference, without new generation or NLI. Their exact current Simple identity, prompts, tokenizer, raw tokens, BF16 metadata and source inputs match. The original score and essential-metric sidecar agree; budget-specific scores are aggregations of those same saved decisions. Each `simple_strict/b{150,250}/{dev,test}/reuse.json` records the proof and source hashes.\n',
        'All 11 evaluation definitions remain unchanged: pinned `cross-encoder/nli-deberta-v3-base` revision `6c749ce3425cd33b46d187e45b92bbf96ee12ec7`, FP32, threshold 0.5, batch size 16, maximum NLI length 512. The new runs use explicit 4B tokenizer paths. No gold relabeling or selective 60-case adjudications enter the scores.\n',
        '## All eleven metrics\n',
        'Values are fractions. FC = Focus Fact Coverage; EBC = Essential Background Coverage; TG = Focus-Swap Token Share Gain; FG = Focus-Swap Fact Coverage Gain; BVR = Budget Violation Rate; TS = mean focus Topic Token Share; BU = Budget Utilization; FEC = Focus Essential Coverage; EG = Focus-Swap Essential Fact Gain. FAS and E-FAS are the existing harmonic means. Topic-share metric also retains every topic’s share in [CSV](outputs/budget_scaling/qwen3_4b/analysis/topic_token_shares.csv) and every request’s shares in score JSONs.\n']
    for split in ('dev','test'):
        text.append('### '+split.title()+'\n')
        rows=[]
        for b in study.BUDGETS:
            s,p=get(split,'simple_strict',b),get(split,'pure_strong',b)
            for label,r in [('S',s),('P',p)]: rows.append([b,label]+[f'{r[k]:.6f}' for k in study.METRICS])
            rows.append([b,'P−S']+[f'{p[k]-s[k]:+.6f}' for k in study.METRICS])
        text.append(table(['B','Arm','FC','EBC','TG','FG','BVR','FAS','TS','BU','FEC','EG','E-FAS'],rows))
    text+=['## Actual length, stopping, and topic completeness\n',
        'Topic Completeness is a diagnostic, not a twelfth metric: exact in-order canonical headings with nonempty bodies and no unassigned prose. This is a mechanical nonempty check, **not a guarantee of meaningful or factual content**. Raw examples below expose truncation and substantive quality. EOS/cap rates use model calls as denominators (S has K calls per answer; P has one). A cap hit includes an EOS emitted at the last allowed position, if present.\n',
        table(['Split','Arm','B','Mean tokens','Range','Complete / answers','EOS / calls','Cap hits / calls','Token/fact/essential pairs'],
            [[r['split'],'S' if r['method']=='simple_strict' else 'P',r['budget'],f"{r['mean_tokens']:.2f}",f"{r['min_tokens']}–{r['max_tokens']}",
              f"{r['complete_nonempty']}/{r['requests']}",f"{r['eos']}/{r['calls']}",f"{r['cap_hits']}/{r['calls']}",
              f"{r['token_pairs']}/{r['fact_pairs']}/{r['essential_pairs']}"] for r in runs]),
        '![Budget curves](outputs/budget_scaling/qwen3_4b/analysis/budget_curves.png)\n\n[Vector PDF](outputs/budget_scaling/qwen3_4b/analysis/budget_curves.pdf). These are deterministic observed curves, not fitted models or causal estimates.\n',
        'Per-request raw lengths, EOS/cap events, missing/empty/duplicate/misordered headings and parser spans are in [lengths and structure](outputs/budget_scaling/qwen3_4b/analysis/lengths_and_structure.json). [Focus-position table](outputs/budget_scaling/qwen3_4b/analysis/focus_position.csv) separates absent/empty focus topics by their source position. Pair eligibility follows the original definitions; counts are shown above and skip reasons remain in score JSONs. Missing-topic fact coverage is zero, not silently excluded; token-share eligibility can differ when no section is parseable.\n',
        '## Interpretation\n']
    position_rows=json.loads((ANALYSIS/'focus_position.json').read_text())
    text.append('Focus-position diagnostic (source order; missing or empty focus / requests at that position):\n')
    text.append(table(['Split','Arm','B','Position: missing/requests'],
        [[r['split'],'S' if r['method']=='simple_strict' else 'P',r['budget'],
          '; '.join(f"{p['focus_position']}: {p['focus_missing_or_empty']}/{p['requests']}" for p in position_rows
                    if (p['split'],p['method'],p['budget'])==(r['split'],r['method'],r['budget']))] for r in runs]))
    for split in ('dev','test'):
        s0,s1=get(split,'simple_strict',150),get(split,'simple_strict',500)
        p0,p1=get(split,'pure_strong',150),get(split,'pure_strong',500)
        text.append(f"On {split.title()}, increasing B150→B500 changes P’s actual mean length {p0['mean_tokens']:.2f}→{p1['mean_tokens']:.2f}, focus essential coverage {p0['focus_essential_coverage']:.4f}→{p1['focus_essential_coverage']:.4f}, background essential coverage {p0['essential_coverage']:.4f}→{p1['essential_coverage']:.4f}, and E-FAS {p0['essential_fas']:.4f}→{p1['essential_fas']:.4f}. Complete nonempty structures change {p0['complete_nonempty']}/{p0['requests']}→{p1['complete_nonempty']}/{p1['requests']}. Essential focus-swap gain changes {p0['focus_swap_essential_fact_gain']:+.4f}→{p1['focus_swap_essential_fact_gain']:+.4f}; this must be distinguished from absolute coverage.\n")
        text.append(f"S’s actual mean length is {s0['mean_tokens']:.2f}→{s1['mean_tokens']:.2f}, with B500 utilization {s1['mean_budget_utilization']:.1%} and E-FAS {s0['essential_fas']:.4f}→{s1['essential_fas']:.4f}. Its preserved one-sentence instructions can limit use of larger budgets; this experiment intentionally leaves them unchanged. P−S at B500 is {p1['essential_fas']-s1['essential_fas']:+.4f} E-FAS and {p1['focus_swap_essential_fact_gain']-s1['focus_swap_essential_fact_gain']:+.4f} essential swap gain.\n")
    for split in ('dev','test'):
        p0,p1=get(split,'pure_strong',150),get(split,'pure_strong',500)
        text.append(f"At B500 on {split.title()}, P has {p1['eos']}/{p1['calls']} EOS stops and {p1['cap_hits']}/{p1['calls']} cap hits; S has {get(split,'simple_strict',500)['eos']}/{get(split,'simple_strict',500)['calls']} EOS stops across its separate topic calls. P's background essential coverage is {p1['essential_coverage']:.4f}, versus its focus essential coverage {p1['focus_essential_coverage']:.4f}. A large signed focus gain can therefore reflect selecting the focus and omitting backgrounds, rather than successfully adapting a complete multi-topic answer. E-FAS explicitly exposes that tradeoff through its background component.\n")
    text.append('The larger budget is a maximum, not a target. Where the generated stream reaches the cap, that cap binds the current continuation; it does not prove that giving still more tokens would make the model cover all required topics. Where EOS occurs earlier, the observed stopping/content selection is the immediate limit. S can naturally stop well below B500 because its unchanged prompt still asks for one concise sentence per topic. No per-topic length instructions were added to P in response to these failures.\n')
    text.append('Greater absolute coverage does not by itself demonstrate stronger preference adaptation: both focus variants may cover a topic better, making their difference smaller. The signed gains compare the same topic and essential-fact denominator in the two outputs. Source-order formatting failures can also suppress a late focus topic’s measured coverage. The stopping evidence, coverage curves and unedited answers must therefore be interpreted together.\n')
    text.append('## Source-checked qualitative observations\n\nThese checks illustrate specific outputs; they are not a new metric, a complete human evaluation, or changes to NLI labels. On Dev Electric motor with Components focus, P spends B150 and B500 on the Components excerpt and omits the other four required topics. The B500 response includes rotor/stator, laminations and windings details but still ends mid-sentence. With History focus at B150, P begins with History and omits Components, despite the source-order instruction. At B500 that History response changes the source dates **1740s and 1750s** to **740s and 750s**: copying much of the source does not guarantee exact factual preservation.\n\nS300/S500 on the same article retain all five nonempty sections but claim that a self-commutated motor uses electronic switching without brushes/commutators. The supplied Self-commutated motor excerpt describes brushed DC motors with an internal mechanical commutator and brush-related wear/sparking. Thus formal completeness is also insufficient evidence of correct or meaningful coverage. On Test Albert Einstein, S500 says “1922 Nobel Prize”, whereas the source distinguishes the 1921 prize from its award in 1922. P150 preserves that distinction in its Awards and honors passage but omits the other four required topics. At B500, the same P Awards-focused answer emits natural EOS after only **154 displayed tokens**, still omitting the other four required topics: this particular failure cannot be attributed to exhausting the 500-token upper limit. These fixed first-document examples expose different failures without changing any automated labels. The unedited first-focus examples follow, and both focus variants are in the linked JSON.\n')
    text.append('## Unedited representative answers\n\nFixed examples: first request of each split, both methods at B150 and B500. These are order-based examples, not selected for high scores; all first-document focus variants at all budgets are saved in [representative answers](outputs/budget_scaling/qwen3_4b/analysis/representative_answers.json). Fenced blocks preserve generated text.\n')
    for split in ('dev','test'):
        for b in (150,500):
            for method in study.METHODS:
                r=next(e for e in examples if (e['split'],e['method'],e['budget'])==(split,method,b))
                text.append(f"### {split.title()} / {method} / B{b} / `{r['request_id']}`\n\n```text\n"+r['generated_text']+'\n```\n')
    text+=['## GPU resources, verification and reproduction\n',
        '[Resources](outputs/budget_scaling/qwen3_4b/analysis/resources.json) records exact commands, elapsed seconds, model load time, peak GPU allocated/reserved memory, UUID, hardware, BF16, package versions, and Slurm IDs for every run. [GPU logs](outputs/budget_scaling/qwen3_4b/jobs) retain nvidia-smi time series and Slurm stdout/stderr. New prediction metadata stores the full prompt hash, generated token IDs, raw decoded text, stopping reasons and runtime for every call. Scores retain each fact’s maximum entailment/contradiction probabilities, their evidence premises, and the resulting decision.\n',
        'The pre-GPU core suite passed 175 tests, including nine new protocol tests; two later queue-guard tests also passed before launch. The final full suite passed 177 tests. [Validation](outputs/budget_scaling/qwen3_4b/analysis/validation.json) independently verifies exact split counts, request pairs, raw-token replay, complete displayed budgets, score membership and reaggregation, and historical preservation. Formal structure or low scores never trigger generation retries.\n',
        'Run from the repository root using `python`. This completed experiment’s paths are immutable; `prepare` and fresh runs refuse overwrites. To resume an interrupted arm, use exactly matching configuration and `run --resume`; saved requests are validated and not regenerated.\n\n```bash\npython -m unittest discover -s tests -v\npython -m scripts.budget_scaling prepare\nsbatch scripts/run_budget_scaling.sh\n# Job executes smoke → dev → freeze → test, stopping on failure.\npython -m scripts.budget_scaling run --method pure_strong --split dev --budget 500 --dry-run\n# Exact interrupted-arm recovery only:\npython -m scripts.budget_scaling run --method pure_strong --split dev --budget 500 --resume\npython -m venv /tmp/cis5300-budget-plots\n/tmp/cis5300-budget-plots/bin/python -m pip install -r outputs/budget_scaling/qwen3_4b/setup/plot_requirements.txt\nBUDGET_PLOT_PYTHON=/tmp/cis5300-budget-plots/bin/python python -m scripts.analyze_budget_scaling\npython -m scripts.verify_budget_completion\ngit diff --check\n```\n',
        '## Limitations\n',
        'This is a descriptive follow-on experiment: the previous 4B Test was already inspected. All new Test arms were predefined and run once, without Test selection, but Test is not an entirely untouched holdout. There are only eight Dev and sixteen Test articles, two focus choices per article, one checkpoint and greedy decoding. Budget increases are not a prompt optimization search. Historical Simple reuse can introduce hardware/runtime differences; its exact decoding configuration and token streams are verified, but timings across different hardware are not controlled speed comparisons.\n',
        'The unchanged DeBERTa judge is an imperfect semantic proxy with documented false entailment/contradiction and missed paraphrase. It scores annotated facts only, is sensitive to sentence splitting and canonical heading parsing, and does not prove that all generated claims are supported. Nonempty/trailing-punctuation diagnostics do not certify meaning or grammar. No human audit labels, gold revisions, threshold changes or new fact evaluator were used.\n']
    new=[r for r in resources if not r['reused']]
    attempts=[a for r in new for a in r['attempts']]
    runtime_rows=[]
    for split in ('dev','test'):
        group=[r for r in new if r['split']==split]
        runtime_rows.append([split, sum(next(x['requests'] for x in runs if (x['split'],x['method'],x['budget'])==(r['split'],r['method'],r['budget'])) for r in group),
            f"{sum(r['generation_command']['elapsed_seconds'] for r in group):.1f}",
            f"{sum(r['score_command']['elapsed_seconds'] for r in group):.1f}"])
    text.append('## Observed execution resources\n\nFigures use a separate temporary Python environment with Matplotlib 3.10.8; this does not alter inference/scoring dependencies. The plotting package list and installation log are retained under `setup/`. All new generation used Slurm job `1547819`, one NVIDIA L40S on `al-l40s-0.grasp.maas`, CUDA 12.8, PyTorch 2.10.0, Transformers 5.3.0 and SDPA. Each request ran once; no resumed or regenerated scored requests. The alternative Eaton candidate was cancelled before generation. Historical Simple keeps its original A10 provenance, so budget comparisons that reuse it are not a controlled GPU-hardware experiment.\n')
    text.append(table(['Split','New answers','Generation command seconds','Scoring command seconds'],runtime_rows))
    text.append(f"Peak new Dev/Test generation allocated memory: {max(a['runtime']['peak_allocated_bytes'] for a in attempts)/2**30:.3f} GiB; peak reserved memory: {max(a['runtime']['peak_reserved_bytes'] for a in attempts)/2**30:.3f} GiB. Timings include per-command loading/audit overhead; they are single-run observations. Raw GPU monitoring and model/score logs are retained.\n")
    path=study.PROJECT/'budget-scaling-4b.md'
    if path.exists():
        if '<!-- budget-scaling-4b: PARTIAL awaiting GPU -->' not in path.read_text():
            raise ValueError('Refusing to overwrite an existing final report')
        study.save(ANALYSIS/'prior_partial_report.json', {'text':path.read_text()})
        path.write_text('\n'.join(text))
    else:
        with path.open('x') as stream: stream.write('\n'.join(text))


def main():
    runs,examples,resources=collect()
    plots()
    write_report(runs,examples,resources)
    final_test=[r for r in runs if r['split']=='test' and r['budget']==500]
    s,p=final_test
    report=study.PROJECT/'report.md'
    marker='<!-- budget-scaling-4b: COMPLETE -->'
    if marker in report.read_text():
        raise ValueError('Completed experiment already summarized')
    summary=(f'\n\n## Qwen3-4B Pure Prompting and Budget Scaling — 2026-11-17 completed follow-on\n\n{marker}\n\n'
        'The fixed two-method, four-budget study completed all 384 Dev/Test requests '
        '(288 newly generated, 96 verified historical Simple reuses), after 175 passing unit tests '
        'and 16 Train GPU smoke requests. Simple strict-v2 remained unchanged; Pure Strong used '
        'the preregistered one-call prompt, without local quotas, constrained decoding or output repair. '
        'The same pinned Qwen3-4B tokenizer/checkpoint, BF16 and greedy settings were used, and '
        'all eleven existing metrics retain their original NLI model, threshold and gold labels.\n\n'
        f'At Test B500, Simple/Pure mean lengths were {s["mean_tokens"]:.2f}/{p["mean_tokens"]:.2f} tokens; '
        f'focus essential coverage {s["focus_essential_coverage"]:.4f}/{p["focus_essential_coverage"]:.4f}; '
        f'E-FAS {s["essential_fas"]:.4f}/{p["essential_fas"]:.4f}; '
        f'essential focus-swap gain {s["focus_swap_essential_fact_gain"]:+.4f}/{p["focus_swap_essential_fact_gain"]:+.4f}. '
        'Absolute factual coverage and focus adaptation are distinct outcomes. '
        'This is descriptive follow-on analysis because historical Test had already been inspected. '
        'See [budget-scaling-4b.md](budget-scaling-4b.md) for all eleven metrics at every budget, '
        'signed deltas, curves, stopping/structure diagnostics, raw examples, GPU provenance and limitations.\n')
    with report.open('a') as stream: stream.write(summary)
    print('All 384 Dev/Test predictions verified; reports generated.')


if __name__=='__main__': main()
