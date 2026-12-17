from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import statistics
import sys

PROJECT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(PROJECT))
from scripts.score import compute_focus_swap_metrics, mean

ROOT=PROJECT/'outputs/model_scale/qwen3_4b'
ARMS=('simple_strict','strong_direct','strong_constrained')
KEYS=('focus_coverage','essential_coverage','focus_swap_token_share_gain','focus_swap_fact_coverage_gain',
      'budget_violation_rate','fas','focus_token_share','mean_budget_utilization')


def aggregate(rows):
    focus=mean(r['focus_coverage'] for r in rows)
    background=mean(r['essential_coverage'] for r in rows)
    shares=defaultdict(list)
    for r in rows:
        for k,v in r['topic_token_shares'].items(): shares[k].append(v)
    return dict(focus_coverage=focus,essential_coverage=background,
                fas=2*focus*background/(focus+background) if focus+background else 0.,
                budget_violation_rate=mean(r['budget_violated'] for r in rows),
                focus_token_share=mean(r['focus_token_share'] for r in rows),
                mean_budget_utilization=mean(r['budget_utilization'] for r in rows),
                mean_output_tokens=mean(r['output_tokens'] for r in rows),
                per_topic_token_shares={k:mean(v) for k,v in shares.items()},
                **compute_focus_swap_metrics(rows)['metrics'])


def diagnostics(predictions):
    values=Counter()
    lengths=[]; inference=[]; prompts=[]
    for r in predictions:
        audit=r['generation_metadata']; lengths.append(audit['actual_output_tokens'])
        if 'topics' in audit:
            entries=list(audit['topics'].values())
            values['complete_nonempty']+=all(not d['empty_body'] for d in entries)
            values['required_bodies']+=len(entries); values['parsed_bodies']+=len(entries)
            values['empty_bodies']+=sum(d['empty_body'] for d in entries)
            values['incomplete_bodies']+=sum(d['incomplete_sentence'] for d in entries)
            values['duplicate_headings']+=sum(d['duplicated_heading'] for d in entries)
        else:
            entries=[audit]; d=r['parser_diagnostics']
            values['complete_nonempty']+=d['structure_ok'] and not d['empty_body_topic_ids']
            values['required_bodies']+=len(r['required_topic_ids']); values['parsed_bodies']+=len(r['topic_sections'])
            values['empty_bodies']+=len(d['empty_body_topic_ids'])
            values['incomplete_bodies']+=sum(not v for v in d['section_sentence_complete'].values())
            values['duplicate_headings']+=d['duplicate_heading_occurrences']
            values['missing_bodies']+=len(d['unscored_topic_ids'])
            values['repeated_body_lines']+=d['repeated_body_line_count']
            values.update(e['reason'] for e in audit.get('constraint_events',[]))
        values['generation_calls']+=len(entries)
        values['cap_hits']+=sum(e['cap_hit'] for e in entries)
        inference.extend(e['inference_seconds'] for e in entries)
        prompts.extend(e['input_tokens'] for e in entries)
    return {**values,'requests':len(predictions),'lengths':lengths,'min_tokens':min(lengths),'max_tokens':max(lengths),
            'inference_seconds':sum(inference),'max_input_tokens':max(prompts),
            'request_seconds':sum(r['generation_metadata']['request_seconds'] for r in predictions)}


def delta(a,b): return {k:a[k]-b[k] if a[k] is not None and b[k] is not None else None for k in KEYS}


def uncertainty(a,b):
    
    docs=sorted({r['doc_id'] for r in a})
    ga={d:[r for r in a if r['doc_id']==d] for d in docs}
    gb={d:[r for r in b if r['doc_id']==d] for d in docs}
    rng=random.Random(53004); draws=[]
    def fas(rows):
        f=mean(r['focus_coverage'] for r in rows); e=mean(r['essential_coverage'] for r in rows)
        return 2*f*e/(f+e) if f+e else 0.
    for _ in range(5000):
        sample=rng.choices(docs,k=len(docs))
        draws.append(fas([r for d in sample for r in ga[d]])-fas([r for d in sample for r in gb[d]]))
    draws.sort()
    return {'method':'paired article bootstrap, 5000 draws, seed 53004, exploratory percentile interval; no significance claim',
            'articles':len(docs),'fas_delta':fas(a)-fas(b),'percentile_95':[draws[124],draws[4874]]}


def main():
    result={'runs':{},'comparisons':{},'historical':{},'matched_controls':{}}
    for phase in ('dev','test','control'):
        runs={}
        for arm in ARMS:
            folder=ROOT/arm/phase
            if not (folder/'score.json').exists(): continue
            score=json.loads((folder/'score.json').read_text())
            predictions=[json.loads(x) for x in (folder/'predictions.jsonl').read_text().splitlines()]
            rows=score['requests']; summary=aggregate(rows)
            for k in KEYS: assert abs(summary[k]-score['metrics'][k])<1e-12,k
            runs[arm]={'metrics':score['metrics'],'diagnostics':diagnostics(predictions),
                       'by_budget':{str(b):{'metrics':aggregate([r for r in rows if r['budget_tokens']==b]),
                           'diagnostics':diagnostics([r for r in predictions if r['budget_tokens']==b])} for b in sorted({r['budget_tokens'] for r in rows})},
                       'by_article':{d:aggregate([r for r in rows if r['doc_id']==d]) for d in sorted({r['doc_id'] for r in rows})},
                       'runtime':json.loads((folder/'predictions.jsonl.meta.json').read_text())['attempts'],
                       'generation_command':json.loads((folder/'generation_command.json').read_text()),
                       'score_command':json.loads((folder/'score_command.json').read_text()),
                       'rows':rows,'pairs':score['pairs'],'warnings':score['warnings']}
        result['runs'][phase]=runs
        result['comparisons'][phase]={}
        if 'simple_strict' in runs:
            simple=runs['simple_strict']
            for arm in ARMS[1:]:
                if arm not in runs: continue
                strong=runs[arm]
                pairs_s={r['pair_id']:r for r in simple['pairs']}
                result['comparisons'][phase][arm]={'delta':delta(strong['metrics'],simple['metrics']),
                   'by_budget':{b:delta(v['metrics'],simple['by_budget'][b]['metrics']) for b,v in strong['by_budget'].items()},
                   'by_article':{d:delta(v,simple['by_article'][d]) for d,v in strong['by_article'].items()},
                   'by_pair':{r['pair_id']:{k:r[k]-pairs_s[r['pair_id']][k] for k in ('focus_swap_token_share_gain','focus_swap_fact_coverage_gain')
                              if r[k] is not None and pairs_s[r['pair_id']][k] is not None} for r in strong['pairs']},
                   'uncertainty':uncertainty(strong['rows'],simple['rows'])}
    for arm,path in {'simple_strict':'outputs/simple_baseline/qwen3_1_7b_strict',
                     'strong_direct':'outputs/strong_baseline/qwen3_1_7b_direct_strict',
                     'strong_constrained':'outputs/strong_baseline/iterative_research/exp_022'}.items():
        result['historical'][arm]={}
        for phase in ('dev','test'):
            file=PROJECT/path/('score.json' if arm=='strong_constrained' else phase+'_score.json')
            if arm=='strong_constrained' and phase=='test': continue
            result['historical'][arm][phase]=json.loads(file.read_text())['metrics']
    for arm,control in result['runs']['control'].items():
        rows=result['runs']['dev'][arm]['rows']; ids={r['request_id'] for r in control['rows']}
        selected=aggregate([r for r in rows if r['request_id'] in ids])
        result['matched_controls'][arm]={'4b':selected,'1_7b':control['metrics'],'delta_4b_minus_1_7b':delta(selected,control['metrics'])}
    (ROOT/'analysis/summary.json').write_text(json.dumps(result,indent=2)+'\n')
    for phase,runs in result['runs'].items():
        for arm,run in runs.items():
            print(phase,arm,{k:round(run['metrics'][k],6) for k in KEYS}, 'complete',run['diagnostics']['complete_nonempty'])


if __name__=='__main__': main()
