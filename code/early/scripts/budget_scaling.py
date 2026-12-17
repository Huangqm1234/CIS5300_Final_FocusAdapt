import argparse
from collections import Counter
from copy import deepcopy
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import yaml
from scripts import simple_baseline as simple, pure_strong as pure
from scripts.budget_requests import BUDGETS, VERSION, derive_requests
from scripts import score
from scripts.strong_baseline import parse_sections, required_topics

PROJECT = score.PROJECT_ROOT
ROOT = PROJECT / 'outputs/budget_scaling/qwen3_4b'
DATA = PROJECT / 'dataset/V1/M1_Data_Submission'
DERIVED = ROOT / 'requests_v1'
CONFIG = PROJECT / 'configs/model_qwen3_4b.yaml'
METHODS = ('simple_strict', 'pure_strong')
METRICS = ('focus_coverage', 'essential_coverage', 'focus_swap_token_share_gain',
           'focus_swap_fact_coverage_gain', 'budget_violation_rate', 'fas', 'focus_token_share',
           'mean_budget_utilization', 'focus_essential_coverage', 'focus_swap_essential_fact_gain', 'essential_fas')
FROZEN = ('scripts/budget_requests.py', 'scripts/pure_strong.py', 'scripts/budget_scaling.py',
          'scripts/simple_baseline.py', 'scripts/strong_baseline.py', 'scripts/token_budget.py',
          'scripts/score.py', 'scripts/essential_metrics.py', 'scripts/smoke_test_qwen3.py',
          'scripts/run_budget_scaling.sh', 'tests/test_budget_scaling.py',
          'configs/model_qwen3_4b.yaml', 'configs/scoring.yaml', 'scoring.md', 'essential-metrics.md', 'request.md')


def sha(path):
    import hashlib
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def model():
    config = yaml.safe_load(CONFIG.read_text())
    local, decoding = simple.check_model_config(config)
    tok, _ = score.load_output_tokenizer(local, config)
    return config, local, decoding, tok


def verify_protocol():
    protocol = json.loads((ROOT/'protocol_v1.json').read_text())
    for category in ('code_sha256', 'data_sha256', 'derived_sha256', 'tokenizer_sha256'):
        for name, expected in protocol[category].items():
            if sha(PROJECT/name) != expected:
                raise ValueError('Frozen asset changed: '+name)
    return protocol


def prepare():
    config, local, _, _ = model()
    doc_sets = []
    for split in ('train', 'dev', 'test'):
        articles, original = simple.load_inputs(DATA, split)
        doc_sets.append(set(articles))
        rows = derive_requests(original)
        folder = DERIVED/split
        folder.mkdir(parents=True, exist_ok=True)
        for name, payload in [('articles.jsonl', (DATA/split/'articles.jsonl').read_text()),
                              ('requests.jsonl', ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows))]:
            with (folder/name).open('x') as stream:
                stream.write(payload)
        simple.load_inputs(DERIVED, split)
        assert len(rows) == len(articles)*8
    assert all(not a & b for i, a in enumerate(doc_sets) for b in doc_sets[i+1:])
    checks = json.loads((PROJECT/'outputs/model_scale/qwen3_4b/setup/checkpoint_checksums.json').read_text())
    for name, entry in checks.items():
        if sha(local/name) != entry['sha256']:
            raise ValueError('Checkpoint differs: '+name)
    save(ROOT/'setup/checkpoint_verification.json', checks)
    tracked = subprocess.check_output(['git','ls-files','-z','outputs','dataset','scripts','configs'], cwd=PROJECT).decode().split('\0')
    save(ROOT/'setup/protected_sha256.json', {p:sha(PROJECT/p) for p in tracked if p and (PROJECT/p).is_file()})
    save(ROOT/'protocol_v1.json', dict(created_at_utc=simple.utc_now(),
        github_request_blob='9288ea93ab1ea098c4ee57caf754a36675278497',
        git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=PROJECT).decode().strip(),
        methods=METHODS, budgets=BUDGETS, model_config=config,
        prompt={'system':pure.SYSTEM_PROMPT,'user_template':pure.USER_TEMPLATE},
        prompt_sha256=simple.digest((pure.SYSTEM_PROMPT+'\n'+pure.USER_TEMPLATE).encode()),
        simple_prompt_sha256=simple.digest(('\n'.join(simple.prompt_template('strict')[1:])).encode()),
        code_sha256={p:sha(PROJECT/p) for p in FROZEN},
        data_sha256={str(p.relative_to(PROJECT)):sha(p) for s in ('train','dev','test') for p in (DATA/s).glob('*.jsonl')},
        derived_sha256={str(p.relative_to(PROJECT)):sha(p) for p in DERIVED.rglob('*.jsonl')},
        tokenizer_sha256={str((local/n).relative_to(PROJECT)):sha(local/n) for n in simple.TOKENIZER_SHA256},
        dataset_version=VERSION, decoding={'do_sample':False,'num_beams':1,'repetition_penalty':1.0,'dtype':'bfloat16','enable_thinking':False},
        pure_cap='B-3; decode new IDs skipping special tokens only; preserve whitespace; reject overflow; no repair',
        simple_policy='Unchanged strict-v2 K calls, equal allocations, legacy request and one-sentence prompt',
        normalization='P omits legacy user_request and answer_format; same source/required topics/focus/budget',
        metrics=METRICS, scoring=yaml.safe_load((PROJECT/'configs/scoring.yaml').read_text()),
        metric_definitions='Exact frozen scripts/score.py and scoring.md; all eleven, no NLI or label changes',
        smoke='First two Train articles, both focus requests, each method at B150 and B500; no score optimization',
        test_policy='Descriptive follow-on; historical Test already inspected. All new arms run once after Dev; no selection.'))
    print('Protocol frozen', flush=True)


def subset_score(saved, budget):
    
    rows = deepcopy([r for r in saved['requests'] if r['budget_tokens'] == budget])
    m = {}
    for key in ('focus_coverage','essential_coverage','overall_coverage','focus_token_share'):
        m[key] = score.mean(r[key] for r in rows)
    f,e = m['focus_coverage'],m['essential_coverage']
    m.update(fas=2*f*e/(f+e) if f+e else 0, fas_defined=True,
             mean_output_tokens=score.mean(r['output_tokens'] for r in rows),
             mean_budget_utilization=score.mean(r['budget_utilization'] for r in rows),
             budget_violation_rate=score.mean(r['budget_violated'] for r in rows),
             evaluated_requests=len(rows), eligible_requests={k:sum(r[k] is not None for r in rows)
                 for k in ('focus_coverage','essential_coverage','overall_coverage','focus_token_share')},
             per_topic_token_shares={t:score.mean(r['topic_token_shares'][t] for r in rows if t in r['topic_token_shares'])
                 for t in sorted({t for r in rows for t in r['required_topic_ids']})},
             nli_pair_count=sum(r['nli_pair_count'] for r in rows),
             fact_status_counts=dict(Counter(d['status'] for r in rows for d in r['fact_decisions'])))
    m['fas_percent'] = m['fas']*100
    swap = score.compute_focus_swap_metrics(rows)
    m.update(swap['metrics'])
    return score.add_essential_metrics(dict(metrics=m, requests=rows, pairs=swap['pairs'], warnings=swap['warnings'],
        run=saved['run'], reuse_note='Budget subset of immutable saved decisions; no new inference'))


def reuse(split, tok, config):
    folder = PROJECT/'outputs/model_scale/qwen3_4b/simple_strict'/split
    output = folder/'predictions.jsonl'
    articles, requests = simple.load_inputs(DATA, split)
    identity, fingerprint = simple.run_identity(config,split,DATA,requests,output,'strict')
    records, meta, _ = simple.prepare_output(output,identity,fingerprint,requests,articles,tok,True)
    assert meta['status'] == 'complete' and len(records) == len(requests)
    assert all(a['dtype']=='torch.bfloat16' for a in meta['attempts'])
    original = json.loads((folder/'score.json').read_text())
    sidecar_path = PROJECT/f'outputs/evaluation/essential_metrics_extension/qwen3_4b_S_{split}.json'
    sidecar = json.loads(sidecar_path.read_text())
    augmented = score.add_essential_metrics(original)
    assert all(augmented[k] == sidecar[k] for k in augmented)
    scoring = yaml.safe_load((PROJECT/'configs/scoring.yaml').read_text())
    assert original['run']['threshold'] == scoring['threshold']
    assert all(original['run']['nli'][k] == scoring[k] for k in ('model_id','revision','batch_size','max_length'))
    assert original['run']['nli']['dtype'] == 'torch.float32'
    assert [r['request_id'] for r in original['requests']] == [r['request_id'] for r in records]
    for b in (150,250):
        dest = ROOT/'simple_strict'/f'b{b}'/split
        paths = [output,output.with_suffix('.jsonl.meta.json'),folder/'score.json',sidecar_path]
        save(dest/'reuse.json', dict(status='verified', sources={str(p.relative_to(PROJECT)):sha(p) for p in paths},
            budget=b, selected_request_ids=[r['request_id'] for r in records if r['budget_tokens']==b],
            model_method_tokenizer_raw_stream_score_identity='passed; current Simple identity exactly equals historical identity',
            new_generation_calls=0,new_nli_calls=0))
        save(dest/'score.json', subset_score(sidecar,b))
        save(dest/'audit.json', diagnostics([r for r in records if r['budget_tokens']==b],articles,tok))


def diagnostics(records, articles, tok):
    result = []
    for r in records:
        text = r['generated_text']
        sections, d = parse_sections(text, required_topics(r,articles[r['doc_id']]))
        n = len(tok.encode(text,add_special_tokens=False))
        assert n == r['generation_metadata']['actual_output_tokens'] and n <= r['budget_tokens']
        calls = list(r['generation_metadata']['topics'].values()) if 'topics' in r['generation_metadata'] else [r['generation_metadata']]
        nonempty = [t for t,s in sections.items() if ''.join(s.splitlines(keepends=True)[1:]).strip()]
        result.append(dict(request_id=r['request_id'], budget=r['budget_tokens'],tokens=n,
            focus_position=r['required_topic_ids'].index(r['focus_topic_id'])+1,
            focus_missing_or_empty=r['focus_topic_id'] not in nonempty,
            complete_nonempty=d['structure_ok'] and len(nonempty)==len(r['required_topic_ids']),
            nonempty_topics=nonempty,parser=d,calls=len(calls),eos=sum(c['finish_reason']=='eos' for c in calls),
            cap_hits=sum(c['cap_hit'] for c in calls),finish_reasons=[c['finish_reason'] for c in calls]))
    return dict(count=len(records),pairs=len({r['pair_id'] for r in records}), requests=result)


def run_one(method, split, budget, max_pairs=None, resume=False, dry_run=False):
    verify_protocol()
    config, local, decoding, tok = model()
    articles, requests = simple.load_inputs(DERIVED,split)
    requests = simple.select_pairs([r for r in requests if r['budget_tokens']==budget],max_pairs)
    if dry_run:
        r = requests[0]
        messages = pure.build_messages(r,articles[r['doc_id']]) if method=='pure_strong' else simple.build_messages(
            r,articles[r['doc_id']],simple.section_plan(r,articles[r['doc_id']],tok,'strict')[0],'strict')
        print(json.dumps(dict(requests=len(requests),first_prompt=messages),indent=2))
        return
    if method=='simple_strict' and budget in (150,250) and split!='train':
        raise ValueError('Historical Simple must be reused, never regenerated')
    if split=='test':
        freeze=json.loads((ROOT/'test_freeze.json').read_text())
        assert freeze['protocol_sha256']==sha(ROOT/'protocol_v1.json')
        for name,h in freeze['dev_sha256'].items():
            assert sha(ROOT/name)==h
    output = ROOT/method/f'b{budget}'/split/'predictions.jsonl'
    if max_pairs is not None and split!='train':
        raise ValueError('Partial Dev/Test runs are not permitted')
    identity, fingerprint = simple.run_identity(config,split,DERIVED,requests,output,'strict')
    if method=='simple_strict':
        simple.run_generation(output,requests,articles,tok,config,identity,fingerprint,resume)
        simple.prepare_output(output,identity,fingerprint,requests,articles,tok,True)
    else:
        identity.update(method=pure.METHOD,prompt_sha256=simple.digest((pure.SYSTEM_PROMPT+'\n'+pure.USER_TEMPLATE).encode()),
            prompt_version=pure.METHOD,implementation_sha256=sha(PROJECT/'scripts/pure_strong.py'),
            protocol_sha256=sha(ROOT/'protocol_v1.json'),cleanup='skip special tokens only; no stripping',
            mode='pure',safety_cap_rule='B-3',sentence_early_stopping=False)
        fingerprint=simple.digest(json.dumps(identity,sort_keys=True).encode())
        output.parent.mkdir(parents=True,exist_ok=True)
        with output.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            meta_path=output.with_suffix('.jsonl.meta.json')
            if (output.exists() or meta_path.exists()) and not resume:
                raise ValueError('Existing output; use exact --resume')
            if resume:
                meta=json.loads(meta_path.read_text())
                if meta['identity']!=identity or meta['run_fingerprint']!=fingerprint:
                    raise ValueError('Resume fingerprint mismatch')
                records=score.read_jsonl(output) if output.exists() else []
                if [r['request_id'] for r in records]!=[r['request_id'] for r in requests[:len(records)]]:
                    raise ValueError('Resume requires exact prefix')
                for r,q in zip(records,requests):
                    pure.validate_record(r,q,articles[q['doc_id']],tok,fingerprint)
            else:
                records=[]
                meta=dict(identity=identity,run_fingerprint=fingerprint,attempts=[])
            if len(records)<len(requests):
                from scripts.smoke_test_qwen3 import environment_info
                attempt=dict(started_at_utc=simple.utc_now(),environment=environment_info(),slurm_job_id=os.getenv('SLURM_JOB_ID'),resumed_requests=len(records))
                meta['attempts'].append(attempt)
                meta['status']='running'
                simple.write_metadata(meta_path,meta)
                generator=None
                try:
                    generator=simple.Generator(local,tok,decoding,require_bf16=True)
                    attempt.update(dtype=generator.dtype,device=str(generator.device),decoding=decoding)
                    for q in requests[len(records):]:
                        r=pure.generate_request(q,articles[q['doc_id']],tok,generator,fingerprint)
                        records.append(r)
                        simple.atomic_write(output,''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in records))
                        meta['completed_requests']=len(records)
                        simple.write_metadata(meta_path,meta)
                        print(f'{len(records)}/{len(requests)} {q["request_id"]} tokens={r["generation_metadata"]["actual_output_tokens"]}',flush=True)
                    meta['status']='complete'
                except BaseException as error:
                    meta['status']='failed'; attempt['error']=repr(error)
                    raise
                finally:
                    if generator is not None: attempt['runtime']=generator.runtime_metrics()
                    attempt['finished_at_utc']=simple.utc_now()
                    simple.write_metadata(meta_path,meta)
    audit=diagnostics(score.read_jsonl(output),articles,tok)
    if not output.with_name('audit.json').exists(): save(output.with_name('audit.json'),audit)


def command(label, argv, folder):
    folder.mkdir(parents=True,exist_ok=True)
    start=perf_counter()
    with (folder/(label+'.log')).open('x') as log:
        proc=subprocess.run(argv,cwd=PROJECT,stdout=log,stderr=subprocess.STDOUT)
    save(folder/(label+'_command.json'),dict(argv=argv,exit_code=proc.returncode,elapsed_seconds=perf_counter()-start,
        finished_at_utc=simple.utc_now(),slurm_job_id=os.getenv('SLURM_JOB_ID')))
    if proc.returncode: raise RuntimeError(f'{label} failed; see {folder}')


def phase(split):
    verify_protocol()
    if split!='train':
        assert json.loads((ROOT/'smoke_passed.json').read_text())['status']=='passed'
        _,_,_,tok=model()
        reuse(split,tok,yaml.safe_load(CONFIG.read_text()))
    for method in METHODS:
        budgets=(150,500) if split=='train' else ((300,500) if method=='simple_strict' else BUDGETS)
        for b in budgets:
            folder=ROOT/method/f'b{b}'/split
            args=[sys.executable,'-m','scripts.budget_scaling','run','--method',method,'--split',split,'--budget',str(b)]
            if split=='train': args+=['--max-pairs','2']
            command('generation',args,folder)
            if split!='train':
                command('score',[sys.executable,'-m','scripts.score','--predictions',str(folder/'predictions.jsonl'),
                    '--gold-facts',str(DATA/split/'facts.jsonl'),'--model-config',str(CONFIG),
                    '--tokenizer-path',str(PROJECT/'models/Qwen3-4B'),'--output-json',str(folder/'score.json'),
                    '--local-files-only','--device','cuda'],folder)
            print(split,method,b,'completed',flush=True)
    if split=='train':
        save(ROOT/'smoke_passed.json',dict(status='passed',finished_at_utc=simple.utc_now(),requests=16,
            protocol_sha256=sha(ROOT/'protocol_v1.json'),note='Correctness only; no scores used'))


def freeze():
    verify_protocol()
    for method in METHODS:
        for b in BUDGETS:
            folder=ROOT/method/f'b{b}'/'dev'
            result=json.loads((folder/'score.json').read_text())
            assert result['metrics']['evaluated_requests']==16
            assert all(k in result['metrics'] for k in METRICS)
            assert json.loads((folder/'audit.json').read_text())['count']==16
    save(ROOT/'test_freeze.json',dict(created_at_utc=simple.utc_now(),protocol_sha256=sha(ROOT/'protocol_v1.json'),
        decision='Run every predefined arm once; no selection or prompt change',
        dev_sha256={str(p.relative_to(ROOT)):sha(p) for m in METHODS for b in BUDGETS
            for p in (ROOT/m/f'b{b}'/'dev').iterdir() if p.is_file() and not p.name.endswith('.lock')}))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['prepare','smoke','dev','freeze','test','run'])
    parser.add_argument('--method',choices=METHODS)
    parser.add_argument('--split',choices=['train','dev','test'])
    parser.add_argument('--budget',type=int,choices=BUDGETS)
    parser.add_argument('--max-pairs',type=int)
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--resume',action='store_true')
    a=parser.parse_args()
    if a.phase=='prepare': prepare()
    elif a.phase=='freeze': freeze()
    elif a.phase=='run':
        if a.method is None or a.split is None or a.budget is None: parser.error('run requires method, split, budget')
        run_one(a.method,a.split,a.budget,a.max_pairs,a.resume,a.dry_run)
    else: phase('train' if a.phase=='smoke' else a.phase)


if __name__=='__main__': main()
