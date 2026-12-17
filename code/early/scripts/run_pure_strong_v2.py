import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import yaml
from scripts import simple_baseline as simple, pure_strong_v2 as pure, score
from scripts import budget_scaling as old
from scripts.budget_requests import BUDGETS, derive_requests

PROJECT, DATA, DERIVED, CONFIG = old.PROJECT, old.DATA, old.DERIVED, old.CONFIG
ROOT = PROJECT / 'outputs/budget_scaling_v2/qwen3_4b'
ARM = ROOT / 'pure_strong_v2'
sha, save = old.sha, old.save
FROZEN = ('scripts/pure_strong_v2.py', 'scripts/run_pure_strong_v2.py',
          'scripts/run_pure_strong_v2.sh', 'tests/test_pure_strong_v2.py')


def verify_protocol():
    protocol = json.loads((ROOT/'protocol_v2.json').read_text())
    for category in ('code_sha256', 'data_sha256', 'derived_sha256', 'tokenizer_sha256', 'control_sha256'):
        for name, expected in protocol[category].items():
            if sha(PROJECT/name) != expected:
                raise ValueError('Frozen asset changed: '+name)
    return protocol


def prepare():
    config, local, _, _ = old.model()
    previous = json.loads((old.ROOT/'protocol_v1.json').read_text())

    frozen = {p:h for p,h in previous['code_sha256'].items()
              if p not in ('request.md', 'tests/test_budget_scaling.py')}
    for category in ('data_sha256', 'derived_sha256', 'tokenizer_sha256'):
        for name, expected in previous[category].items():
            if sha(PROJECT/name) != expected:
                raise ValueError('Historical data/tokenizer changed: '+name)
    for name, expected in frozen.items():
        if sha(PROJECT/name) != expected:
            raise ValueError('Historical implementation changed: '+name)
    checks = json.loads((PROJECT/'outputs/model_scale/qwen3_4b/setup/checkpoint_checksums.json').read_text())
    for name, entry in checks.items():
        if sha(local/name) != entry['sha256']:
            raise ValueError('Checkpoint differs: '+name)
    save(ROOT/'setup/checkpoint_verification.json', checks)
    docs = []
    for split in ('train','dev','test'):
        articles, original = simple.load_inputs(DATA, split)
        derived_articles, requests = simple.load_inputs(DERIVED, split)
        assert articles == derived_articles and requests == derive_requests(original)
        docs.append(set(articles))
    assert all(not a & b for i,a in enumerate(docs) for b in docs[i+1:])
    controls = {}
    for method in old.METHODS:
        for b in BUDGETS:
            for split in ('dev','test'):
                folder = old.ROOT/method/f'b{b}'/split
                for p in folder.iterdir():
                    if p.is_file() and not p.name.endswith('.lock'):
                        controls[str(p.relative_to(PROJECT))] = sha(p)
                if (folder/'reuse.json').exists():
                    for name,h in json.loads((folder/'reuse.json').read_text())['sources'].items():
                        assert sha(PROJECT/name) == h
                        controls[name] = h
    frozen.update({p:sha(PROJECT/p) for p in (*FROZEN, 'request.md', 'tests/test_budget_scaling.py')})
    save(ROOT/'protocol_v2.json', dict(created_at_utc=simple.utc_now(),
        git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=PROJECT).decode().strip(),
        github_request_blob='4ef328d617851b6e38f059a66491c2ff495ef4d0', method=pure.METHOD,
        budgets=BUDGETS, model_config=config, checkpoint_sha256=checks,
        prompt={'system':pure.SYSTEM_PROMPT,'user_template':pure.USER_TEMPLATE},
        prompt_sha256=simple.digest((pure.SYSTEM_PROMPT+'\n'+pure.USER_TEMPLATE).encode()),
        code_sha256=frozen, control_sha256=controls,
        **{k:previous[k] for k in ('data_sha256','derived_sha256','tokenizer_sha256')},
        decoding={'do_sample':False,'num_beams':1,'repetition_penalty':1.0,'dtype':'bfloat16','enable_thinking':False},
        generation_calls_per_request=1, cap='B-3; natural EOS; preserve decoded whitespace; no repair',
        normalization='Exact requested canonical User request; raw user_request/answer_format omitted; full source included',
        controls='Read-only historical S/P1 scores and predictions; no generation or NLI rerun',
        metrics=old.METRICS, scoring=yaml.safe_load((PROJECT/'configs/scoring.yaml').read_text()),
        smoke='First two Train pairs at B150 and B500, eight answers; correctness only, no scores',
        test_policy='Descriptive follow-up: Test previously inspected; no prompt/model selection'))
    print('Protocol frozen', flush=True)


def identity_for(config, split, requests, output):
    identity, _ = simple.run_identity(config,split,DERIVED,requests,output,'strict')

    for key in ('boundary_margin_tokens','section_separator'):
        identity.pop(key)
    identity.update(method=pure.METHOD,prompt_sha256=simple.digest((pure.SYSTEM_PROMPT+'\n'+pure.USER_TEMPLATE).encode()),
        prompt_version=pure.METHOD,implementation_sha256=sha(PROJECT/'scripts/pure_strong_v2.py'),
        protocol_sha256=sha(ROOT/'protocol_v2.json'),cleanup='skip special tokens only; no stripping',
        mode='pure_strong_v2',safety_cap_rule='B-3',generation_calls_per_request=1,
        sentence_early_stopping=False)
    return identity, simple.digest(json.dumps(identity,sort_keys=True).encode())


def read_resume(output, identity, fingerprint, requests, articles, tok):
    meta = json.loads(output.with_suffix('.jsonl.meta.json').read_text())
    if meta['identity'] != identity or meta['run_fingerprint'] != fingerprint:
        raise ValueError('Resume fingerprint mismatch')
    records = score.read_jsonl(output) if output.exists() else []
    if [r['request_id'] for r in records] != [r['request_id'] for r in requests[:len(records)]]:
        raise ValueError('Resume requires exact prefix')
    for r,q in zip(records,requests):
        pure.validate_record(r,q,articles[q['doc_id']],tok,fingerprint)
    return records, meta


def run_one(split, budget, resume=False):
    verify_protocol()
    if split != 'train':
        smoke = json.loads((ROOT/'smoke_passed.json').read_text())
        assert smoke['status']=='passed' and smoke['protocol_sha256']==sha(ROOT/'protocol_v2.json')
    if split == 'test':
        freeze = json.loads((ROOT/'test_freeze.json').read_text())
        assert freeze['protocol_sha256']==sha(ROOT/'protocol_v2.json')
        for name,h in freeze['dev_sha256'].items():
            assert sha(ROOT/name)==h
    config,local,decoding,tok = old.model()
    articles,requests = simple.load_inputs(DERIVED,split)
    requests = simple.select_pairs([r for r in requests if r['budget_tokens']==budget],2 if split=='train' else None)
    output = ARM/f'b{budget}'/split/'predictions.jsonl'
    identity,fingerprint = identity_for(config,split,requests,output)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        meta_path=output.with_suffix('.jsonl.meta.json')
        if output.exists() or meta_path.exists():
            if not resume: raise ValueError('Existing output; use exact --resume')
            records,meta=read_resume(output,identity,fingerprint,requests,articles,tok)
        else:
            records=[]
            meta=dict(identity=identity,run_fingerprint=fingerprint,attempts=[])
        if len(records)<len(requests):
            from scripts.smoke_test_qwen3 import environment_info
            attempt=dict(started_at_utc=simple.utc_now(),environment=environment_info(),
                         slurm_job_id=os.getenv('SLURM_JOB_ID'),resumed_requests=len(records))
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
        elif meta['status'] != 'complete':
            meta.update(status='complete',completed_requests=len(records))
            simple.write_metadata(meta_path,meta)
        audit=old.diagnostics(records,articles,tok)
        audit_path=output.with_name('audit.json')
        if audit_path.exists():
            assert json.loads(audit_path.read_text())==audit
        else: save(audit_path,audit)


def command(label, argv, folder):

    suffix=1
    while (folder/f'{label}_{suffix}.log').exists(): suffix+=1
    old.command(f'{label}_{suffix}',argv,folder)


def phase(split):
    verify_protocol()
    for b in ((150,500) if split=='train' else BUDGETS):
        folder=ARM/f'b{b}'/split
        command('generation',[sys.executable,'-m','scripts.run_pure_strong_v2','run',
            '--split',split,'--budget',str(b),'--resume'],folder)
        if split!='train' and not (folder/'score.json').exists():


            pending=folder/'score.pending.json'
            if pending.exists(): raise ValueError('Inspect prior unpublished score before resuming')
            command('score',[sys.executable,'-m','scripts.score','--predictions',str(folder/'predictions.jsonl'),
                '--gold-facts',str(DATA/split/'facts.jsonl'),'--model-config',str(CONFIG),
                '--tokenizer-path',str(PROJECT/'models/Qwen3-4B'),'--output-json',str(pending),
                '--local-files-only','--device','cuda'],folder)
            os.link(pending,folder/'score.json')
            pending.unlink()
        print(split,b,'completed',flush=True)
    if split=='train' and not (ROOT/'smoke_passed.json').exists():
        save(ROOT/'smoke_passed.json',dict(status='passed',finished_at_utc=simple.utc_now(),requests=8,
            protocol_sha256=sha(ROOT/'protocol_v2.json'),note='Correctness only; no scores used'))


def freeze():
    verify_protocol()
    hashes={}
    for b in BUDGETS:
        folder=ARM/f'b{b}'/'dev'
        result=json.loads((folder/'score.json').read_text())
        assert result['metrics']['evaluated_requests']==16
        assert all(k in result['metrics'] for k in old.METRICS)
        assert json.loads((folder/'audit.json').read_text())['count']==16
        hashes.update({str(p.relative_to(ROOT)):sha(p) for p in folder.iterdir()
                       if p.is_file() and not p.name.endswith('.lock')})
    path=ROOT/'test_freeze.json'
    if path.exists():
        saved=json.loads(path.read_text())
        assert saved['protocol_sha256']==sha(ROOT/'protocol_v2.json') and saved['dev_sha256']==hashes
    else:
        save(path,dict(created_at_utc=simple.utc_now(),protocol_sha256=sha(ROOT/'protocol_v2.json'),
            decision='Run fixed v2 at all four Test budgets; no selection or prompt change',dev_sha256=hashes))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['prepare','smoke','dev','freeze','test','run'])
    parser.add_argument('--split',choices=['train','dev','test'])
    parser.add_argument('--budget',type=int,choices=BUDGETS)
    parser.add_argument('--resume',action='store_true')
    a=parser.parse_args()
    if a.phase=='prepare': prepare()
    elif a.phase=='freeze': freeze()
    elif a.phase=='run':
        if a.split is None or a.budget is None: parser.error('run requires split and budget')
        run_one(a.split,a.budget,a.resume)
    else: phase('train' if a.phase=='smoke' else a.phase)


if __name__=='__main__': main()
