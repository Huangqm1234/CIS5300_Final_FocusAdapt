import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import yaml
from scripts import simple_baseline as simple, strong_baseline as direct, iterative_strong as constrained
from scripts.score import PROJECT_ROOT, load_output_tokenizer, read_jsonl

ROOT = PROJECT_ROOT / 'outputs/model_scale/qwen3_4b'
CONFIG = PROJECT_ROOT / 'configs/model_qwen3_4b.yaml'
DATA = PROJECT_ROOT / 'dataset/V1/M1_Data_Submission'
ARMS = ('simple_strict', 'strong_direct', 'strong_constrained')
EXPERIMENT = ROOT / 'constrained_exp022.json'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write('\n')


def now():
    return datetime.now(timezone.utc).isoformat()


def code_hashes():
    paths = list((PROJECT_ROOT / 'scripts').glob('*.py')) + [CONFIG, PROJECT_ROOT / 'configs/scoring.yaml']
    return {str(p.relative_to(PROJECT_ROOT)): sha(p) for p in paths}


def verify_protocol():
    protocol = json.loads((ROOT / 'protocol.json').read_text())
    if protocol['code_sha256'] != code_hashes():
        raise ValueError('Code/config differs from preregistered protocol')
    for name, expected in protocol['data_sha256'].items():
        if sha(PROJECT_ROOT / name) != expected:
            raise ValueError('Dataset changed: ' + name)
    if sha(EXPERIMENT) != protocol['experiment_sha256']:
        raise ValueError('Constrained experiment changed')
    return protocol


def prepare():
    config = yaml.safe_load(CONFIG.read_text())
    local, _ = simple.check_model_config(config)
    info = json.loads((ROOT / 'setup/hub_resolution.json').read_text())
    checks = {}
    for entry in info['files']:
        path = local / entry['name']
        actual = sha(path)
        assert path.stat().st_size == entry['size'], path
        if entry['lfs']:
            assert actual == entry['lfs']['sha256'], path
        checks[entry['name']] = {'sha256': actual, 'bytes': path.stat().st_size, 'lfs_verified': bool(entry['lfs'])}
    save(ROOT / 'setup/checkpoint_checksums.json', checks)
    tok, _ = load_output_tokenizer(local, config)
    old_config = yaml.safe_load((PROJECT_ROOT / 'configs/model.yaml').read_text())
    old, _ = load_output_tokenizer(PROJECT_ROOT / old_config['local_dir'], old_config)
    articles, requests = simple.load_inputs(DATA, 'dev')
    strings = ['.', '\n\n', '### Components\n', '<think>\n\n</think>\n\n', 'The rotor converts electromagnetic force into mechanical power.']
    strings += [t['text'] for a in articles.values() for t in a['topics']]
    strings += [t['label'] for a in articles.values() for t in a['topics']]
    strings += [r['user_request'] for r in requests]
    comparisons = [{'sha256': simple.digest(s.encode()), 'tokens_4b': len(tok.encode(s, add_special_tokens=False)),
                    'identical_ids': tok.encode(s, add_special_tokens=False) == old.encode(s, add_special_tokens=False)} for s in strings]
    template = tok.apply_chat_template([{'role':'user','content':'Reply briefly.'}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
    assert template.endswith('<think>\n\n</think>\n\n')
    assert len(tok.encode('.', add_special_tokens=False)) == 1
    experiment = json.loads((PROJECT_ROOT / 'outputs/strong_baseline/iterative_research/exp_022/config.json').read_text())
    experiment['decoder_snapshot'] = 'exp_022_v6'
    save(EXPERIMENT, experiment)
    original_decoder = PROJECT_ROOT / 'outputs/strong_baseline/iterative_research/hardware_controlled_20261117/v6/scripts/constrained_decoding.py'
    assert sha(original_decoder) == sha(PROJECT_ROOT / 'scripts/constrained_decoding_exp022.py')
    from scripts.constrained_decoding_exp022 import SectionConstraint
    heading_checks = []
    for r in requests:
        topics = direct.required_topics(r, articles[r['doc_id']])
        c = SectionConstraint(tok, topics, r['focus_topic_id'], r['budget_tokens'], r['budget_tokens']-3, 0,
                              tok.eos_token_id, **experiment['decoder'])
        c._vocabulary(json.loads((local/'config.json').read_text())['vocab_size'])
        assert c._start_ids and c.period_support_ids
        assert all(0 <= i < len(tok) for h in c.headings for i in h)
        heading_checks.append({'request_id':r['request_id'], 'heading_tokens':list(map(len,c.headings))})
    save(ROOT / 'setup/tokenizer_compatibility.json', {'comparisons':comparisons, 'template':template,
         'all_ids_identical':all(x['identical_ids'] for x in comparisons), 'special_tokens':tok.special_tokens_map,
         'all_special_ids':tok.all_special_ids, 'eos_token_id':tok.eos_token_id, 'pad_token_id':tok.pad_token_id,
         'generation_config':json.loads((local/'generation_config.json').read_text()), 'headings':heading_checks,
         'tokenizer_sha256':{n:sha(local/n) for n in simple.TOKENIZER_SHA256}, 'decoder_sha256':sha(original_decoder)})
    prompts = {'simple_strict': simple.digest(('\n'.join(simple.prompt_template('strict')[1:])).encode()),
               'strong_direct':simple.digest((direct.SYSTEM_PROMPT+'\n'+direct.USER_TEMPLATE).encode()),
               'strong_constrained':simple.digest((experiment['system_prompt']+'\n'+experiment['user_template']).encode())}
    save(ROOT / 'protocol.json', {'created_at_utc':now(), 'model_config':config, 'arms':list(ARMS),
         'primary':'strong_direct minus simple_strict', 'secondary':'strong_constrained minus simple_strict',
         'definitions':{'simple_strict':'Historical strict-v2, K calls, equal slots, unchanged headings/reserves',
                        'strong_direct':'Historical direct-prompting-strict-v2, one unconstrained call, B-3',
                        'strong_constrained':'Exact exp_022 prompt/config and v6 decoder, one online-constrained call; known No. whitespace limitation retained'},
         'prompt_sha256':prompts, 'code_sha256':code_hashes(), 'experiment_sha256':sha(EXPERIMENT),
         'data_sha256':{str(p.relative_to(PROJECT_ROOT)):sha(p) for split in ('dev','test') for p in (DATA/split).glob('*.jsonl')},
         'tokenizer_sha256':{n:sha(local/n) for n in simple.TOKENIZER_SHA256},
         'evaluation':'Unchanged eight metrics; pinned DeBERTa FP32, threshold 0.5; GPU evaluation',
         'test_policy':'Each predefined arm once after complete Dev and freeze; no selection by Test',
         'control_policy':'First two Dev pairs, all three frozen methods, 1.7B on same GPU if feasible; no tuning'})
    print('Checkpoint verified and protocol preregistered', flush=True)


def smoke():
    verify_protocol()
    from scripts.smoke_test_qwen3 import environment_info
    config = yaml.safe_load(CONFIG.read_text())
    local, decoding = simple.check_model_config(config)
    tokenizer, _ = load_output_tokenizer(local, config)
    result = {'started_at_utc':now(),'environment':environment_info(), 'model_config':config}
    generator = None
    try:
        generator = simple.Generator(local, tokenizer, decoding, require_bf16=True)
        response, audit = generator.generate_body([{'role':'user','content':config['prompt']}],128)
        assert response and '<think>' not in audit['raw_generated_text'] and '</think>' not in audit['raw_generated_text']
        articles, requests = simple.load_inputs(DATA, 'dev')
        result.update(status='passed', response=response, generation=audit, dtype=generator.dtype,
                      full_source_prompt_tokens={r['request_id']:len(tokenizer.encode(tokenizer.apply_chat_template(
                          direct.build_messages(r,articles[r['doc_id']]),tokenize=False,add_generation_prompt=True,
                          enable_thinking=False),add_special_tokens=False)) for r in requests}, runtime=generator.runtime_metrics())
    except BaseException as error:
        result.update(status='failed',error=repr(error))
        raise
    finally:
        result['finished_at_utc']=now()
        save(ROOT/'smoke/result.json', result)


def audit_output(output, split, arm, config_path=CONFIG):
    config = yaml.safe_load(config_path.read_text())
    local, _ = simple.check_model_config(config)
    tok, _ = load_output_tokenizer(local, config)
    articles, all_requests = simple.load_inputs(DATA, split)
    records = read_jsonl(output)
    requests = all_requests[:len(records)]
    meta = json.loads(output.with_suffix('.jsonl.meta.json').read_text())
    assert meta['status']=='complete'
    if arm=='simple_strict':
        simple.prepare_output(output,meta['identity'],meta['run_fingerprint'],requests,articles,tok,True)
    elif arm=='strong_direct':
        direct.prepare_output(output,meta['identity'],meta['run_fingerprint'],requests,articles,tok,True)
    else:
        constrained.validate_records(records,requests,articles,tok,json.loads(EXPERIMENT.read_text()),meta['run_fingerprint'])
    diagnostics=[]
    for r in records:
        sections, d = direct.parse_sections(r['generated_text'], direct.required_topics(r,articles[r['doc_id']]))
        diagnostics.append({'request_id':r['request_id'],'budget':r['budget_tokens'],'tokens':r['generation_metadata']['actual_output_tokens'],
                            'complete_nonempty':d['structure_ok'] and not d['empty_body_topic_ids'],
                            'parser':d})
    save(output.with_suffix('.audit.json'), {'raw_token_and_resume_validation':'passed','requests':diagnostics,
        'complete_nonempty':sum(d['complete_nonempty'] for d in diagnostics), 'count':len(records),
        'pairs':len({r['pair_id'] for r in records})})


def command(label, argv, folder):
    folder.mkdir(parents=True,exist_ok=True)
    started=perf_counter()
    with (folder/(label+'.log')).open('x') as log:
        result=subprocess.run(argv,cwd=PROJECT_ROOT,stdout=log,stderr=subprocess.STDOUT)
    save(folder/(label+'_command.json'), {'argv':list(map(str,argv)), 'exit_code':result.returncode,
          'elapsed_seconds':perf_counter()-started,'finished_at_utc':now(),'slurm_job_id':os.getenv('SLURM_JOB_ID')})
    if result.returncode:
        raise RuntimeError(f'{label} failed: {folder}')


def verify_freeze():
    verify_protocol()
    freeze=json.loads((ROOT/'test_freeze.json').read_text())
    assert freeze['protocol_sha256']==sha(ROOT/'protocol.json')
    for name, expected in freeze['dev_artifacts'].items():
        assert sha(ROOT/name)==expected


def run_phase(phase):
    verify_protocol()
    if phase=='test':
        verify_freeze()
    split='test' if phase=='test' else 'dev'
    config=PROJECT_ROOT/'configs/model.yaml' if phase=='control' else CONFIG
    for arm in ARMS:
        folder=ROOT/arm/phase
        output=folder/'predictions.jsonl'
        base=[sys.executable]
        if arm=='simple_strict':
            argv=base+['simple-baseline.py','--mode','strict']
        elif arm=='strong_direct':
            argv=base+['strong-baseline.py']
        else:
            argv=base+['-m','scripts.model_scaling_4b','constrained','--experiment',str(EXPERIMENT)]
        argv+=['--model-config',str(config),'--split',split,'--output',str(output)]
        if phase in ('pilot','control'):
            argv+=['--max-pairs','2']
        command('generation',argv,folder)
        audit_output(output,split,arm,config)
        if phase!='pilot':
            local=PROJECT_ROOT/yaml.safe_load(config.read_text())['local_dir']
            command('score',base+['-m','scripts.score','--predictions',str(output), '--gold-facts',str(DATA/split/'facts.jsonl'),
                    '--tokenizer-path',str(local),'--model-config',str(config),'--output-json',str(folder/'score.json'),
                    '--local-files-only','--device','cuda'],folder)
        print(phase,arm,'complete',flush=True)


def freeze():
    verify_protocol()
    artifacts={}
    dev_results={}
    for arm in ARMS:
        folder=ROOT/arm/'dev'
        audit=json.loads((folder/'predictions.audit.json').read_text())
        assert audit['count']==32 and audit['pairs']==16
        if arm!='strong_direct':
            assert audit['complete_nonempty']==32
        score=json.loads((folder/'score.json').read_text())
        assert score['metrics']['evaluated_requests']==32
        dev_results[arm]=score['metrics']
        for path in folder.iterdir():
            if path.is_file() and not path.name.endswith('.lock'):
                artifacts[str(path.relative_to(ROOT))]=sha(path)
    save(ROOT/'test_freeze.json',{'created_at_utc':now(),'protocol_sha256':sha(ROOT/'protocol.json'),
         'arms':list(ARMS),'dev_results':dev_results,'dev_artifacts':artifacts,
         'decision':'All three predefined arms validated. Run each once on Test; Direct retained regardless of Dev rank.'})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['prepare','smoke','pilot','dev','freeze','test','control','constrained'])
    parser.add_argument('--split',choices=['dev','test'])
    parser.add_argument('--model-config',type=Path,default=CONFIG)
    parser.add_argument('--experiment',type=Path,default=EXPERIMENT)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--max-pairs',type=int)
    args=parser.parse_args()
    if args.phase=='prepare': prepare()
    elif args.phase=='smoke': smoke()
    elif args.phase=='freeze': freeze()
    elif args.phase=='constrained':
        verify_protocol()
        if args.split=='test': verify_freeze()
        config=yaml.safe_load(args.model_config.read_text())
        local,_=simple.check_model_config(config)
        tok,_=load_output_tokenizer(local,config)
        articles,requests=simple.load_inputs(DATA,args.split)
        requests=simple.select_pairs(requests,args.max_pairs)
        experiment=json.loads(args.experiment.read_text())
        assert experiment==json.loads(EXPERIMENT.read_text())
        identity,fingerprint=constrained.run_identity(config,args.split,DATA,requests,args.output,experiment)
        constrained.run_generation(args.output,requests,articles,tok,config,experiment,identity,fingerprint)
    else: run_phase(args.phase)


if __name__=='__main__':
    main()
