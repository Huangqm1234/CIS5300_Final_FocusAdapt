from phase25.verify import Audit
from final_project_M3.src import glider,thinking_plan
from phase4.common import *


def paths(name,b):
    refs={'Simple':'simple','Strong_V1':'v1','Strong_V2':'v2','M3':'plan'}
    stem=f'{refs[name]}_test_b{b}'
    root=M3/'outputs'/('m3_v2_eval_20261205_01' if name=='M3' else 'v2_rerun_20261205_01')
    path=root/'predictions'/(stem+'/plan.jsonl' if name=='M3' else stem+'.jsonl')
    return path,Path(str(path)+'.meta.json'),root/'scores'/(stem+'.scores.json')


def normalize(row):
    g=row['generation_metadata']
    g['output_tokens']=g['actual_output_tokens']
    def annotate(m):
        assert m['finish_reason'] in ('eos','generation_cap','body_budget_cap')
        m['enable_thinking']=False
        m['finish_reason']='eos' if m['finish_reason']=='eos' else 'cap'
    if 'topics' in g:
        for m in g['topics'].values():annotate(m)
        for field in ['input_tokens','generated_tokens']:
            g[field]=sum(m[field] for m in g['topics'].values())
        g['finish_reason']='cap' if any(m['finish_reason']=='cap' for m in g['topics'].values()) else 'eos'
    else:annotate(g)
    if 'planning_metadata' in row:
        m=row['planning_metadata']
        m['finish_reason']='eos' if m['finish_reason']=='eos' else 'cap'
    return row


def load(name,b,requests,run):
    files=paths(name,b)
    meta=read(files[1])
    ident=meta['identity']
    pred=aligned(score.read_jsonl(files[0]),requests)
    result=read(files[2])
    settings=result['run']
    q=read_yaml(M3/'configs/model_qwen3_4b.yaml')
    cfg=read_yaml(M3/'configs/scoring.yaml')
    assert ident['split']=='test' and meta['status']=='complete'
    assert ident['selected_request_ids']==[x['request_id'] for x in requests]
    assert ident['model_id']==ident['tokenizer_id']==settings['tokenizer']['model_id']==q['model_id']
    assert ident['model_revision']==ident['tokenizer_revision']==settings['tokenizer']['revision']==q['revision']
    assert ident['model_config']['generation']==q['generation']
    assert ident['model_config']['enable_thinking'] is False
    for group,folder in [('input_sha256',M3/'data/test'),('tokenizer_sha256',ROOT/'models/Qwen3-4B')]:
        for field,h in ident[group].items():
            assert digest((folder/field).read_bytes())==h
    if name=='M3':
        assert ident['planning_decoding']==thinking_plan.PLANNING_DECODING and ident['planning_seed']==0
        assert ident['planning_enable_thinking'] and ident['plan_tokens']==3072
    assert all(digest((M3/'src'/k).read_bytes())==v for k,v in settings['implementation_sha256'].items())
    assert settings['rubrics']==glider.RUBRICS and settings['criteria']==glider.CRITERIA
    inputs={k.split(':')[0]:h for k,h in settings['input_sha256'].items()}
    for f in [files[0],M3/'data/test/articles.jsonl',M3/'data/test/facts.jsonl']:
        assert digest(f.read_bytes())==inputs[f.name]
    assert settings['nli']==read(ROOT/'results/teacher.scores.json')['nli'] and settings['threshold']==cfg['threshold']
    judge=settings['glider']
    assert all(judge[k]==v for k,v in cfg['glider'].items() if k!='cache_dir')
    assert judge['dtype']=='torch.float16' and judge['do_sample']==False and judge['num_beams']==1
    assert judge['rubric_version']==glider.RUBRIC_VERSION
    assert score.summarize(result['requests'],result['pairs'])['metrics']==result['metrics']
    check=Audit.__new__(Audit)
    check.a,check.tok,check.suffix,check.eos=run.articles,run.tok,run.d.suffix,run.d.eos
    for x,r,ev in zip(pred,requests,aligned(result['requests'],requests),strict=True):
        normalize(x)
        assert x['generated_text']==ev['generated_text']
        check.check_row(x,r,BASE[name],None)
    info=meta.get('attempts',[meta])[-1]
    assert info['dtype']=='torch.bfloat16'
    record=dict(source='frozen M3 Test',hashes={str(f.relative_to(M3)):digest(f.read_bytes()) for f in files},
                gpu=judge.get('gpu_names'),peak_bytes=info['runtime']['peak_allocated_bytes'],
                latency_s=mean(x['generation_metadata']['request_seconds'] for x in pred),batch_size=1)
    return pred,result,record
