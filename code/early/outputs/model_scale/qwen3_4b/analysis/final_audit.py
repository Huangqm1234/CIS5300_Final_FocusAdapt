import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT))
from scripts.model_scaling_4b import verify_protocol, verify_freeze, sha
from scripts.score import read_jsonl
base=ROOT/'outputs/model_scale/qwen3_4b'
verify_protocol(); verify_freeze()
manifest=json.loads((base/'setup/historical_manifest.json').read_text())
for name,expected in manifest.items():
    raw=(ROOT/name).read_bytes()
    if name in ('report.md','simple-baseline.md','strong-baseline.md'):raw=raw[:expected['size']]
    assert hashlib.sha256(raw).hexdigest()==expected['sha256'],name
for name,expected in json.loads((base/'setup/historical_weight_sha256.json').read_text()).items():
    assert sha(ROOT/name)==expected,name
uuid=json.loads((base/'smoke/result.json').read_text())['runtime']['gpu_uuid']
checks=[]
for arm in ('simple_strict','strong_direct','strong_constrained'):
    for phase,n in (('pilot',4),('dev',32),('test',64),('control',4)):
        folder=base/arm/phase
        predictions=read_jsonl(folder/'predictions.jsonl')
        meta=json.loads((folder/'predictions.jsonl.meta.json').read_text())
        assert meta['status']=='complete' and len(predictions)==n
        assert len(meta['attempts'])==1
        attempt=meta['attempts'][0]
        assert attempt['runtime']['gpu_uuid']==uuid
        assert attempt['dtype']=='torch.bfloat16'
        expected_model='Qwen/Qwen3-1.7B' if phase=='control' else 'Qwen/Qwen3-4B'
        assert meta['identity']['model_id']==expected_model
        assert all(r['generation_metadata']['run_fingerprint']==meta['run_fingerprint'] for r in predictions)
        assert all(r['generation_metadata']['actual_output_tokens']<=r['budget_tokens'] for r in predictions)
        audit=json.loads((folder/'predictions.audit.json').read_text())
        assert audit['count']==n and audit['pairs']==n//2
        if arm!='strong_direct': assert audit['complete_nonempty']==n
        if phase!='pilot':
            score=json.loads((folder/'score.json').read_text()); run=score['run']
            assert run['tokenizer']['model_id']==expected_model
            assert run['tokenizer']['configured_model_id']==expected_model
            assert run['tokenizer']['revision']==meta['identity']['model_revision']
            assert run['input_model_provenance']==meta['identity']
            assert score['metrics']['evaluated_requests']==n
            assert run['threshold']==0.5
            assert run['nli']['revision']=='6c749ce3425cd33b46d187e45b92bbf96ee12ec7'
            assert [r['request_id'] for r in score['requests']]==[r['request_id'] for r in predictions]
            assert all(r['output_tokens']==p['generation_metadata']['actual_output_tokens'] for r,p in zip(score['requests'],predictions))
        checks.append({'arm':arm,'phase':phase,'requests':n,'complete_nonempty':audit['complete_nonempty'],'status':'passed'})
result={'status':'passed','historical_files_verified':len(manifest),'historical_weights_verified':True,'same_gpu_uuid':uuid,
        'runs':checks,'test_policy':'one generation attempt and one score artifact per arm'}
with (base/'analysis/final_audit.json').open('x') as stream:json.dump(result,stream,indent=2)
print(json.dumps(result,indent=2))
