import json
from pathlib import Path
import sys
import yaml
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT))
from scripts import simple_baseline as simple, strong_baseline as direct, iterative_strong as constrained
from scripts.score import load_output_tokenizer, read_jsonl
config=yaml.safe_load((ROOT/'configs/model.yaml').read_text())
tok,_=load_output_tokenizer(ROOT/config['local_dir'],config)
results=[]
for arm,folder,module in [('S','outputs/simple_baseline/qwen3_1_7b_strict',simple),
                           ('D','outputs/strong_baseline/qwen3_1_7b_direct_strict',direct)]:
    for split in ('dev','test'):
        path=ROOT/folder/(split+'_predictions.jsonl')
        articles,requests=simple.load_inputs(ROOT/'dataset/V1/M1_Data_Submission',split)
        meta=json.loads(path.with_suffix('.jsonl.meta.json').read_text())
        original=path.read_bytes()
        records,_,_=module.prepare_output(path,meta['identity'],meta['run_fingerprint'],requests,articles,tok,True)
        assert path.read_bytes()==original
        results.append({'arm':arm,'split':split,'count':len(records),'status':'passed'})
path=ROOT/'outputs/strong_baseline/iterative_research/exp_022/predictions.jsonl'
meta=json.loads(path.with_suffix('.jsonl.meta.json').read_text())
experiment=json.loads((ROOT/'outputs/model_scale/qwen3_4b/constrained_exp022.json').read_text())
articles,requests=simple.load_inputs(ROOT/'dataset/V1/M1_Data_Submission','dev')
records=read_jsonl(path)
constrained.validate_records(records,requests,articles,tok,experiment,meta['run_fingerprint'])
results.append({'arm':'C exp_022','split':'dev','count':len(records),'status':'passed'})
with (ROOT/'outputs/model_scale/qwen3_4b/setup/historical_replay.json').open('x') as stream:
    json.dump(results,stream,indent=2)
print(results)
