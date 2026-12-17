import math,os,subprocess
from transformers import AutoTokenizer
from safetensors.torch import load_file
from phase2.evaluation import tokens
from phase15.selection import ORDER,pair_weights
from phase25.metrics import aggregate,pack
from phase25.proposals import reason,normalized,rank,meta
from phase25.initial import START
from phase3.verify import Replay
from phase25.verify import Audit
from phase3.engine import encode,condition
from final_project_M3.src.glider import parse_response
from .common import *
from .freeze import select,slate
from .hard import configure,folder


class Audit4(Replay):
    def __init__(self):
        self.a,self.tr=group(56)
        self.tok=AutoTokenizer.from_pretrained(ROOT/'models/Qwen3-4B',local_files_only=True)
        self.suffix=tokens(self.tok,"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        self.eos=read(ROOT/'models/Qwen3-4B/generation_config.json')['eos_token_id']
        self.total=0
        self.stream=open(os.devnull,'w')
        self.pool={}
        self.scores={}

    def verify_data(self,path,requests,name,strategy=None):
        self.relative=str(path.relative_to(D))
        return Audit.verify_data(self,path,requests,name,strategy)

    def teachers(self):
        for k,name in zip(ORDER,TEACH):
            self.pool[k]={}
            self.scores[k]={}
            for b in B:
                path=D/'teachers'/name.replace(' ','_')/str(b)
                rec=self.verify_data(path,subset(self.tr,b),name)
                self.scores[k].update(rec['pairs'])
                for p in score.read_jsonl(path/'predictions.jsonl'):
                    self.pool[k][p['request_id']]=p
        assert self.total==1792
        print('Teacher archive passed',self.total)

    def soft(self,size):
        root=D/'soft'/str(size)
        _,tr=group(size)
        chosen=read(root/'selection.json')
        pairs=chosen['pairs']
        assert chosen['weights']==pair_weights(pairs)
        targets=aligned(score.read_jsonl(root/'targets.jsonl'),tr)
        by_pid={}
        for x in targets:
            pid=x['pair_id']
            k=max(ORDER,key=lambda k:self.scores[k][pid]['J'])
            assert pairs[pid]['winner']==k and pairs[pid]['J']==self.scores[k][pid]['J']
            assert self.pool[k][x['request_id']]==x
            by_pid.setdefault(pid,[]).append(x['request_id'])
        initial=load_file(root/'epoch_0.safetensors')['prompt']
        assert initial.equal(load_file(SOFT['E0'])['prompt'])
        audit=read(root/'done.json')
        assert audit['base_versions_unchanged'] and audit['base_grads']==audit['base_trainable']==0
        assert audit['prompt_parameters']==81920 and audit['check_error']<.05
        steps=score.read_jsonl(root/'steps.jsonl')
        epochs=score.read_jsonl(root/'epochs.jsonl')
        assert len(steps)==audit['steps']==size*20
        rng=random.Random(P1['training_seed'])
        for i in range(1,6):
            tensor=load_file(root/f'epoch_{i}.safetensors')['prompt']
            assert tensor.shape==initial.shape and not tensor.equal(initial) and tensor.isfinite().all()
            order=list(by_pid)
            rng.shuffle(order)
            rows=[x for x in steps if x['epoch']==i]
            assert [x['pair_id'] for x in rows]==order
            assert epochs[i]['weighted_ce']==mean(x['weighted_ce'] for x in rows)
            for x in rows:
                pid=x['pair_id']
                assert x['requests']==by_pid[pid] and 0<x['grad_norm']<math.inf
                assert x['pair_weight']==chosen['weights'][pid]
                assert math.isclose(mean(x['ce'])*x['pair_weight'],x['weighted_ce'],rel_tol=1e-6)
        print('Soft replay passed',size,len(steps))

    def hard(self,size):
        configure(size)
        group_a,tr=group(size)
        titles=[x['title'] for x in group_a.values()]
        root=D/'hard'/str(size)
        hist=[]
        for i in range(6):
            path=root/str(i)
            rec=read(path/'round.json')
            assert rec['trainable']==0
            if not i:accepted=START
            else:
                opt=read(path/'optimizer.json')
                assert opt['messages']==meta('H5',hist)
                assert len(opt['samples'])<=48
                seen={normalized(x['prompt']) for x in hist}
                accepted=[]
                for s in opt['samples']:
                    g=s['generated_token_ids']
                    assert self.tok.decode(g,skip_special_tokens=True)==s['raw'] and len(g)<=112
                    p=s['raw'].strip().strip('"“”').strip()
                    assert p==s['prompt'] and len(tokens(self.tok,p))==s['instruction_tokens']
                    problem=reason(p,s['instruction_tokens'],seen,titles,g[-1] in self.eos)
                    assert problem==s['rejected']
                    if not problem:accepted.append(p);seen.add(normalized(p))
            assert len(accepted)==4 and accepted==[c['prompt'] for c in rec['candidates']]
            for c in rec['candidates']:
                f=folder(size,c['prompt'])
                assert c['id']==key(c['prompt']) and c==read(f/'record.json')
                parts={str(b):self.verify_data(f/str(b),subset(tr,b),'hard',c['prompt']) for b in B}
                assert aggregate(parts)['metrics']==c['metrics']
            hist.extend(rec['candidates'])
            assert rank('H5',hist)[0]==rec['best']
            print('Full H5 replay',size,i,self.total)
        assert rank('H5',hist)[:5]==read(root/'top5.json')
        assert rank('H5',hist)[0]==read(root/'best.json')

    def dev(self):
        a,rows=group('dev')
        self.a=a
        raw=read(D/'dev/complete.json')['results']
        selected=read(D/'dev/selection.json')
        assert selected==select(raw)
        assert read_yaml(P/'FROZEN_FINAL_CONFIG.yaml')['winners']==selected['winners']
        frozen=read(D/'freeze/slate.json')
        assert frozen['models']==slate() and frozen['rules']==C['selection']
        ns=read(D/'freeze/complete.json')['locked_ns']
        for n,s in frozen['models'].items():
            for b in B:
                path=D/'dev'/n/str(b)
                assert (path/'predictions.jsonl').stat().st_mtime_ns>=ns
                batch=subset(rows,b)
                preds=aligned(score.read_jsonl(path/'predictions.jsonl'),batch)
                judged=(path/'official.json').exists()
                assert judged==(n in selected['judge_methods'])
                report=read(path/('official.json' if judged else 'scores.json'))
                assert score.summarize(report['requests'],report['pairs'])['metrics']==report['metrics']
                for x,r,ev in zip(preds,batch,report['requests'],strict=True):
                    self.total+=1
                    assert ev['generated_text']==x['generated_text']
                    if judged:
                        for item in [ev['judge']['FF'],ev['judge']['RD'],*ev['judge']['focus_relevance'].values(),
                                     *(y for row in ev['semantic']['ratings'] for y in row)]:
                            assert parse_response(item.get('raw_output',''))['score']==item['score']
                    if n in BASE:
                        self.check_row(x,r,BASE[n],None)
                        self.total-=1
                    else:
                        g=x['generation_metadata']
                        method={'soft':'C0','hard':'C1','hybrid':'C2'}[s['family']]
                        msg=condition(method,r,a[r['doc_id']],s.get('prompt'))
                        ids,pos,h=encode(self.tok,method,msg,self.suffix)
                        assert (len(ids),pos,h)==(g['input_tokens'],g['insert_at'],g['prompt_sha256'])
                        assert g['checkpoint']==s.get('sha256') and 'planning_metadata' not in x
                        o=g['generated_token_ids']
                        assert not g['enable_thinking'] and len(o)==g['generated_tokens']<=g['generation_cap']==b-3
                        assert self.tok.decode(o,skip_special_tokens=True)==x['generated_text']
                        assert not set(self.eos).intersection(o[:-1]) and (o[-1] in self.eos)==(g['finish_reason']=='eos')
                    assert ev['output_tokens']==len(tokens(self.tok,x['generated_text']))<=b
                    assert all(f['covered']==(f['max_entailment']>=.5) for f in ev['facts'])
                if judged:report.update(glider=False,nli=report['run']['nli'],threshold=report['run']['threshold'])
                rec=pack(preds,report,self.tok)
                metrics=raw[n]['budgets'][str(b)]
                for k in ('J','FEC','BEC','EG','EFAS','completeness','truncation','generated_tokens','total_tokens'):
                    assert metrics[k]==rec['metrics'][k],(n,b,k)
            assert raw[n]['macro']['J']==mean(m['J'] for m in raw[n]['budgets'].values())
        print('Dev archive, GLIDER parse and selection passed')


def train_hash():
    import hashlib
    total=hashlib.sha256()
    files=[p for d in ('teachers','soft','hard') for p in (D/d).rglob('*') if p.is_file()]
    files.extend([D/'manifest.json',P/'verify.py',ROOT/'phase25/verify.py',ROOT/'phase3/verify.py'])
    for p in sorted(files):
        total.update(str(p.relative_to(ROOT)).encode())
        total.update(digest(p.read_bytes()).encode())
    return total.hexdigest()


def verify_training(audit):
    snapshot=D/'logs/training_replay.json'
    before=train_hash()
    if snapshot.exists() and read(snapshot)['sha256']==before:
        audit.total=read(snapshot)['logical_rows']
        print('Rechecked fingerprints for previously replayed training records',audit.total)
        return
    audit.teachers()
    for n in SIZES:audit.soft(n);audit.hard(n)
    assert audit.total==1792+24*8*88 and train_hash()==before
    save(snapshot,dict(sha256=before,logical_rows=audit.total,time_ns=time_ns()))


def main():
    for file in (D/'logs').glob('*_sha256.json'):
        for k,v in read(file).items():assert digest((ROOT.parent/k).read_bytes())==v,k
    audit=Audit4()
    verify_training(audit)
    audit.dev()
    assert audit.total==1792+24*8*88+19*64
    for ext in ['csv','png','pdf']:
        assert len(list((D/'figures').glob('*.'+ext)))==9
    if (D/'logs/previous.sha256').exists():
        subprocess.run(['sha256sum','--quiet','-c',str(D/'logs/previous.sha256')],cwd=ROOT,check=True)
    assert not (P/'future_test').exists()
    (D/'verify').mkdir(exist_ok=True)
    save(D/'verify/complete.json',dict(logical_rows=audit.total,dev_count=1216,steps=1760,passed=True))

if __name__=='__main__':main()
