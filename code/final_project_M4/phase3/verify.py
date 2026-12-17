import json,gzip
from math import isclose
from statistics import mean
from transformers import AutoTokenizer
from safetensors.torch import load_file
from phase25.verify import Audit
from phase25.generation import inputs
from phase25.metrics import macro
from phase25.proposals import reason,normalized
from phase2.evaluation import tokens
from m4.generate import render
from final_project_M3.src import plan_generate
from .common import *
from .engine import encode
from .offline import cache,route,select
from .validation import schedule
from .search import candidate_dir,meta,rank
from .metrics import enhance,evidence


class Replay(Audit):
    def __init__(self):
        self.a,self.tr,self.val=dataset()
        self.tok=AutoTokenizer.from_pretrained(ROOT/'models/Qwen3-4B',local_files_only=True)
        self.suffix=tokens(self.tok,"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        self.eos=read(ROOT/'models/Qwen3-4B/generation_config.json')['eos_token_id']
        self.total=0
        for stage in ('offline','training','search'):
            for path,h in read(D/'diagnostics'/f'{stage}_hashes.json').items():
                assert digest((ROOT/path).read_bytes())==h,path
        self.locked=read(D/'locked.json')
        assert self.locked['C1']==H5 and self.locked['C3_system']==C3_SYS
        for k,path in WEIGHTS.items():
            assert digest(path.read_bytes())==self.locked['checkpoints'][k]
        for info in [self.locked,read(D/'diagnostics/offline.json'),read(D/'complete.json')]:
            assert info['trainable']==0 and info['frozen']>4_000_000_000

    def archive(self,dialog,info,thinking=False):
        assert digest(render(self.tok,dialog,thinking).encode())==info['prompt_sha256']
        data=dict(path=self.relative,request=self.request['request_id'],messages=dialog,thinking=thinking,
                  input_tokens=info['input_tokens'],insert_at=info.get('insert_at'),checkpoint=info.get('checkpoint'),
                  sha256=info['prompt_sha256'])
        self.stream.write(json.dumps(data,ensure_ascii=False)+'\n')

    def check_input(self,dialog,method,g,cap):
        self.archive(dialog,g,method=='plan')
        return super().check_input(dialog,method,g,cap)

    def verify_data(self,path,requests,name,strategy=None):
        self.relative=str(path.relative_to(D))
        return super().verify_data(path,requests,name,strategy)

    def check_row(self,p,r,name,strategy):
        self.request=r
        self.total+=1
        a=self.a[r['doc_id']]
        g=p['generation_metadata']
        b=r['budget_tokens']
        if name=='M3' and 'generated_token_ids' not in p['planning_metadata']:

            assert b==300 and r in self.tr
            def dialog(plan=None):
                return plan_generate.build_messages(r,a,self.tok,plan_generate.load_prompts(),CFG['plan_cap'],plan)
            x,h=inputs(self.tok,dialog(),self.suffix,'plan',True)
            info=p['planning_metadata']
            self.archive(dialog(),info,True)
            assert (len(x),h)==(info['input_tokens'],info['prompt_sha256'])
            assert self.check_input(dialog(p['plan']),name,g,b-3)==p['generated_text']
        elif name in WEIGHTS or name in ('C1','C5'):
            x,pos,h=encode(self.tok,name,condition(name,r,a,strategy),self.suffix)
            self.archive(condition(name,r,a,strategy),g)
            assert len(x)==g['input_tokens'] and h==g['prompt_sha256']
            assert pos==g.get('insert_at') and g.get('virtual_tokens',0)==(32 if name in WEIGHTS else 0)
            assert g.get('checkpoint')==self.locked['checkpoints'].get(name)
            ids=g['generated_token_ids']
            assert not g['enable_thinking'] and 'planning_metadata' not in p
            assert 0<len(ids)==g['generated_tokens']<=g['generation_cap']==b-3
            assert not set(ids[:-1]).intersection(self.eos)
            assert (ids[-1] in self.eos)==(g['finish_reason']=='eos')
            assert ids[-1] in self.eos or len(ids)==b-3
            assert self.tok.decode(ids,skip_special_tokens=True)==p['generated_text']
        else:
            super().check_row(p,r,name,strategy)
        assert len(tokens(self.tok,p['generated_text']))==g['output_tokens']<=b

    def offline(self):
        router=read(D/'route.json')
        assert router['articles']==read(D/'manifest.json')['routing']
        raw={k:{} for k in ['C0','C1','C2']}
        for b in B:
            group=subset(self.tr,b)
            internal=[r for r in group if r['doc_id'] in router['articles']]
            for k in TEACHERS+['C0','C2']:
                path=trainpath(k,b)
                req=internal if k in ('C0','C2') else group
                cached,src=cache(k,b,req)
                cost=read(path/'cost.json')
                assert src==cost['origin'] and len(cached)==cost['cached']==len(req)-cost['new']
                assert cached==score.read_jsonl(path/'predictions.jsonl')[:len(cached)]
                item=self.verify_data(path,req,k)
                if k in raw:
                    raw[k][str(b)]=mean(item['pairs'][r['pair_id']]['J'] for r in internal[::2])
        assert raw==router['scores'] and route(raw)['records']==router['records']
        assert route(raw)['chosen']==router['chosen']==self.locked['route']
        targets,sel=select(self.tr)
        assert sel==read(D/'selection.json') and targets==score.read_jsonl(D/'targets.jsonl')
        assert isclose(mean(sel['weights'].values()),1) and min(sel['weights'].values())>0
        print('offline, routing and teacher replay passed',self.total)

    def training(self):
        weights=read(D/'selection.json')['weights']
        orders=[]
        for name in TRAINED:
            root=D/'training'/name
            self.relative=str(root.relative_to(D))
            for r in self.tr:
                self.request=r
                msg=condition(name,r,self.a[r['doc_id']])
                ids,pos,h=encode(self.tok,name,msg,self.suffix)
                self.archive(msg,dict(input_tokens=len(ids),insert_at=pos,prompt_sha256=h))
            result=read(root/'result.json')
            assert result==read(D/'training/complete.json')[name]
            assert result['base_versions_unchanged'] and result['base_trainable']==result['base_grads']==0
            assert result['prompt_parameters']==81920 and result['checkpoint']==self.locked['checkpoints'][name]
            rows=score.read_jsonl(root/'steps.jsonl')
            hist=score.read_jsonl(root/'epochs.jsonl')
            assert len(rows)==result['steps']==64*CFG['epochs'] and len(hist)==CFG['epochs']+1
            assert hist[0]['branch_error']<.05
            for i,h in enumerate(hist):
                tensor=load_file(root/f'epoch_{i}.safetensors')['prompt']
                assert tensor.isfinite().all() and list(tensor.shape)==[32,2560]
                if i==0:
                    assert tensor.equal(load_file(SOFT['E0'])['prompt'])
                    continue
                batch=[x for x in rows if x['epoch']==i]
                assert len(batch)==64 and {x['pair_id'] for x in batch}==set(weights)
                assert mean(x['weighted_ce'] for x in batch)==h['mean_weighted_ce']
            for i,x in enumerate(rows,1):
                assert x['step']==i and x['grad_norm']>0 and x['prompt_delta_l2']>0
                assert x['pair_weight']==weights[x['pair_id']]
                assert isclose(x['weighted_ce'],mean(x['ce'])*x['pair_weight'],rel_tol=1e-6)
                assert x['processed_positions']==x['logical_input_tokens']+sum(x['target_tokens'])-2-x['shared_tokens']
            orders.append([(x['requests'],x['target_tokens'],x['pair_weight']) for x in rows])
        assert orders[0]==orders[1]
        print('matched training replay passed')

    def candidate(self,item):
        p=item['prompt']
        assert key(p)==item['id'] and len(tokens(self.tok,p))==item['instruction_tokens']<=CFG['max_instruction_tokens']
        parts={}
        for b in B:
            path=candidate_dir(p,b)
            if p!=H5:
                assert read(path/'instruction.json')['prompt']==p
                self.verify_data(path,subset(self.tr,b),'hard',p)
            data=enhance(read(path/'result.json'),read(path/'scores.json'),self.a)
            assert read(D/'search/signals'/f'{key(p)}_{b}.json')==data
            assert data['metrics']==item['budgets'][str(b)] and item['feedback'][str(b)]==evidence(data)
            parts[b]=data
        assert macro(list(parts.values()))==item['metrics']

    def search(self):
        root=D/'search'
        hist=[read(root/'seed.json')]
        assert hist[0]['prompt']==H5
        self.candidate(hist[0])
        titles=[self.a[k]['title'] for k in read(D/'manifest.json')['train']]
        seen={normalized(H5)}
        for i in range(1,CFG['iterations']+1):
            folder=root/str(i)
            opt=read(folder/'optimizer.json')
            rec=read(folder/'round.json')
            assert meta(hist)==opt['messages'] and rec['trainable']==0
            assert len(tokens(self.tok,render(self.tok,opt['messages'])))==opt['input_tokens']
            assert len(opt['samples'])<=CFG['max_draws']
            accepted=[]
            for x in opt['samples']:
                g=x['generated_token_ids']
                assert len(g)==x['generated_tokens']<=CFG['sample_cap']
                assert self.tok.decode(g,skip_special_tokens=True)==x['raw']
                p=x['raw'].strip().strip('"“”').strip()
                assert p==x['prompt'] and len(tokens(self.tok,p))==x['instruction_tokens']
                reject=reason(p,x['instruction_tokens'],seen,titles,g[-1] in self.eos)
                assert reject==x['rejected']
                if not reject:
                    seen.add(normalized(p))
                    accepted.append(p)
            assert len(accepted)==CFG['candidates'] and accepted==[x['prompt'] for x in rec['candidates']]
            for item in rec['candidates']:
                self.candidate(item)
            hist.extend(rec['candidates'])
            assert rank(hist)[0]==rec['best']
            print('replayed round',i,self.total)
        assert rank(hist)[0]==read(root/'best.json')
        assert rank(hist)[0]['prompt']==self.locked['C5']==(root/'best.txt').read_text().strip()

    def validation(self):
        plans=schedule(self.locked)
        assert plans==read(D/'schedule.json')
        final=read(D/'complete.json')
        assert read(D/'route.json')['locked_ns']<self.locked['locked_ns']<final['completed_ns']
        for name in METHODS:
            records=[]
            for b in B:
                k=plans[str(b)][name]
                path=validation_path(k,b)
                assert (path/'predictions.jsonl').stat().st_mtime_ns>=self.locked['locked_ns']
                rec=read(path/'summary.json')
                if k==name:
                    rows=subset(self.val,b)
                    data=self.verify_data(path,rows,k,self.locked['C5'] if k=='C5' else None)
                    item=enhance(data,read(path/'scores.json'),self.a)
                    cost=read(path/'cost.json')
                    assert cost['n']==len(rows) and cost['batch_seconds']/len(rows)==cost['seconds_per_request']
                    v=32 if k in WEIGHTS else 0
                    item['metrics'].update(latency_s=cost['seconds_per_request'],batch_s=cost['batch_seconds'],
                                           virtual_tokens=v,text_tokens=item['metrics']['input_tokens']-v)
                    assert rec==item
                records.append(rec)
                assert rec['metrics']==final['results'][name]['budgets'][str(b)]
            assert macro(records)==final['results'][name]['macro']
        save(D/'diagnostics/verified.json',dict(unique_prediction_rows=self.total,methods=len(METHODS),
             validation_rows_with_routing=len(METHODS)*len(self.val),all_checks_passed=True))


if __name__=='__main__':
    audit=Replay()
    p=D/'prompts.jsonl.gz'
    tmp=p.with_suffix('.part')
    with gzip.open(tmp,'wt',compresslevel=3) as audit.stream:
        audit.offline()
        audit.training()
        audit.search()
        audit.validation()
    tmp.replace(p)
    from .tables import export
    export()
    print('verification and exports complete',audit.total)
