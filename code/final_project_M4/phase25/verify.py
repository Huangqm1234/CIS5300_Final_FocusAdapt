import csv
from statistics import mean
from math import isclose
from collections import Counter
from transformers import AutoTokenizer
from final_project_M3.src import plan_generate,simple_baseline as simple,token_budget
from phase2.prompts import messages
from phase2.evaluation import tokens
from m4.generate import render
from .generation import inputs,baseline_messages
from .common import *
from .metrics import pack,aggregate
from .proposals import rank,meta,reason,normalized,objective
from .initial import START
from .validation import BASE


def table(name,rows):
    with (OUT/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class Audit:
    def __init__(self):
        self.a,self.tr,self.val=dataset()
        for name,h in read(OUT/'search_hashes.json').items():
            assert digest((ROOT/name).read_bytes())==h, name
        self.tok=AutoTokenizer.from_pretrained(ROOT/'models/Qwen3-4B',local_files_only=True)
        self.suffix=tokens(self.tok,"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        self.eos=read(ROOT/'models/Qwen3-4B/generation_config.json')['eos_token_id']
        self.verified={}
        self.section_rows=[]

    def check_input(self,dialog,method,g,cap):
        ids,h=inputs(self.tok,dialog,self.suffix,method,method=='plan')
        assert len(ids)==g['input_tokens'] and h==g['prompt_sha256']
        out=g['generated_token_ids']
        assert len(out)==g['generated_tokens']<=g['generation_cap']==cap
        assert g['enable_thinking']==(method=='plan')
        assert not set(out[:-1]).intersection(self.eos)
        assert (out[-1] in self.eos)==(g['finish_reason']=='eos')
        assert out[-1] in self.eos or len(out)==cap
        return self.tok.decode(out,skip_special_tokens=True)

    def check_row(self,p,r,name,strategy):
        a=self.a[r['doc_id']]
        m=p['generation_metadata']
        text=p['generated_text']
        b=r['budget_tokens']
        if name=='Simple':
            plans=simple.section_plan(r,a,self.tok,'strict')
            sections=[]
            for i,slot in enumerate(plans):
                future=[s['heading'] for s in plans[i+1:]]
                slot.update(token_budget.body_allowance(self.tok,b,slot['target_tokens'],'\n\n'.join(sections),
                                                       slot['heading'],future,r['request_id']))
                info=m['topics'][slot['topic_id']]
                val=self.check_input(simple.build_messages(r,a,slot,'strict'),name,info,slot['generation_cap'])
                sections.append(slot['heading']+val.strip())
            assert text=='\n\n'.join(sections)
            for k in ('input_tokens','generated_tokens'):
                assert m[k]==sum(info[k] for info in m['topics'].values())
        else:
            if name=='M3':
                def msg(plan=None):
                    return plan_generate.build_messages(r,a,self.tok,plan_generate.load_prompts(),C['plan_cap'],plan)
                self.check_input(msg(),'plan',p['planning_metadata'],C['plan_cap'])
                from final_project_M3.src.thinking_plan import split_plan
                assert split_plan(self.tok,p['planning_metadata']['generated_token_ids'])[1]==p['plan']
                dialog=msg(p['plan'])
            else:
                assert 'planning_metadata' not in p
                dialog=messages(a,r,strategy) if strategy else baseline_messages(name,r,a)
            assert self.check_input(dialog,name,m,b-3)==text
        assert len(tokens(self.tok,text))==m['output_tokens']<=b

    def verify_data(self,path,requests,name,strategy=None):
        rows=aligned(score.read_jsonl(path/'predictions.jsonl'),requests)
        report=read(path/'scores.json')
        assert report['glider'] is False and report['metrics']['TG'] is None
        for p,r,ev in zip(rows,requests,report['requests'],strict=True):
            self.check_row(p,r,name,strategy)
            assert p['generated_text']==ev['generated_text']
            assert ev['output_tokens']==p['generation_metadata']['output_tokens']
            passed,structure=score.structural_completeness(p['generated_text'],self.a[r['doc_id']]['topics'])
            assert passed==ev['metrics']['Comp.'] and structure==ev['structure']
            for fact in ev['facts']:
                assert fact['covered']==(fact['max_entailment']>=report['threshold'])
            for k,focus in [('FEC',True),('BEC',False)]:
                cov=score.essential_coverage([x for x in ev['facts'] if (x['topic_id']==r['focus_topic_id'])==focus])
                assert cov==ev['metrics'][k]
        out=pack(rows,report,self.tok)
        assert out==read(path/'result.json')
        by_id={e['request_id']:e for e in report['requests']}
        for pair in report['pairs']:
            a,b=[by_id[k] for k in pair['request_ids']]
            x,y=a['focus_topic_id'],b['focus_topic_id']
            def coverage(ev,t):
                return score.essential_coverage([f for f in ev['facts'] if f['topic_id']==t])
            expected=(coverage(a,x)-coverage(b,x)+coverage(b,y)-coverage(a,y))/200
            assert isclose(out['pairs'][pair['pair_id']]['EG'],expected,abs_tol=1e-10)
        return out

    def candidate(self,item):
        p=item['prompt']
        k=item['id']
        assert k==key(p) and len(tokens(self.tok,p))==item['instruction_tokens']<=C['max_instruction_tokens']
        if k in self.verified:
            assert self.verified[k]==item
            return
        assert read(folder(p)/'record.json')==item and read(folder(p)/'instruction.json')['prompt']==p
        parts={str(b):self.verify_data(folder(p)/str(b),subset(self.tr,b),'hard',p) for b in B}
        assert aggregate(parts)['metrics']==item['metrics']
        assert item['budgets']=={b:v['metrics'] for b,v in parts.items()}
        self.verified[k]=item

    def audit_search(self,partial=False):
        seeds=read(OUT/'seeds.json')
        assert START==[x['prompt'] for x in seeds]
        candidates,proposals,trajectory,costs,winners=[],[],[],[],{}
        def export_item(x,arm,it,i):
            self.candidate(x)
            for b,m in [*x['budgets'].items(),('macro',x['metrics'])]:
                candidates.append(dict(arm=arm,iteration=it,index=i,budget=b,id=x['id'],prompt=x['prompt'],
                                       instruction_tokens=x['instruction_tokens'],**m))
        for i,x in enumerate(seeds,1):
            export_item(x,'seed',0,i)
        titles=[self.a[r['doc_id']]['title'] for r in self.tr]
        for arm,(multi,aware) in ARMS.items():
            init=list(seeds if multi else seeds[:2])
            history=[]
            seen=set()
            def extend(items,it):
                history.extend(items)
                w=rank(arm,history)[0]
                trajectory.append(dict(arm=arm,iteration=it,best_id=w['id'],objective=objective(arm,w),
                        raw_J=w['metrics']['J'],best_raw_any=max(x['metrics']['J'] for x in history),
                        batch_J=mean(x['metrics']['J'] for x in items),truncation=w['metrics']['truncation'],
                        J150=w['budgets']['150']['J'],J300=w['budgets']['300']['J'],prompt=w['prompt']))
                return w
            extend(init,0)
            seen.update(normalized(x['prompt']) for x in init)
            logs=[]
            for it in range(1,C['iterations']+1):
                f=OUT/arm/str(it)
                if partial and not (f/'round.json').exists():
                    break
                r=read(f/'round.json')
                logs.append(r)
                opt=read(f/'optimizer.json')
                assert opt['messages']==meta(arm,history)
                assert len(tokens(self.tok,render(self.tok,opt['messages'])))==opt['input_tokens']
                draws=opt['samples']
                assert len(draws)<=C['max_batches']*C['samples_per_batch']
                assert r['optimizer_input']==len(draws)*opt['input_tokens']
                assert r['optimizer_output']==sum(x['generated_tokens'] for x in draws)
                assert r['rejected']==len(draws)-C['new_candidates']
                chosen=[]
                for i,x in enumerate(draws):
                    ids=x['generated_token_ids']
                    assert x['seed']==C['sample_seed']+100*it+i-x['index']
                    assert x['raw']==self.tok.decode(ids,skip_special_tokens=True)
                    assert x['prompt']==x['raw'].strip().strip('"“”').strip()
                    assert len(ids)==x['generated_tokens']<=C['sample_cap']
                    assert len(tokens(self.tok,x['prompt']))==x['instruction_tokens']
                    why=reason(x['prompt'],x['instruction_tokens'],seen,titles,ids[-1] in self.eos)
                    assert why==x['rejected']
                    proposals.append(dict(arm=arm,iteration=it,attempt=i+1,input_tokens=opt['input_tokens'],
                                          **{k:v for k,v in x.items() if k!='generated_token_ids'}))
                    if not why:
                        seen.add(normalized(x['prompt']))
                        chosen.append(x['prompt'])
                assert len(chosen)==C['new_candidates']==4
                assert chosen==[x['prompt'] for x in r['candidates']]
                for i,x in enumerate(r['candidates'],1):
                    export_item(x,arm,it,i)
                winner=extend(r['candidates'],it)
                assert winner==r['best'] and r['objective']==objective(arm,winner)
            if partial:
                continue
            assert len(history)==len(init)+20
            winners[arm]=winner
            assert read(OUT/arm/'best.json')==winner and (OUT/arm/'best.txt').read_text().strip()==winner['prompt']
            def total(items,k):
                return int(sum(item['metrics'][k]*len(self.tr) for item in items))
            bad=sum(r['rejected'] for r in logs)
            cost=dict(arm=arm,seed_count=len(init),attempts=bad+20,invalid=bad,invalid_rate=bad/(bad+20),
                      seed_input=total(init,'input_tokens'),seed_output=total(init,'generated_tokens'),
                      added_seed_input=total(init[2:],'input_tokens'),added_seed_output=total(init[2:],'generated_tokens'),
                      optimizer_input=sum(r['optimizer_input'] for r in logs),optimizer_output=sum(r['optimizer_output'] for r in logs),
                      evaluation_input=total(history[len(init):],'input_tokens'),
                      evaluation_output=total(history[len(init):],'generated_tokens'),
                      cached_candidates=sum(len(r['cache_hits']) for r in logs),
                      elapsed_search_s=sum(r['elapsed'] for r in logs))
            cost['total_tokens']=sum(cost[x+'_'+y] for x in ('seed','optimizer','evaluation') for y in ('input','output'))
            costs.append(cost)
        if not partial:
            assert winners==read(OUT/'locked.json')['winners']
            table('candidates.csv',candidates)
            table('proposals.csv',proposals)
            table('convergence.csv',trajectory)
            table('offline_cost.csv',costs)
            save(OUT/'offline_totals.json',dict(unique_train_strategies=len(self.verified),
                 unique_input=int(sum(x['metrics']['input_tokens']*len(self.tr) for x in self.verified.values())),
                 unique_output=int(sum(x['metrics']['generated_tokens']*len(self.tr) for x in self.verified.values())),
                 optimizer_input=sum(x['optimizer_input'] for x in costs),optimizer_output=sum(x['optimizer_output'] for x in costs),
                 sampled=len(proposals),accepted=80,invalid=len(proposals)-80))
        print('Verified',len(self.verified),'distinct training strategies',len(proposals),'proposals',flush=True)

    def validate(self):
        result=read(OUT/'complete.json')
        lockfile=read(OUT/'locked.json')
        assert result['trainable']==0 and result['frozen']==lockfile['frozen']
        hard={'H3':H3,**{k:w['prompt'] for k,w in lockfile['winners'].items()}}
        assert result['hard']==hard
        comparison=result['comparison']
        assert list(comparison)==[*BASE,*ARMS,'E0-ID']
        records,pairs,cases,selected=[],[],[],[]
        for b in B:
            self.verify_data(OUT/'E0-Text-train'/str(b),subset(self.tr,b),'E0-Text')
        for name,data in comparison.items():
            parts={}
            for b in B:
                path=OUT/'validation'/str(b)/(key(hard[name]) if name in hard else name.replace(' ','_'))
                assert (path/'predictions.jsonl').stat().st_mtime_ns>=lockfile['locked_ns']
                rows=subset(self.val,b)
                packed=self.verify_data(path,rows,name,hard.get(name))
                parts[str(b)]=packed
                for pid,p in packed['pairs'].items():
                    doc=next(q['doc_id'] for q in rows if q['pair_id']==pid)
                    pairs.append(dict(method=name,budget=b,pair_id=pid,title=self.a[doc]['title'],**p))
                scores=read(path/'scores.json')['requests']
                for stats,row,ev in zip(packed['details'],rows,scores,strict=True):
                    cases.append(dict(method=name,budget=b,title=self.a[row['doc_id']]['title'],**stats,
                                      FEC=ev['metrics']['FEC']/100,BEC=ev['metrics']['BEC']/100,
                                      text=ev['generated_text']))
            assert aggregate(parts)==data
            for b in ('150','300','macro'):
                m=data['metrics'] if b=='macro' else data['per_budget'][b]['metrics']
                tr=None
                if name in hard:
                    w=read(folder(hard[name])/'record.json')
                    tr=(w['metrics'] if b=='macro' else w['budgets'][b])['J']
                if name=='E0-Text':
                    old={str(i):read(OUT/'E0-Text-train'/str(i)/'result.json') for i in B}
                    tr=(aggregate(old)['metrics'] if b=='macro' else old[b]['metrics'])['J']
                records.append(dict(method=name,budget=b,**{k:v for k,v in m.items() if k!='J_budget'},
                                    train_J=tr,train_minus_val=None if tr is None else tr-m['J']))
        for arm,w in lockfile['winners'].items():
            origin='initial'
            for it in range(1,C['iterations']+1):
                r=read(OUT/arm/str(it)/'round.json')
                if w in r['candidates']:
                    origin=f"round {it} candidate {1+r['candidates'].index(w)}"
            selected.append(dict(arm=arm,origin=origin,id=w['id'],training_J=w['metrics']['J'],
                          objective=objective(arm,w),instruction_tokens=w['instruction_tokens'],prompt=w['prompt']))
        table('comparison.csv',records)
        table('validation_pairs.csv',pairs)
        table('validation_cases.csv',cases)
        table('selected.csv',selected)
        contrasts(records,pairs)
        identity={}
        for b in B:
            def values(name):
                return [q['generation_metadata']['generated_token_ids'] for q in
                        score.read_jsonl(OUT/'validation'/str(b)/name/'predictions.jsonl')]
            identity[str(b)]={k:sum(x==y for x,y in zip(values('E0'),values(k),strict=True))
                              for k in ['E0-ID','E0-Text']}
        save(OUT/'verification.json',dict(passed=True,unique_train_strategies=len(self.verified),
             candidates=80,methods=13,extra_control='E0-ID',validation_outputs=len(cases),E0_equal=identity))
        print('Verified',len(cases),'validation rows including E0 identity control')


def contrasts(records,pairs):

    terms={'budget_single':{'H4':1,'H3-R':-1},'budget_multi':{'H6':1,'H5':-1},
           'multi_plain':{'H5':1,'H3-R':-1},'multi_budget':{'H6':1,'H4':-1},
           'budget_main':{'H4':.5,'H3-R':-.5,'H6':.5,'H5':-.5},
           'multi_main':{'H5':.5,'H3-R':-.5,'H6':.5,'H4':-.5},
           'interaction':{'H6':1,'H5':-1,'H4':-1,'H3-R':1}}
    terms.update({'H6 minus '+name:{'H6':1,name:-1} for name in BASE})
    terms['E0 minus E0-Text']={'E0':1,'E0-Text':-1}
    titles=sorted({r['title'] for r in pairs})
    out=[]
    for b in ('150','300','macro'):
        group={r['method']:r for r in records if r['budget']==b}
        for term,coef in terms.items():
            delta={k:sum(w*group[arm][k] for arm,w in coef.items()) for k in
                   ('J','FEC','BEC','EG','EFAS','completeness','length_limit','truncation','input_tokens','generated_tokens','total_tokens')}
            d=[sum(w*mean(r['J'] for r in pairs if r['method']==arm and r['title']==t and
                   (b=='macro' or str(r['budget'])==b)) for arm,w in coef.items()) for t in titles]
            assert isclose(delta['J'],mean(d),abs_tol=1e-10)
            loo=[mean(d[:i]+d[i+1:]) for i in range(len(d))]
            out.append(dict(budget=b,contrast=term,**delta,positive=sum(v>1e-10 for v in d),
                            negative=sum(v< -1e-10 for v in d),leave_one_out_min=min(loo),leave_one_out_max=max(loo)))
    table('ablation.csv',out)


if __name__=='__main__':
    audit=Audit()
    audit.audit_search()
    audit.validate()
