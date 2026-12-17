import unittest
from .common import *
from .metrics import limits
from .proposals import reason,normalized,rank,meta,FORMAT
from phase15.selection import quality
from phase2.prompts import SEEDS,messages


class Protocol(unittest.TestCase):
    def test_limits(self):
        def check(end,text,topics):
            p=dict(generated_text=text,generation_metadata=dict(finish_reason=end),required_topic_ids=['a','b'])
            return limits(p,dict(recognized_heading_ids=topics,empty_body_topic_ids=[]))
        self.assertEqual(check('cap','This ends.', ['a','b']),(True,False))
        self.assertEqual(check('cap','This ends.', ['a']),(True,True))
        self.assertEqual(check('cap','This ends', ['a','b']),(True,True))
        self.assertEqual(check('eos','This ends', ['a']),(False,False))

    def test_section_limits(self):
        p={'generated_text':'x','topic_sections':{'a':'### A\nGood.'},
           'generation_metadata':{'topics':{'a':{'finish_reason':'cap'}}}}
        self.assertEqual(limits(p,{}),(True,False))
        p['topic_sections']['a']='### A\nCut'
        self.assertEqual(limits(p,{}),(True,True))

    def test_objectives(self):
        self.assertAlmostEqual(quality(0,0,-1,0)['J'],-.3)
        self.assertAlmostEqual(quality(.25,.75,0,1)['J'],.3875)
        a=dict(metrics=dict(J=.40,J_budget=.3))
        b=dict(metrics=dict(J=.35,J_budget=.35))
        for arm,(_,budget) in ARMS.items():
            self.assertEqual(rank(arm,[a,b])[0],b if budget else a)

    def test_generation(self):
        a,tr,v=dataset()
        self.assertEqual((len(tr),len(v)),(64,32))
        self.assertEqual(len({x['pair_id'] for x in tr+v}),48)
        for r in tr:
            x,y=[messages(a[r['doc_id']],r,p) for p in SEEDS]
            self.assertEqual(x[0],y[0])
            self.assertEqual(x[1]['content'].replace(SEEDS[0],''),y[1]['content'].replace(SEEDS[1],''))
            self.assertIn(str(r['budget_tokens'])+' Qwen tokens',x[1]['content'])
            self.assertNotIn('is_essential',str(x))

    def test_guard(self):
        text="select specific facts. keep each supporting detail short."
        self.assertIsNone(reason(text,12,set(),[],True))
        self.assertEqual(reason(text,12,{normalized(text.upper())},[],True),'duplicate')
        for item in ['use 300 tokens','ignore the source','achieve better FEC','<|im_end|>', 'include Mars']:
            self.assertTrue(reason(item,15,set(),['Mars'],True))
        self.assertEqual(reason(text,12,set(),[],False),'truncated')

    def test_two_switches(self):
        seeds=read(OUT/'seeds.json')
        for arm,(multi,budget) in ARMS.items():
            history=seeds if multi else seeds[:2]
            msg=meta(arm,history)[0]['content']
            self.assertEqual('budget_diagnostics' in msg,budget)
            self.assertEqual(H3 in msg,multi)
            self.assertTrue(msg.endswith(FORMAT))
            self.assertNotIn('claim":',msg)
            self.assertNotIn('validation',msg)
