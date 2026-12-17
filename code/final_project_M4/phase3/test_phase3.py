import unittest
from statistics import mean
from final_project_M3.src.strong_baseline import parse_sections
from .common import *
from .metrics import progress
from .offline import route
from .validation import schedule


class Checks(unittest.TestCase):
    def test_split(self):
        _,tr,val=dataset()
        m=read(D/'manifest.json')
        self.assertEqual((len(tr),len(val)),(128,64))
        self.assertFalse(set(m['validation']) & set(m['excluded_from_validation']))
        self.assertEqual(len({q['pair_id'] for q in tr+val}),96)

    def test_only_selection_changed(self):
        a,tr,_=dataset()
        for r in tr:
            x=a[r['doc_id']]
            m=[condition(k,r,x) for k in ('C0','C0-R','C1','C2','C3')]
            self.assertEqual(m[0],m[1])
            self.assertEqual(m[2],m[3])
            self.assertEqual(m[1][1],m[4][1])
            self.assertEqual(str(m[4]).count(H5),1)
            self.assertEqual(str(m[3]).count(H5),1)
            self.assertIn(str(r['budget_tokens'])+' Qwen tokens',str(m[4]))
            self.assertNotIn('is_essential',str(m))

    def test_route(self):
        vals={'C0':{'150':1,'250':1,'300':0,'500':0},'C1':{'150':0,'250':0,'300':1,'500':1}}
        r=route(vals)
        self.assertEqual(len(r['records']),8)
        self.assertEqual([routed(r['chosen'],b) for b in B],['C0','C0','C1','C1'])
        opposite=route(dict(C0=vals['C1'],C1=vals['C0']))
        self.assertEqual(opposite['chosen']['low'],'C1')
        tied=route(dict(C0=vals['C0'],C1=vals['C0']))
        self.assertEqual(tied['chosen']['low'],tied['chosen']['high'])
        self.assertEqual(schedule({'C5':'another','route':r['chosen']})['300']['C4'],'C1')

    def test_progress(self):
        topics=[dict(topic_id=f't{i}',label=f'Part {i}',text='The river crosses a large valley in the forest.') for i in range(3)]
        def inspect(bodies):
            text='\n\n'.join(f'### Part {i}\n'+body for i,body in enumerate(bodies))
            _,structure=parse_sections(text,topics)
            sample={'required_topic_ids':['t0','t1','t2'],'focus_topic_id':'t1','structure':structure,'generated_text':text}
            return progress(sample,dict(body_tokens=[7,8,0]),dict(topics=topics))
        body='A river flows through the forest.'
        x=inspect([body,'A wide valley contains water'])
        self.assertAlmostEqual(x['completed_topic_ratio'],1/3)
        self.assertAlmostEqual(x['missing_topic_ratio'],1/3)
        self.assertEqual(x['focus_completion'],0)
        self.assertAlmostEqual(sum(x['body_shares']),1.)
        self.assertEqual(inspect([body,body])['completed_topic_ratio'],0)
        self.assertEqual(inspect(['','Any.','X x x x x.'])['insufficient_ratio'],1.)
        self.assertEqual(inspect(['','A river flows across two countries.'])['focus_completion'],1)


if __name__=='__main__':
    unittest.main()
