import shutil
import sys
from collections import Counter
from phase4 import judge
from phase4.common import B, M3, ROOT, data, digest, lock, ordered, read, save
from phase4.stream import Continuous

P=ROOT/'phase7'
METHODS=['aligned','lead']
def sha(path):return digest(path.read_bytes())

def main(split):
    assert split in ('dev','test')
    cfg=read(P/'protocol.json')
    for name,h in cfg['sha256'].items():assert sha(ROOT.parent/name)==h,name
    articles,raw=data.load_inputs(M3/'data',split)
    assert list(articles)==cfg['doc_ids'][split]
    rows=ordered(data.derive_requests(raw),list(articles))
    base=ROOT/('phase4/results/dev' if split=='dev' else 'phase5/results')
    dest=P/'judging'/split
    log=dest/'logs'
    log.mkdir(exist_ok=True,parents=True)
    reference=read(P/split/'checks.json')
    hashes={}
    for method in METHODS:
        for b in B:
            src=P/'runs'/split/method/str(b)/'0'
            path=dest/method/str(b)
            path.mkdir(parents=True,exist_ok=True)
            for f in ('predictions.jsonl','scores.json'):
                h=sha(src/f)
                assert h==reference['hashes'][str((src/f).relative_to(ROOT))]
                if not (path/f).exists():shutil.copyfile(src/f,path/f)
                assert sha(path/f)==h
                hashes[str((src/f).relative_to(ROOT))]=h
    for p in [P/'judge.py',M3/'src/score.py',M3/'src/glider.py',M3/'configs/scoring.yaml',
              ROOT/'phase4/models/glider/model_metadata.json',ROOT/'phase2/decoder.py',
              *(ROOT/'phase4'/f for f in ['judge.py','glider_batch.py','stream.py'])]:
        hashes[str(p.relative_to(ROOT.parent))]=sha(p)
    lock(log/'manifest.json',dict(split=split,methods=METHODS,budgets=B,hashes=hashes))
    class Cached(Continuous):
        def __init__(self,path):
            super().__init__(path)
            for old in sorted(base.glob('*/*/official.json')):
                report=read(old)
                g=report['run']['glider']
                assert all(g[k]==self.meta[k] for k in ('revision','rubric_version','dtype','max_new_tokens','max_length','do_sample'))
                self.import_exact(report)
        def process(self):
            details=dict(calls=dict(self.calls),unique=len(self.lookups),cached=dict(self.counts),pending=len(self.pending),
                by_metric=dict(Counter(m for m,x in self.pending.values())),meta=self.meta)
            save(self.root.parent/f'queue_{self.i}.json',details)
            print(split,details,flush=True)
            super().process()
    judge.BatchJudge=Cached
    judge.run_judges(split,METHODS,dest,log,articles,rows)
    for name in METHODS:
        for b in B:
            path=dest/name/str(b)
            report=read(path/'official.json')
            assert report['run']['prediction_sha256']==sha(path/'predictions.jsonl')
            assert len(report['pairs'])==len(articles)
    print('Verified',split,flush=True)

if __name__=='__main__':main(sys.argv[1])
