import json,collections,datetime,pathlib
P=pathlib.Path(__file__).resolve().parent
here=datetime.datetime.now(datetime.timezone.utc)
deadline=datetime.datetime.fromisoformat(json.loads((P/'timing.json').read_text())['deadline_utc'])
log=P/'progress.jsonl'
status={'utc':here.isoformat(),'minutes_left':round((deadline-here).total_seconds()/60,1)}
for s in [4,5]:
    root=P.parent/f'phase{s}'
    stage=root/('results/logs/timeline.log' if s==4 else 'logs/timeline.log')
    if not stage.exists():continue
    ratings=root/'results/judge/ratings'
    counter=collections.Counter()
    for p in sorted(ratings.glob('batch*.jsonl')):
        for x in p.read_text().splitlines():
            v=json.loads(x)
            counter.update({'done':1,'generated':v['output_tokens'],'input':v['input_tokens'],'invalid':int(v['score'] is None),v['metric']:1})
    status[str(s)]=dict(stage=stage.read_text().splitlines()[-1],**dict(counter))
print(status)
with log.open('a') as f:f.write(json.dumps(status)+'\n')
