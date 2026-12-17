import argparse
import json
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from strongV1 import ROOT, inputs, read


def fetch_revision(oldid, contact):
    query = urlencode(dict(action='parse', oldid=oldid, prop='text|revid|sections',
                           format='json', formatversion=2))
    req = Request('https://en.wikipedia.org/w/api.php?' + query,
                  headers={'User-Agent': f'FocusAdapt/1.0 ({contact})'})
    with urlopen(req, timeout=45) as response:
        page = json.load(response)['parse']
    if int(page['revid']) != int(oldid):
        raise ValueError('Wrong revision')
    return page


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--contact', help='Download the original revisions using this contact email')
    args = parser.parse_args()
    revisions = read(ROOT / 'data/revisions.json')
    for split in ('train', 'dev', 'test'):
        docs, rows = inputs(split)
        facts = read(ROOT / 'data' / split / 'facts.json')
        texts = {t['topic_id']: t['text'] for a in docs.values() for t in a['topics']}
        for a in docs.values():
            oldid = revisions.pop(a['doc_id'])
            assert oldid == a['wikipedia_revision_id']
            if args.contact:
                path = ROOT / 'runs/wiki' / f'{oldid}.json'
                path.parent.mkdir(exist_ok=True, parents=True)
                if not path.exists():
                    path.write_text(json.dumps(fetch_revision(oldid, args.contact)))
        for f in facts:
            text = texts[f['topic_id']]
            i, j = f['evidence_start_char'], f['evidence_end_char']
            assert 0 <= i < j <= len(text) and text[i:j] == f['evidence_quote'], f['fact_id']
        assert set(docs) == {r['doc_id'] for r in rows}
        print(split, len(docs), 'articles,', len(rows), 'requests,', len(facts), 'facts')
    assert not revisions


if __name__ == '__main__':
    main()
