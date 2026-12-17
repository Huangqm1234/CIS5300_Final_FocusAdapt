from final_project_M3.src.strong_baseline import required_topics

def message(a,r,compact=False):
    topics=required_topics(r,a)
    focus=next(t['label'] for t in topics if t['topic_id']==r['focus_topic_id'])
    b=r['budget_tokens']
    words=int((b-6*len(topics))*(.40 if compact else .50))
    fw=int(words*(.27 if compact else .48))
    bw=(words-fw)//(len(topics)-1)
    source='\n\n'.join(f"### {t['label']}\n{t['text']}" for t in a['topics'])
    headings='\n'.join(f"### {t['label']}" for t in topics)
    rules=(f'Write a very short factual summary. Use exactly the headings below, one per line, in order. '
           f'Under each heading write concise prose. For "{focus}" alone, give the key idea plus specific '
           f'facts in {fw} words. For EACH other heading use only ONE short sentence of at most {bw} words. '
           'Use concrete, self-contained statements. Retain precise terms, names and numbers from the source. '
           'Omit introductions, asides and conclusions. Start with the first heading.')
    return [dict(role='system',content='You are a careful editor. Output only the requested sections, using only the provided source.'),
            dict(role='user',content=f"Article: {a['title']}\n\n{source}\n\n{r['user_request']}\n\n{headings}\n\n{rules}")]
