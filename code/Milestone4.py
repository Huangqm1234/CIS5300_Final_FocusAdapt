import re
from functools import lru_cache
from itertools import accumulate, chain

from strongV1 import focus, run, source
from scoring import split_units


def prompt(model, article, row):
    label = focus(article, row)
    words = int((row['budget_tokens'] - 24) * .34)
    return model.prompt(
        'You write the detailed focus paragraph of a multi-section explanation. '
        'A separate formatter supplies all headings and brief background sections from the source.',
        f"Article: {article['title']}\n\n{source(article)}\n\n{row['user_request']}\n\n"
        f'Your part: write ONLY the body for "{label}", about {words} words. '
        f'State the most important facts of the "{label}" section in several short, self-contained sentences. '
        'Preserve the precise terms, names, quantities and relationships from that section. '
        'Use a different key fact in each sentence. No heading, preamble or bullets.')


def greedy(model, ids, cap, soft=None):
    import torch
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    cfg, device = model.config, model.device
    page, width = 256, 32
    sizes = [(len(x) + cap + page - 1) // page for x in ids]
    if max(sizes) > width:
        raise ValueError('Request exceeds the 8192-token context')
    if sum(sizes) > 640:
        mid = len(ids) // 2
        return greedy(model, ids[:mid], cap, soft) + greedy(model, ids[mid:], cap, soft)
    offsets = list(accumulate(sizes, initial=0))
    pages = [list(range(o, o + n)) + [0] * (width - n) for o, n in zip(offsets, sizes)]
    cache = torch.empty(cfg.num_hidden_layers, 2, sum(sizes), page, cfg.num_key_value_heads,
                        cfg.head_dim, device=device, dtype=model.dtype)

    def attention(layer, q, k, v, mask, scaling, **kwargs):
        keys, values = cache[layer.layer_idx].unbind()
        for dst, src in ((keys, k), (values, v)):
            dst.flatten(0, 1).index_copy_(0, slots, src[0].transpose(0, 1))
        output = torch.ops.aten._flash_attention_forward(
            q[0].transpose(0, 1), keys, values, cuq, cuk, max_q, width * page, 0., True,
            False, scale=scaling, seqused_k=lengths, block_table=blocks)[0]
        return output.unsqueeze(0), None

    def forward(tokens, pos, table, lens, bounds, maximum, last=None):
        nonlocal slots, blocks, lengths, cuq, cuk, max_q
        blocks, lengths, cuq, max_q = table, lens.int(), bounds, maximum
        cuk = torch.nn.functional.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))
        indices = torch.arange(len(table), device=device)
        if last is not None:
            indices = indices.repeat_interleave(lengths, output_size=len(tokens))
        slots = table[indices, pos // page].long() * page + pos % page
        inputs = model.get_input_embeddings()(tokens.clamp_min(0))
        if soft is not None and last is not None:
            inputs[tokens < 0] = soft.repeat(len(table), 1)
        h = model.model(inputs_embeds=inputs[None], position_ids=pos[None], use_cache=False,
                        attention_mask={'full_attention': None}).last_hidden_state[0]
        return model.lm_head(h if last is None else h[last]).argmax(-1)

    slots = blocks = lengths = cuq = cuk = max_q = None
    mode = cfg._attn_implementation
    ALL_ATTENTION_FUNCTIONS['focusadapt'] = attention
    cfg._attn_implementation = 'focusadapt'
    try:
        n = len(ids)
        table = torch.tensor(pages, dtype=torch.int32, device=device)
        position = torch.tensor(list(map(len, ids)), device=device)
        first = []
        for i in range(0, n, 8):
            chunk = ids[i:i + 8]
            sizes = list(map(len, chunk))
            tokens = torch.tensor(list(chain.from_iterable(chunk)), device=device)
            pos = torch.tensor([j for size in sizes for j in range(size)], device=device)
            bounds = torch.tensor(list(accumulate(sizes, initial=0)), dtype=torch.int32, device=device)
            first.append(forward(tokens, pos, table[i:i + 8], position[i:i + 8], bounds,
                                 max(sizes), bounds[1:].long() - 1))
        tokens = torch.cat(first)
        bounds = torch.arange(n + 1, dtype=torch.int32, device=device)
        results = [tokens]
        for _ in range(1, cap):
            tokens = forward(tokens, position, table, position + 1, bounds, 1)
            results.append(tokens)
            position.add_(1)
        eos = model.generation_config.eos_token_id
        return [row[:next((i + 1 for i, x in enumerate(row) if x in eos), cap)]
                for row in torch.stack(results, dim=1).tolist()]
    finally:
        cfg._attn_implementation = mode
        ALL_ATTENTION_FUNCTIONS.pop('focusadapt', None)


def predict(model, articles, batch):
    ids = [model.tok.encode(prompt(model, articles[r['doc_id']], r), add_special_tokens=False)
           for r in batch]
    drafts = greedy(model.model, ids, int(batch[0]['budget_tokens'] * .68))
    for r, x, y in zip(batch, ids, drafts, strict=True):
        draft = model.tok.decode(y, skip_special_tokens=True)
        text = assemble(model, articles[r['doc_id']], r, draft)
        yield text, dict(input=len(x), generated=len(y), planning=0, calls=1)


def vocab(text):
    return set(re.findall(r'[a-z0-9]{4,}', text.lower()))


def quality(i, s, title):
    weak = bool(re.match(r'(?i)^(it|this|that|these|those|they|such|however|he|she|for example|therefore)\b', s))
    return 1.0 / (1 + i * .27) + .22 * bool(vocab(s) & title) - .55 * weak + .008 * min(22, len(s.split()))


def complete_units(text):
    text = re.sub(r'\b(?:[A-Z]|c|ca|approx|ed|vol|No|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.(?=\s+[\w\d])',
                lambda m: m.group().replace('.', '\ue001'), text)
    return [u.replace('\ue001', '.') for u in split_units(text)
            if re.search(r"""[.!?]["'”’\)\]]*$""", u.strip()) and len(u.split()) >= 4 and '###' not in u
            and not re.search(r'\b[A-Z]\.$', u)]


def independent(text):
    return not re.search(r'^(?:it|this|that|these|those|they|their|such|however|he|she|its|his|her|for example|therefore|as a result)\b|'
                         r'\b(?:this problem|this issue|these hypotheses|this process|such a|these methods)\b', text, re.I)


def affinity(s, draft_units):
    a = vocab(s)

    def sim(j, u):
        c = vocab(u)
        return len(a & c) / max(1, (len(a) * len(c)) ** .5) / (1 + .05 * j)

    return max((sim(j, u) for j, u in enumerate(draft_units)), default=0)


def assemble(model, article, row, draft):
    topics = article['topics']
    focus_index = row['required_topic_ids'].index(row['focus_topic_id'])
    n, budget = len(topics), row['budget_tokens']
    size = lru_cache(None)(model.size)
    title, guide = vocab(article['title']), complete_units(draft)

    def render(bodies):
        return '\n\n'.join(f"### {t['label']}\n{body}" for t, body in zip(topics, bodies))

    bodies = [''] * n
    space = budget - size(render(bodies)) - 2
    options, selected = [], [[] for _ in topics]
    for i, topic in enumerate(topics):
        ranked = []
        for j, sentence in enumerate(complete_units(topic['text'])):
            score = quality(j, sentence, title) - (0 if independent(sentence) else 1.3)
            if i == focus_index:
                score += 2.4 * affinity(sentence, guide)
            ranked.append((score, j, sentence))
        options.append(sorted(ranked, key=lambda x: -x[0]))
    reserve = [min((size(s) for _, _, s in group), default=0) for group in options]
    for i, group in enumerate(options):
        valid = [size(s) for _, _, s in group if independent(s)]
        if valid and sum(reserve) - reserve[i] + min(valid) <= space:
            reserve[i] = min(valid)

    def add(i, limit):
        for _, j, sentence in options[i]:
            if selected[i] and not independent(sentence):
                continue
            words = vocab(sentence)
            if any(sentence == prev or len(words & vocab(prev)) > .6 * max(1, min(len(words), len(vocab(prev))))
                   for _, prev in selected[i]):
                continue
            new = sorted(selected[i] + [(j, sentence)])
            body = ' '.join(s for _, s in new)
            if size(body) <= limit and size(render(bodies[:i] + [body] + bodies[i + 1:])) <= budget:
                selected[i], bodies[i] = new, body
                return True
        return False

    others = [i for i in range(n) if i != focus_index]
    order = [focus_index] + sorted(others, key=lambda i: -reserve[i])
    for k, i in enumerate(order):
        future = sum(reserve[j] for j in order[k + 1:])
        spare = space - sum(map(size, bodies)) - future
        target = int(space * .58) if i == focus_index else spare // (n - k) + future // (n - k)
        limit = min(spare, max(target, reserve[i]))
        if not add(i, limit):
            add(i, spare)
        while i == focus_index and add(i, limit):
            pass
    while True:
        order = sorted(range(n), key=lambda i: size(bodies[i]) / (.58 if i == focus_index else (1 - .58)/(n - 1)))
        free = budget - size(render(bodies))
        if not any(add(i, free + size(bodies[i])) for i in order):
            return render(bodies)


if __name__ == '__main__':
    run('M4', predict, batched=True)
