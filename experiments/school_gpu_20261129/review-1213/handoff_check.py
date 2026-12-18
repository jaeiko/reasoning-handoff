"""Is every handoff of the 12/13 to 12/15 runs what it should be? Reads records only (CPU, no model).

    python handoff_check.py [--datasets aime2025 mmlupro] [--main run] [--careful careful-user]

provider  the saved request the received reasoning comes from: the provider's thinking is on (the request
          ends in an open <think> and holds no </think>), and the received text is the start of what the
          provider thought there (for a 정답 노출 전 cell, the start of the original cut).
receiver  each receiver record (alone and continued of gate_run.py, reviewed of careful_run.py for either
          receiver, with the cue of its provider): the request is
          built again from the item and the received text with the receiver's own tokenizer, and has to be
          the request the record names (prompt_sha); it ends in an open <think> with no </think> in it, so the
          receiver thinks on. What the receiver wrote is counted: thinking tokens, and whether it closed its
          thinking itself or ran to the end of its context.

Prints one JSON line of counts per dataset and side, and the end of one request of each kind.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import careful_run as cr
import gate_run as gr

base, cal, rs, study, ctl = gr.base, gr.cal, gr.rs, gr.study, gr.ctl
require, other = gr.require, gr.other
AIME, MMLU = gr.AIME, gr.MMLU
LIMIT = 'receiver:full_thinking_limit'
OPEN, CLOSE = '<think>\n', '</think>'


def thinking_open(prompt):
    """The request ends inside one open thinking block: one <think>, no </think>."""
    return prompt.count(OPEN) == 1 and CLOSE not in prompt


def provider_side(saved, cells):
    """Per handoff cell: the provider request thinks, and the received text is the start of its saved cut."""
    t, example = Counter(), None
    for c in cells:
        text = cal.prefix_of(c)
        if not text:
            t['no_prefix'] += 1
            continue
        level = c['level'] if c['method'] == 'online' else 'full'
        src = saved.store.read('sources', study.source_key(c['method'], c['item'], c['provider'], level))
        t['handoffs'] += 1
        if src is None:
            t['source_missing'] += 1
            continue
        stage = src['stages'][0]
        cut = (src['cuts'].get(str(c['level'])) or {}).get('text') or ''
        t['provider_model_right'] += stage.get('model') == c['provider']
        t['provider_thinking_on'] += thinking_open(stage['prompt']) and stage['prompt'].endswith(OPEN)
        t['received_text_starts_the_cut'] += cut.startswith(text)
        t['received_text_is_the_whole_cut'] += cut == text
        if example is None:
            example = dict(cell=c['item']['id'] + ' ' + c['provider'] + ' ' + c['method'] + ':' + str(c['level']),
                           provider_request_ends=stage['prompt'][-60:], received_starts=text[:80],
                           received_ends=text[-80:])
    return dict(t), example


def planned(tokenizer, spec, item, received, seam):
    """The receiver request as gate_run.generate builds it."""
    pinned = ctl.think_prompt(tokenizer, spec, study.question_prompt(item, 3), received)
    return pinned[:-1] if seam == 'direct' else pinned


def receiver_side(tokenizers, kinds, cells, dataset):
    """kinds: name -> (receiver, read(item_id, prefix_sha or None), text after the received reasoning)."""
    out, examples = {}, {}
    for name, (receiver, read, after) in kinds.items():
        tokenizer, spec = tokenizers[receiver], study.MODELS[receiver]
        t = Counter()
        jobs = []
        for item_id, (item, reqs) in gr.by_item(cells, receiver).items():
            if name == 'alone':
                jobs.append((item, '', 'newline', read(item_id, None)))
            else:
                jobs += [(item, r['text'] + after, 'direct' if after else r['seam'], read(item_id, r['key'][1]))
                         for r in reqs]
        for item, received, seam, row in jobs:
            if row is None:
                t['not_generated'] += 1
                continue
            t['records'] += 1
            prompt = planned(tokenizer, spec, item, received, row.get('seam') or seam)
            t['request_is_the_one_recorded'] += rs.sha_text(prompt) == row['prompt_sha']
            t['receiver_thinking_on'] += thinking_open(prompt)
            t['request_ends_with_the_received_text'] += prompt.endswith(OPEN + received) or \
                prompt.endswith(OPEN + received + '\n') or (not received and prompt.endswith(OPEN))
            t['closed_thinking_itself'] += row['termination'] == 'natural'
            t['ran_to_the_context_limit'] += LIMIT in (row['flags'] or [])
            t['no_reasoning_added'] += row['trace_tokens'] <= 12
            t['thinking_tokens'] += row['trace_tokens']
            if name not in examples and received:
                cut = prompt.index(OPEN)
                examples[name] = dict(item=row['item'], seam=row.get('seam'), opening=prompt[cut-40:cut+60],
                                      request_ends=prompt[-120:], receiver_starts=row['text'][:120])
        out[name] = dict(t)
    return out, examples


def tokenizers_of(keys):
    from transformers import AutoTokenizer
    return {k: AutoTokenizer.from_pretrained(study.MODELS[k].repo, revision=study.MODELS[k].revision) for k in keys}


def main(datasets, main_store, careful_store):
    data, cfg, _, original = base.setup()
    saved = study.Study(base.HERE, base.ARCHIVE, data, cfg, original, (), {})
    tokenizers = tokenizers_of(study.MODEL_KEYS)
    main = {m: gr.records(HERE/main_store, m) for m in study.MODEL_KEYS}
    reviewed = {m: cr.records(HERE/careful_store, m, 'user') for m in study.MODEL_KEYS}
    for d in datasets:
        _, cells = gr.cells_of(d)
        made, example = provider_side(saved, cells)
        print(json.dumps(dict(dataset=d, side='provider', counts=made, example=example), ensure_ascii=False))
        kinds = {}
        for m in study.MODEL_KEYS:
            kinds[m + ' alone'] = (m, lambda i, s, m=m: main[m].read('alone', gr.keys_of(d, i, m)['alone']), '')
            kinds[m + ' continued'] = (m, lambda i, s, m=m: main[m].read('continued', gr.keys_of(d, i, m, s)['continued']),
                                       '')
        for m in study.MODEL_KEYS:  # the review cue is the one of the provider, the other model
            kinds[m + ' reviewed'] = (m, lambda i, s, m=m: reviewed[m].read(cr.key_of('user', d, i, m, s)),
                                      cr.CUES['user'][other(m)])
        for name, spec in kinds.items():
            got, examples = receiver_side(tokenizers, {name.split(' ')[1]: spec}, cells, d)
            print(json.dumps(dict(dataset=d, side='receiver', kind=name, counts=next(iter(got.values())),
                                  example=next(iter(examples.values()), None)), ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', nargs='+', choices=[AIME, MMLU], default=[AIME, MMLU])
    parser.add_argument('--main', default=gr.STORE.name)
    parser.add_argument('--careful', default=cr.folder_of('user').name)
    args = parser.parse_args()
    main(args.datasets, args.main, args.careful)
